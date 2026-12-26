"""
Polite async NSE India Annual Report & Earnings Concall PDF downloader (`data/filings/<COMPANY_ID>/`).

Automates downloading official corporate narrative PDFs directly from NSE's public JSON APIs
using `httpx.AsyncClient` with WAF cookie warmup, revision deduplication, ZIP-archive PDF
extraction, and strict Point-in-Time (PIT) `.meta.json` sidecars:

  1. **Annual Reports** (`/api/annual-reports?index=equities&symbol=<SYM>`):
     - Deduplicates by `(symbol, toYr)` favoring revisions and newest `broadcast_dttm`.
     - Handles both direct `.pdf` attachments and `.zip` bundles (extracting the largest
       valid PDF with Zip-Slip & zip-bomb guards).
  2. **Earnings Call / Concall Transcripts** (`/api/corporate-announcements`):
     - Matches earnings/analyst call transcript filings across both
       `"Analysts/Institutional Investor Meet/Con. Call Updates"` and `"Updates"` categories
       (needed for issuers like Infosys), while filtering out schedule intimations, audio
       recording links, and AGM/EGM/postal-ballot transcripts.
     - Infers canonical Indian fiscal quarters (`Q1FY27`..`Q4FY26`) from announcement text
       or broadcast date and preserves post-`15:30 IST` effective PIT dates in `.meta.json`.
"""

from __future__ import annotations

import asyncio
import io
import logging
import re
import time
import zipfile
from collections.abc import Callable
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

import httpx
from pydantic import BaseModel

from fa_rag.ingestion.nse_downloader import (
    NSE_BASE_URL,
    NSE_HEADERS,
    _parse_nse_timestamp,
    _safe_get,
    _warm_nse_session,
    compute_effective_pit_date,
    parse_nse_broadcast_date,
)

logger = logging.getLogger(__name__)

# Large Integrated Annual Reports can be 15-45 MB; allow generous read timeout.
NSE_PDF_TIMEOUT = httpx.Timeout(connect=15.0, read=90.0, write=15.0, pool=15.0)
MAX_UNCOMPRESSED_PDF_BYTES = 250 * 1024 * 1024  # 250 MB zip-bomb cap

_EXPLICIT_QTR_RE = re.compile(r"\b(Q[1-4]\s*FY\s*\d{2,4})\b", re.IGNORECASE)
_AR_URL_DATE_RE = re.compile(r"_(\d{2})(\d{2})(20\d{2})\d{6}\.(?:pdf|zip)$", re.IGNORECASE)

_TRANSCRIPT_INCLUDE_RE = re.compile(r"\btranscripts?\b", re.IGNORECASE)
# Hard exclusions that reject even when "transcript" appears (AGM/EGM/postal ballot/schedules).
# Note: "Link of Recording" / "Audio/Video Recording" are NOT excluded here because issuers such as
# JSW Steel title earnings transcripts "Transcript and Link of Recording", while audio-only links
# without the word "transcript" are already rejected by `_TRANSCRIPT_INCLUDE_RE`.
_TRANSCRIPT_EXCLUDE_RE = re.compile(
    r"\b(?:annual\s+general\s+meeting|\bagm\b|extraordinary\s+general\s+meeting|\begm\b|"
    r"postal\s+ballot|schedule\s+of\s+(?:meet|analyst|investor)|outcome\s+of\s+board\s+meeting)\b",
    re.IGNORECASE,
)


class DownloadedFilingMeta(BaseModel):
    """Sidecar metadata persisted next to each downloaded PDF (`*.pdf.meta.json`)."""

    company_id: str
    doc_type: Literal["annual_report", "concall"]
    period: str
    published_on: date
    effective_pit_date: date
    broadcast_timestamp: str | None = None
    source_endpoint: str
    source_url: str
    announcement_desc: str | None = None
    announcement_text: str | None = None
    submission_type: str | None = None


def _normalize_nse_file_url(raw_url: str) -> str:
    """Normalize relative or legacy `.com` NSE archive links to HTTPS `.in` URLs."""
    u = raw_url.strip()
    if not u:
        return ""
    if u.startswith("//"):
        u = f"https:{u}"
    elif u.startswith("/"):
        u = f"{NSE_BASE_URL}{u}"
    parsed = urlparse(u)
    if parsed.scheme not in ("http", "https"):
        return ""
    return u


def infer_concall_quarter(ann_date: date, text_hint: str = "") -> str:
    """
    Infer canonical Indian fiscal quarter (`Q1FY27`, `Q2FY27`, `Q3FY26`, `Q4FY26`)
    for an earnings concall transcript from explicit text tokens or announcement date.
    """
    m = _EXPLICIT_QTR_RE.search(text_hint)
    if m:
        compact = re.sub(r"\s+", "", m.group(1).upper())
        # Normalize `Q2FY2027` -> `Q2FY27`
        if len(compact) == 8 and compact[4:6] == "20":
            return f"{compact[:4]}{compact[6:]}"
        return compact

    yy = ann_date.year % 100
    if ann_date.month in (4, 5, 6):
        return f"Q4FY{yy:02d}"
    if ann_date.month in (7, 8, 9):
        return f"Q1FY{(yy + 1) % 100:02d}"
    if ann_date.month in (10, 11, 12):
        return f"Q2FY{(yy + 1) % 100:02d}"
    return f"Q3FY{yy:02d}"


def deduplicate_annual_reports(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    """
    Deduplicate NSE `/api/annual-reports` entries by `toYr`, keeping revised/newest rows
    and sorting newest fiscal year first.
    """
    best: dict[str, dict[str, object]] = {}
    for row in rows:
        raw_url = str(row.get("fileName") or "").strip()
        to_yr = str(row.get("toYr") or "").strip()
        if not raw_url or not re.fullmatch(r"20\d{2}", to_yr):
            continue

        prev = best.get(to_yr)
        if prev is None:
            best[to_yr] = row
            continue

        def _rank(r: dict[str, object]) -> tuple[int, datetime, int]:
            sub = str(r.get("submission_type") or "").lower()
            is_rev = 1 if "rev" in sub else 0
            ts = _parse_nse_timestamp(
                str(r.get("broadcast_dttm") or r.get("disseminationDateTime") or "")
            )
            is_direct_pdf = 1 if str(r.get("fileName") or "").lower().endswith(".pdf") else 0
            return (is_rev, ts, is_direct_pdf)

        if _rank(row) > _rank(prev):
            best[to_yr] = row

    return sorted(best.values(), key=lambda r: int(str(r.get("toYr") or "0")), reverse=True)


def filter_concall_transcript_announcements(
    rows: list[dict[str, object]],
    *,
    include_agm: bool = False,
) -> list[dict[str, object]]:
    """
    Filter NSE `/api/corporate-announcements` rows down to genuine Earnings / Analyst
    Concall Transcript PDFs (excluding schedules, audio links, and AGM/EGM transcripts).
    """
    matched: list[dict[str, object]] = []
    seen_urls: set[str] = set()
    for row in rows:
        att_url = _normalize_nse_file_url(str(row.get("attchmntFile") or ""))
        if not att_url or att_url in seen_urls:
            continue
        low_url = att_url.lower()
        if not low_url.endswith((".pdf", ".zip")):
            continue

        desc = str(row.get("desc") or "")
        text = str(row.get("attchmntText") or "")
        combined = f"{desc} {text} {Path(urlparse(att_url).path).name}"

        if not _TRANSCRIPT_INCLUDE_RE.search(combined):
            continue
        if not include_agm and _TRANSCRIPT_EXCLUDE_RE.search(combined):
            continue

        seen_urls.add(att_url)
        matched.append(row)

    matched.sort(
        key=lambda r: _parse_nse_timestamp(str(r.get("an_dt") or r.get("sort_date") or "")),
        reverse=True,
    )
    return matched


def extract_pdf_bytes_from_download(raw_bytes: bytes, *, source_url: str = "") -> bytes:
    """
    Validate downloaded bytes as a PDF, or safely extract the largest `.pdf` member from
    a `.zip` archive (enforcing Zip-Slip path checks and a 250 MB uncompressed cap).
    """
    if raw_bytes.startswith(b"%PDF-"):
        return raw_bytes

    if raw_bytes.startswith(b"PK\x03\x04") or source_url.lower().endswith(".zip"):
        try:
            with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
                pdf_infos: list[zipfile.ZipInfo] = []
                for info in zf.infolist():
                    if info.is_dir():
                        continue
                    # Zip-Slip guard: reject path traversal or absolute member paths
                    if ".." in Path(info.filename).parts or info.filename.startswith(("/", "\\")):
                        continue
                    if not info.filename.lower().endswith(".pdf"):
                        continue
                    if info.file_size > MAX_UNCOMPRESSED_PDF_BYTES:
                        continue
                    pdf_infos.append(info)
                if not pdf_infos:
                    raise ValueError(f"ZIP archive from {source_url} contained no valid PDF files.")
                # Select the largest PDF inside the archive (main Annual Report over short notice)
                best_info = max(pdf_infos, key=lambda inf: inf.file_size)
                # Stream decompression with a strict byte ceiling to block zip-bomb spoofed headers
                chunks: list[bytes] = []
                total_read = 0
                with zf.open(best_info, "r") as zmember:
                    while True:
                        buf = zmember.read(65536)
                        if not buf:
                            break
                        total_read += len(buf)
                        if total_read > MAX_UNCOMPRESSED_PDF_BYTES:
                            raise ValueError(
                                f"Extracted member {best_info.filename!r} exceeded "
                                f"{MAX_UNCOMPRESSED_PDF_BYTES} byte limit (potential zip bomb)."
                            )
                        chunks.append(buf)
                extracted = b"".join(chunks)
                if not extracted.startswith(b"%PDF-"):
                    raise ValueError(
                        f"Extracted member {best_info.filename!r} is not a valid PDF header."
                    )
                return extracted
        except zipfile.BadZipFile as exc:
            raise ValueError(f"Invalid ZIP archive from {source_url}: {exc}") from exc

    raise ValueError(
        f"Downloaded payload from {source_url} is neither a valid PDF nor a ZIP archive "
        f"(starts with {raw_bytes[:24]!r})."
    )


def extract_pdf_to_file(raw_bytes: bytes, dest_pdf: Path, *, source_url: str = "") -> int:
    """Stream validated PDF bytes (or largest safe `.pdf` member of a `.zip`) directly to `dest_pdf`."""
    if raw_bytes.startswith(b"%PDF-"):
        dest_pdf.write_bytes(raw_bytes)
        return len(raw_bytes)

    if raw_bytes.startswith(b"PK\x03\x04") or source_url.lower().endswith(".zip"):
        try:
            with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
                pdf_infos: list[zipfile.ZipInfo] = []
                for info in zf.infolist():
                    if info.is_dir():
                        continue
                    if ".." in Path(info.filename).parts or info.filename.startswith(("/", "\\")):
                        continue
                    if not info.filename.lower().endswith(".pdf"):
                        continue
                    if info.file_size > MAX_UNCOMPRESSED_PDF_BYTES:
                        continue
                    pdf_infos.append(info)
                if not pdf_infos:
                    raise ValueError(f"ZIP archive from {source_url} contained no valid PDF files.")
                best_info = max(pdf_infos, key=lambda inf: inf.file_size)
                total_read = 0
                try:
                    with zf.open(best_info, "r") as zmember, dest_pdf.open("wb") as out_fh:
                        first_chunk = True
                        while True:
                            buf = zmember.read(65536)
                            if not buf:
                                break
                            if first_chunk:
                                first_chunk = False
                                if not buf.startswith(b"%PDF-"):
                                    raise ValueError(
                                        f"Extracted member {best_info.filename!r} is not a valid PDF header."
                                    )
                            total_read += len(buf)
                            if total_read > MAX_UNCOMPRESSED_PDF_BYTES:
                                raise ValueError(
                                    f"Extracted member {best_info.filename!r} exceeded "
                                    f"{MAX_UNCOMPRESSED_PDF_BYTES} byte limit (potential zip bomb)."
                                )
                            out_fh.write(buf)
                    if total_read == 0:
                        raise ValueError(
                            f"Extracted member {best_info.filename!r} is not a valid PDF header."
                        )
                    return total_read
                except Exception:
                    dest_pdf.unlink(missing_ok=True)
                    raise
        except zipfile.BadZipFile as exc:
            raise ValueError(f"Invalid ZIP archive from {source_url}: {exc}") from exc

    raise ValueError(
        f"Downloaded payload from {source_url} is neither a valid PDF nor a ZIP archive "
        f"(starts with {raw_bytes[:24]!r})."
    )


def _infer_ar_broadcast_date(row: dict[str, object], *, to_yr: str, file_url: str) -> tuple[date, str | None]:
    """Extract broadcast date and raw timestamp from an NSE Annual Report API entry."""
    raw_ts = str(row.get("broadcast_dttm") or row.get("disseminationDateTime") or "").strip()
    if raw_ts and raw_ts != "-":
        pub_dt = parse_nse_broadcast_date(raw_ts, fallback=date(int(to_yr), 6, 30))
        return pub_dt, raw_ts

    # Fallback: parse embedded DDMMYYYYHHMMSS timestamp inside legacy NSE AR filenames
    m = _AR_URL_DATE_RE.search(file_url)
    if m:
        try:
            dd, mm, yyyy = int(m.group(1)), int(m.group(2)), int(m.group(3))
            return date(yyyy, mm, dd), None
        except ValueError:
            pass
    return date(int(to_yr), 6, 30), None


async def fetch_symbol_pdf_filings(
    symbol: str,
    *,
    output_root: Path = Path("data/filings"),
    limit_annual_reports: int = 2,
    limit_concalls: int = 4,
    lookback_days: int = 450,
    delay_seconds: float = 0.8,
    include_agm: bool = False,
    client: httpx.AsyncClient | None = None,
    on_log: Callable[[str], None] | None = None,
) -> dict[str, int]:
    """
    Download official Annual Reports & Concall Transcript PDFs + `.meta.json` PIT sidecars
    for a single NSE symbol into `data/filings/<SYMBOL>/`.
    """
    sym = symbol.strip().upper()
    sym_dir = output_root / sym
    sym_dir.mkdir(parents=True, exist_ok=True)
    stats = {
        "ar_downloaded": 0,
        "concall_downloaded": 0,
        "skipped_existing": 0,
        "failed": 0,
    }

    def _log(msg: str) -> None:
        if on_log is not None:
            on_log(msg)

    own_client = client is None
    if client is None:
        client = httpx.AsyncClient(
            headers=NSE_HEADERS,
            timeout=NSE_PDF_TIMEOUT,
            follow_redirects=True,
        )

    try:
        if own_client:
            await _warm_nse_session(client)

        async def _download_pdf_and_sidecar(
            *,
            file_url: str,
            dest_pdf: Path,
            meta: DownloadedFilingMeta,
            stat_key: Literal["ar_downloaded", "concall_downloaded"],
        ) -> None:
            sidecar_path = dest_pdf.with_suffix(dest_pdf.suffix + ".meta.json")
            if dest_pdf.exists() and dest_pdf.stat().st_size > 1024:
                if not sidecar_path.exists():
                    sidecar_path.write_text(meta.model_dump_json(indent=2), encoding="utf-8")
                stats["skipped_existing"] += 1
                return

            try:
                resp = await _safe_get(client, file_url, hard_timeout=90.0)
                if resp.status_code != 200:
                    stats["failed"] += 1
                    _log(f"  {sym}: HTTP {resp.status_code} downloading {file_url}")
                    return
                n_bytes = extract_pdf_to_file(resp.content, dest_pdf, source_url=file_url)
                sidecar_path.write_text(meta.model_dump_json(indent=2), encoding="utf-8")
                stats[stat_key] += 1
                mb = n_bytes / (1024 * 1024)
                _log(f"  {sym}: saved {dest_pdf.name} ({mb:.2f} MB, PIT={meta.effective_pit_date})")
            except Exception as exc:  # noqa: BLE001 - isolate single-file network/archive errors
                stats["failed"] += 1
                _log(f"  {sym}: failed downloading {dest_pdf.name}: {exc}")
            await asyncio.sleep(delay_seconds)

        # 1. Annual Reports API (`/api/annual-reports`)
        if limit_annual_reports > 0:
            try:
                r_ar = await _safe_get(
                    client,
                    f"{NSE_BASE_URL}/api/annual-reports",
                    params={"index": "equities", "symbol": sym},
                )
                if r_ar.status_code == 200:
                    payload = r_ar.json()
                    raw_rows = payload.get("data", payload) if isinstance(payload, dict) else payload
                    if isinstance(raw_rows, list):
                        deduped_ar = deduplicate_annual_reports(raw_rows)[:limit_annual_reports]
                        for row in deduped_ar:
                            to_yr = str(row["toYr"])
                            fy_label = f"FY{to_yr[-2:]}"
                            file_url = _normalize_nse_file_url(str(row.get("fileName") or ""))
                            if not file_url:
                                continue
                            pub_dt, raw_ts = _infer_ar_broadcast_date(
                                row, to_yr=to_yr, file_url=file_url
                            )
                            eff_pit, _ = compute_effective_pit_date(raw_ts, pub_dt)
                            dest = sym_dir / f"{sym}_{fy_label}_annual_report.pdf"
                            meta = DownloadedFilingMeta(
                                company_id=sym,
                                doc_type="annual_report",
                                period=fy_label,
                                published_on=eff_pit,
                                effective_pit_date=eff_pit,
                                broadcast_timestamp=raw_ts,
                                source_endpoint="annual-reports",
                                source_url=file_url,
                                submission_type=str(row.get("submission_type") or "") or None,
                            )
                            await _download_pdf_and_sidecar(
                                file_url=file_url,
                                dest_pdf=dest,
                                meta=meta,
                                stat_key="ar_downloaded",
                            )
                else:
                    stats["failed"] += 1
                    _log(f"  {sym}: /api/annual-reports returned HTTP {r_ar.status_code}")
            except Exception as exc:  # noqa: BLE001
                stats["failed"] += 1
                _log(f"  {sym}: /api/annual-reports failed: {exc}")

        # 2. Corporate Announcements API (`/api/corporate-announcements`) -> Concall Transcripts
        if limit_concalls > 0:
            today = date.today()
            from_dt = today - timedelta(days=max(90, lookback_days))
            try:
                r_ann = await _safe_get(
                    client,
                    f"{NSE_BASE_URL}/api/corporate-announcements",
                    params={
                        "index": "equities",
                        "symbol": sym,
                        "from_date": from_dt.strftime("%d-%m-%Y"),
                        "to_date": today.strftime("%d-%m-%Y"),
                    },
                )
                if r_ann.status_code == 200:
                    ann_rows = r_ann.json()
                    if isinstance(ann_rows, list):
                        transcripts = filter_concall_transcript_announcements(
                            ann_rows, include_agm=include_agm
                        )[:limit_concalls]
                        for row in transcripts:
                            file_url = _normalize_nse_file_url(str(row.get("attchmntFile") or ""))
                            if not file_url:
                                continue
                            raw_ts = str(row.get("an_dt") or "").strip() or None
                            pub_dt = parse_nse_broadcast_date(raw_ts, fallback=today)
                            eff_pit, _ = compute_effective_pit_date(raw_ts, pub_dt)
                            hint = f"{row.get('attchmntText', '')} {Path(urlparse(file_url).path).name}"
                            qtr = infer_concall_quarter(pub_dt, text_hint=hint)
                            dest = sym_dir / f"{sym}_{qtr}_concall_{pub_dt.strftime('%Y%m%d')}.pdf"
                            meta = DownloadedFilingMeta(
                                company_id=sym,
                                doc_type="concall",
                                period=qtr,
                                published_on=eff_pit,
                                effective_pit_date=eff_pit,
                                broadcast_timestamp=raw_ts,
                                source_endpoint="corporate-announcements",
                                source_url=file_url,
                                announcement_desc=str(row.get("desc") or "") or None,
                                announcement_text=str(row.get("attchmntText") or "") or None,
                            )
                            await _download_pdf_and_sidecar(
                                file_url=file_url,
                                dest_pdf=dest,
                                meta=meta,
                                stat_key="concall_downloaded",
                            )
                else:
                    stats["failed"] += 1
                    _log(f"  {sym}: /api/corporate-announcements returned HTTP {r_ann.status_code}")
            except Exception as exc:  # noqa: BLE001
                stats["failed"] += 1
                _log(f"  {sym}: /api/corporate-announcements failed: {exc}")
    finally:
        if own_client:
            await client.aclose()

    return stats


async def fetch_multiple_symbols_pdf_filings(
    symbols: list[str],
    *,
    output_root: Path = Path("data/filings"),
    limit_annual_reports: int = 2,
    limit_concalls: int = 4,
    lookback_days: int = 450,
    delay_seconds: float = 0.8,
    include_agm: bool = False,
    on_symbol_done: Callable[[int, int, str, dict[str, int], float], None] | None = None,
    on_log: Callable[[str], None] | None = None,
) -> dict[str, dict[str, int]]:
    """Fetch Annual Reports and Concall Transcript PDFs across multiple NSE symbols sharing one session."""
    results: dict[str, dict[str, int]] = {}
    total = len(symbols)
    async with httpx.AsyncClient(
        headers=NSE_HEADERS,
        timeout=NSE_PDF_TIMEOUT,
        follow_redirects=True,
    ) as client:
        await _warm_nse_session(client)
        for idx, sym in enumerate(symbols, start=1):
            t0 = time.perf_counter()
            st = await fetch_symbol_pdf_filings(
                sym,
                output_root=output_root,
                limit_annual_reports=limit_annual_reports,
                limit_concalls=limit_concalls,
                lookback_days=lookback_days,
                delay_seconds=delay_seconds,
                include_agm=include_agm,
                client=client,
                on_log=on_log,
            )
            results[sym.upper()] = st
            if on_symbol_done is not None:
                on_symbol_done(idx, total, sym.upper(), st, time.perf_counter() - t0)
            await asyncio.sleep(delay_seconds)
    return results
