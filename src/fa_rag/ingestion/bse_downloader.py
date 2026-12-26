"""
Polite async BSE India fallback downloader for Annual Reports, Concall Transcripts,
and XBRL attachments (`data/filings/<COMPANY_ID>/` & `data/xbrl/<COMPANY_ID>/`).

Used as a fallback when NSE's archive serves truncated PDFs (`has_eof=False`) or
omits historical/recent filings. Reuses `DownloadedFilingMeta`, `infer_concall_quarter`,
and `compute_effective_pit_date` so downstream `filings_ingestor.py` and
`xbrl_loader.py` treat BSE and NSE artifacts uniformly.
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
from collections.abc import Callable
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import httpx

from fa_rag.ingestion.nse_downloader import compute_effective_pit_date
from fa_rag.ingestion.nse_filings_downloader import (
    _TRANSCRIPT_EXCLUDE_RE,
    _TRANSCRIPT_INCLUDE_RE,
    DownloadedFilingMeta,
    infer_concall_quarter,
)

logger = logging.getLogger(__name__)

BSE_BASE_URL = "https://www.bseindia.com"
BSE_API_BASE = "https://api.bseindia.com/BseIndiaAPI/api"
BSE_ATTACH_BASES = (
    f"{BSE_BASE_URL}/xml-data/corpfiling/AttachHis",
    f"{BSE_BASE_URL}/xml-data/corpfiling/AttachLive",
)
BSE_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Origin": BSE_BASE_URL,
    "Referer": f"{BSE_BASE_URL}/",
}
BSE_TIMEOUT = httpx.Timeout(connect=15.0, read=90.0, write=15.0, pool=15.0)


def normalize_bse_filename(raw_name: str) -> list[str]:
    """Return candidate BSE attachment filenames, fixing BSE's `.pdf.pdf` double-suffix quirk."""
    clean = (raw_name or "").strip().lstrip("/")
    if not clean:
        return []
    candidates = []
    if clean.lower().endswith(".pdf.pdf"):
        candidates.append(clean[:-4])
    candidates.append(clean)
    return list(dict.fromkeys(candidates))


def is_valid_pdf_bytes(payload: bytes) -> bool:
    """Verify a downloaded PDF starts with `%PDF-` and ends with `%%EOF` (not truncated)."""
    if len(payload) < 512:
        return False
    return payload[:5] == b"%PDF-" and b"%%EOF" in payload[-128:]


def is_valid_pdf_file(path: Path) -> bool:
    """Verify a PDF on disk starts with `%PDF-` and ends with `%%EOF` without reading the whole file."""
    try:
        size = path.stat().st_size
        if size < 512:
            return False
        with path.open("rb") as fh:
            head = fh.read(5)
            if head != b"%PDF-":
                return False
            fh.seek(-128, os.SEEK_END)
            tail = fh.read(128)
            return b"%%EOF" in tail
    except OSError:
        return False


def parse_bse_datetime(raw_dt: str | None) -> tuple[date, str | None]:
    """Parse BSE ISO-like `dt_tm` (`2026-07-11T23:58:21.8`) into `(published_date, iso_ts)`."""
    if not raw_dt:
        return date.today(), None
    txt = str(raw_dt).strip()
    for fmt in ("%Y-%m-%dT%H:%M:%S.%f", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
        try:
            dt = datetime.strptime(txt[:26], fmt)
            return dt.date(), dt.isoformat()
        except ValueError:
            continue
    return date.today(), txt


async def _warm_bse_session(client: httpx.AsyncClient) -> None:
    """Hit BSE homepage to acquire Akamai `bm_s` / `bm_so` session cookies."""
    try:
        await client.get(f"{BSE_BASE_URL}/", timeout=BSE_TIMEOUT)
    except httpx.HTTPError as exc:
        logger.debug("BSE warmup failed: %s", exc)


async def _bse_get_json(
    client: httpx.AsyncClient,
    path: str,
    params: dict[str, Any],
) -> dict[str, Any] | None:
    """Execute a polite BSE JSON API GET with 403/429 cookie re-warmup retry."""
    url = f"{BSE_API_BASE}/{path.lstrip('/')}"
    for attempt in range(3):
        try:
            resp = await client.get(url, params=params, timeout=BSE_TIMEOUT)
            if resp.status_code in (401, 403) and attempt < 2:
                await _warm_bse_session(client)
                await asyncio.sleep(0.8 * (attempt + 1))
                continue
            if resp.status_code == 429 and attempt < 2:
                await asyncio.sleep(1.5 * (attempt + 1))
                continue
            if resp.status_code != 200:
                logger.debug("BSE API %s returned HTTP %s", path, resp.status_code)
                return None
            data = resp.json()
            return data if isinstance(data, dict) else None
        except (httpx.HTTPError, ValueError) as exc:
            logger.debug("BSE API %s error (attempt %d): %s", path, attempt + 1, exc)
            await asyncio.sleep(0.6 * (attempt + 1))
    return None


async def _download_bse_attachment(
    client: httpx.AsyncClient,
    raw_name: str,
    *,
    require_pdf: bool = False,
) -> tuple[bytes | None, str]:
    """Try `AttachHis` and `AttachLive` across normalized candidate filenames."""
    for fname in normalize_bse_filename(raw_name):
        for base in BSE_ATTACH_BASES:
            url = f"{base}/{fname}"
            try:
                resp = await client.get(url, timeout=BSE_TIMEOUT)
                if resp.status_code == 200 and resp.content:
                    if require_pdf and not is_valid_pdf_bytes(resp.content):
                        logger.debug("BSE attachment %s failed PDF EOF/header check", url)
                        continue
                    return resp.content, url
            except httpx.HTTPError as exc:
                logger.debug("BSE download error %s: %s", url, exc)
    return None, ""


async def fetch_bse_annual_reports(
    client: httpx.AsyncClient,
    *,
    company_id: str,
    bse_code: str,
    output_dir: Path,
    limit: int = 1,
    overwrite_invalid: bool = True,
) -> dict[str, int]:
    """Download valid Annual Report PDFs from BSE `AnnualReport/w` with PIT sidecars."""
    stats = {"downloaded": 0, "skipped": 0, "failed": 0}
    data = await _bse_get_json(client, "AnnualReport/w", {"scripcode": bse_code})
    rows = (data or {}).get("Table") or []
    if not isinstance(rows, list) or not rows:
        return stats

    co_dir = output_dir / company_id
    co_dir.mkdir(parents=True, exist_ok=True)

    # Deduplicate by fiscal year keeping newest dt_tm
    by_yr: dict[str, dict[str, Any]] = {}
    for row in rows:
        yr = str(row.get("year") or "").strip()
        fn = str(row.get("file_name") or "").strip()
        if not re.fullmatch(r"20\d{2}", yr) or not fn:
            continue
        prev = by_yr.get(yr)
        if prev is None or str(row.get("dt_tm") or "") > str(prev.get("dt_tm") or ""):
            by_yr[yr] = row

    for yr in sorted(by_yr.keys(), reverse=True)[:limit]:
        row = by_yr[yr]
        yy = int(yr) % 100
        dest = co_dir / f"{company_id}_FY{yy:02d}_annual_report.pdf"
        if dest.exists() and (not overwrite_invalid or is_valid_pdf_file(dest)):
            stats["skipped"] += 1
            continue

        pdf_bytes, src_url = await _download_bse_attachment(
            client, str(row["file_name"]), require_pdf=True
        )
        if not pdf_bytes:
            stats["failed"] += 1
            continue

        pub_dt, ts_str = parse_bse_datetime(str(row.get("dt_tm") or ""))
        eff_dt, _ = compute_effective_pit_date(ts_str, fallback_date=pub_dt)
        dest.write_bytes(pdf_bytes)
        meta = DownloadedFilingMeta(
            company_id=company_id,
            doc_type="annual_report",
            period=f"FY{yy:02d}",
            published_on=pub_dt,
            effective_pit_date=eff_dt,
            broadcast_timestamp=ts_str,
            source_endpoint="bse:/BseIndiaAPI/api/AnnualReport/w",
            source_url=src_url,
            announcement_desc=f"BSE Annual Report {yr}",
        )
        dest.with_suffix(".pdf.meta.json").write_text(
            meta.model_dump_json(indent=2), encoding="utf-8"
        )
        stats["downloaded"] += 1
        logger.info("BSE AR saved: %s (%.2f MB)", dest.name, len(pdf_bytes) / 1e6)
    return stats


async def fetch_bse_concall_transcripts(
    client: httpx.AsyncClient,
    *,
    company_id: str,
    bse_code: str,
    output_dir: Path,
    limit: int = 4,
    lookback_days: int = 500,
) -> dict[str, int]:
    """Download Earnings Concall Transcript PDFs from BSE `AnnSubCategoryGetData/w`."""
    stats = {"downloaded": 0, "skipped": 0, "failed": 0}
    to_dt = date.today()
    from_dt = to_dt - timedelta(days=lookback_days)
    all_rows: list[dict[str, Any]] = []
    for page in range(1, 5):
        data = await _bse_get_json(
            client,
            "AnnSubCategoryGetData/w",
            {
                "pageno": page,
                "strCat": "-1",
                "strPrevDate": from_dt.strftime("%Y%m%d"),
                "strScrip": bse_code,
                "strSearch": "P",
                "strToDate": to_dt.strftime("%Y%m%d"),
                "strType": "C",
                "subcategory": "",
            },
        )
        tbl = (data or {}).get("Table") or []
        if not isinstance(tbl, list) or not tbl:
            break
        all_rows.extend(tbl)
        if len(tbl) < 50:
            break

    co_dir = output_dir / company_id
    co_dir.mkdir(parents=True, exist_ok=True)
    matched: list[tuple[date, str | None, str, str, str]] = []
    for row in all_rows:
        headline = str(row.get("HEADLINE") or row.get("NEWSSUB") or "").strip()
        att = str(row.get("ATTACHMENTNAME") or "").strip()
        if not att or not att.lower().endswith(".pdf"):
            continue
        if not _TRANSCRIPT_INCLUDE_RE.search(headline) or _TRANSCRIPT_EXCLUDE_RE.search(headline):
            continue
        pub_dt, ts_str = parse_bse_datetime(str(row.get("DT_TM") or row.get("NEWS_DT") or ""))
        q_lbl = infer_concall_quarter(pub_dt, headline)
        matched.append((pub_dt, ts_str, q_lbl, att, headline))

    # Keep newest per quarter, up to `limit`
    seen_q: set[str] = set()
    for pub_dt, ts_str, q_lbl, att, headline in sorted(matched, key=lambda x: x[0], reverse=True):
        if q_lbl in seen_q:
            continue
        seen_q.add(q_lbl)
        dest = co_dir / f"{company_id}_{q_lbl}_concall_{pub_dt.strftime('%Y%m%d')}.pdf"
        if dest.exists() and is_valid_pdf_file(dest):
            stats["skipped"] += 1
        else:
            pdf_bytes, src_url = await _download_bse_attachment(client, att, require_pdf=True)
            if not pdf_bytes:
                stats["failed"] += 1
                continue
            eff_dt, _ = compute_effective_pit_date(ts_str, fallback_date=pub_dt)
            dest.write_bytes(pdf_bytes)
            meta = DownloadedFilingMeta(
                company_id=company_id,
                doc_type="concall",
                period=q_lbl,
                published_on=pub_dt,
                effective_pit_date=eff_dt,
                broadcast_timestamp=ts_str,
                source_endpoint="bse:/BseIndiaAPI/api/AnnSubCategoryGetData/w",
                source_url=src_url,
                announcement_desc=headline[:300],
            )
            dest.with_suffix(".pdf.meta.json").write_text(
                meta.model_dump_json(indent=2), encoding="utf-8"
            )
            stats["downloaded"] += 1
            logger.info("BSE Concall saved: %s (%.2f KB)", dest.name, len(pdf_bytes) / 1e3)
        if len(seen_q) >= limit:
            break
    return stats


async def fetch_bse_xbrl_attachments(
    client: httpx.AsyncClient,
    *,
    company_id: str,
    bse_code: str,
    output_dir: Path,
    lookback_days: int = 1800,
) -> dict[str, int]:
    """Fetch any `.xml` XBRL attachments exposed via BSE announcements (`XML_NAME`)."""
    stats = {"downloaded": 0, "skipped": 0, "failed": 0}
    to_dt = date.today()
    from_dt = to_dt - timedelta(days=lookback_days)
    data = await _bse_get_json(
        client,
        "AnnSubCategoryGetData/w",
        {
            "pageno": 1,
            "strCat": "Result",
            "strPrevDate": from_dt.strftime("%Y%m%d"),
            "strScrip": bse_code,
            "strSearch": "P",
            "strToDate": to_dt.strftime("%Y%m%d"),
            "strType": "C",
            "subcategory": "",
        },
    )
    rows = (data or {}).get("Table") or []
    if not isinstance(rows, list):
        return stats

    co_dir = output_dir / company_id
    co_dir.mkdir(parents=True, exist_ok=True)
    for row in rows:
        xml_name = str(row.get("XML_NAME") or "").strip()
        if not xml_name or not xml_name.lower().endswith(".xml"):
            continue
        dest = co_dir / f"{company_id}_BSE_{Path(xml_name).name}"
        if dest.exists():
            stats["skipped"] += 1
            continue
        xml_bytes, src_url = await _download_bse_attachment(client, xml_name, require_pdf=False)
        if not xml_bytes or b"<" not in xml_bytes[:64]:
            stats["failed"] += 1
            continue
        pub_dt, ts_str = parse_bse_datetime(str(row.get("DT_TM") or row.get("NEWS_DT") or ""))
        eff_dt, _ = compute_effective_pit_date(ts_str, fallback_date=pub_dt)
        from fa_rag.ingestion.nse_downloader import DownloadedXbrlMeta
        from fa_rag.ingestion.xbrl_parser import detect_xbrl_filing_kind

        detected_kind = detect_xbrl_filing_kind(xml_bytes)
        filing_kind_val = (
            detected_kind
            if detected_kind in ("xbrl_reg33", "xbrl_reg31", "xbrl_reg23_9")
            else "xbrl_reg33"
        )
        sidecar_meta = DownloadedXbrlMeta(
            company_id=company_id,
            filing_kind=filing_kind_val,
            source_endpoint="bse_corp_ann",
            available_from=eff_dt,
            effective_pit_date=eff_dt,
            broadcast_timestamp=ts_str,
            source_url=src_url or "",
        )
        dest.write_bytes(xml_bytes)
        dest.with_suffix(".meta.json").write_text(
            sidecar_meta.model_dump_json(indent=2),
            encoding="utf-8",
        )
        stats["downloaded"] += 1
    return stats


async def fetch_bse_fallback_for_symbols(
    targets: list[tuple[str, str]],
    *,
    filings_dir: Path = Path("data/filings"),
    xbrl_dir: Path = Path("data/xbrl"),
    fetch_ar: bool = True,
    fetch_concall: bool = True,
    fetch_xbrl: bool = False,
    limit_ar: int = 1,
    limit_concall: int = 4,
    delay_seconds: float = 0.6,
    progress_cb: Callable[[str], None] | None = None,
) -> dict[str, dict[str, int]]:
    """Run BSE fallback downloads for a list of `(company_id, bse_code)` tuples."""
    totals: dict[str, dict[str, int]] = {
        "ar": {"downloaded": 0, "skipped": 0, "failed": 0},
        "concall": {"downloaded": 0, "skipped": 0, "failed": 0},
        "xbrl": {"downloaded": 0, "skipped": 0, "failed": 0},
    }
    async with httpx.AsyncClient(
        headers=BSE_HEADERS, timeout=BSE_TIMEOUT, follow_redirects=True
    ) as client:
        await _warm_bse_session(client)
        for idx, (cid, bse_code) in enumerate(targets, start=1):
            if not bse_code:
                continue
            if fetch_ar:
                st = await fetch_bse_annual_reports(
                    client, company_id=cid, bse_code=bse_code, output_dir=filings_dir, limit=limit_ar
                )
                for k in totals["ar"]:
                    totals["ar"][k] += st[k]
                if progress_cb:
                    progress_cb(f"[{idx}/{len(targets)}] {cid} ({bse_code}) AR: {st}")
            if fetch_concall:
                st = await fetch_bse_concall_transcripts(
                    client,
                    company_id=cid,
                    bse_code=bse_code,
                    output_dir=filings_dir,
                    limit=limit_concall,
                )
                for k in totals["concall"]:
                    totals["concall"][k] += st[k]
                if progress_cb:
                    progress_cb(f"[{idx}/{len(targets)}] {cid} ({bse_code}) Concall: {st}")
            if fetch_xbrl:
                st = await fetch_bse_xbrl_attachments(
                    client, company_id=cid, bse_code=bse_code, output_dir=xbrl_dir
                )
                for k in totals["xbrl"]:
                    totals["xbrl"][k] += st[k]
                if progress_cb:
                    progress_cb(f"[{idx}/{len(targets)}] {cid} ({bse_code}) XBRL: {st}")
            if idx < len(targets) and delay_seconds > 0:
                await asyncio.sleep(delay_seconds)
    return totals
