"""
Polite async NSE India XBRL filing downloader (`data/xbrl/<COMPANY_ID>/`).

Automates downloading official SEBI LODR XBRL XML filings straight from NSE's public
corporate filings JSON APIs using `httpx.AsyncClient` with browser-like headers, redirect
support (`.com` -> `.in`), revision deduplication, and modest rate limiting (no browser
needed):

  1. **SEBI Integrated Filing — Financials** (`api/integrated-filing-results`, exact
     `type="Integrated Filing- Financials"` with space after hyphen): covers Q3FY25+
     Consolidated & Standalone financial results. Deduplicates by
     `(symbol, qe_Date, consolidated)` keeping the latest revision (`type_Sub == "Revision"`
     or newest `broadcast_Date` / `seq_Id`).
  2. **Legacy Reg-33 Financial Results** (`api/corporates-financial-results`): covers
     historical pre-2025 Quarterly & Annual Reg-33 XMLs for full 5-year lookback.
  3. **Reg-31 Shareholding Pattern** (`api/corporate-share-holdings-master`): quarterly
     SHP XMLs supplying promoter %, pledged %, FII/DII/public %, and `shares_outstanding`.

Point-in-Time (PIT) Sidecar Guarantee:
  For every saved `.xml` file, this module writes a matching `.meta.json` sidecar storing
  the filing's exact NSE `broadcast_Date` (`available_from`), `basis` (`consolidated` vs
  `standalone`), `source_url`, and `seq_id`. `xbrl_loader.py` reads this sidecar so
  PostgreSQL `available_from` reflects the true exchange publication date rather than
  the local download date (eliminating look-ahead leakage).
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from collections.abc import Callable
from datetime import date, datetime, timedelta, timezone
from datetime import time as dt_time
from pathlib import Path
from typing import Literal

import httpx
from pydantic import BaseModel

# India Standard Time (UTC+05:30, no DST) & NSE regular equity market close (15:30 IST).
IST = timezone(timedelta(hours=5, minutes=30))
NSE_MARKET_CLOSE_IST = dt_time(15, 30, 0)

# NSE migrated its main web/API portal from nseindia.com -> nseindia.in in 2026;
# using `.in` directly avoids slow `.com -> .in` redirects on every API call.
NSE_BASE_URL = "https://www.nseindia.in"
NSE_TIMEOUT = httpx.Timeout(connect=10.0, read=25.0, write=10.0, pool=10.0)
NSE_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": f"{NSE_BASE_URL}/companies-listing/corporate-integrated-filing",
}


class DownloadedXbrlMeta(BaseModel):
    """Sidecar metadata persisted next to each downloaded NSE XBRL XML (`*.meta.json`).

    Captures the exchange's original broadcast date (`available_from`) and revision
    flags so downstream loaders (`xbrl_loader.py`) preserve strict Point-in-Time (PIT)
    visibility instead of using the local download timestamp.

    Example:
        >>> meta = DownloadedXbrlMeta(
        ...     company_id="INFY",
        ...     filing_kind="xbrl_reg33",
        ...     source_endpoint="integrated-filing-results",
        ...     basis="consolidated",
        ...     period_end_raw="31-Dec-2025",
        ...     available_from=date(2026, 1, 16),
        ...     source_url="https://www.nseindia.in/api/xbrl/12345.xml",
        ... )
    """

    company_id: str
    filing_kind: Literal["xbrl_reg33", "xbrl_reg31", "xbrl_reg23_9"]
    source_endpoint: str
    basis: Literal["consolidated", "standalone"] | None = None
    period_end_raw: str | None = None
    available_from: date
    effective_pit_date: date | None = None
    broadcast_timestamp: str | None = None
    seq_id: str | None = None
    is_revision: bool = False
    source_url: str


def parse_nse_broadcast_date(raw: str | None, fallback: date | None = None) -> date:
    """
    Parse NSE filing broadcast timestamps such as `'30-Oct-2026 21:32:55'`,
    `'21-OCT-2026 16:25:15'`, `'16-Jan-2025 20:20'`, or `'30-SEP-2026'` into a `date`.

    Falls back to `fallback` (or `date.today()` if omitted) when `raw` is empty or
    does not match any known NSE date format.

    Example:
        >>> parse_nse_broadcast_date("30-Oct-2026 21:32:55")
        datetime.date(2026, 10, 30)
        >>> parse_nse_broadcast_date("21-OCT-2026")
        datetime.date(2026, 10, 21)
    """
    if raw:
        # Take only the leading date token and normalize case (NSE mixes `OCT` and `Oct`).
        token = raw.strip().split()[0]
        for fmt in ("%d-%b-%Y", "%d-%B-%Y", "%Y-%m-%d", "%d/%m/%Y"):
            try:
                return datetime.strptime(token.title(), fmt).date()
            except ValueError:
                continue
    return fallback or date.today()


def _parse_nse_timestamp(raw: str | None) -> datetime:
    """Parse full NSE broadcast timestamp for revision ordering (newest wins).

    Returns `datetime.min` when `raw` is missing or unparseable so incomplete rows
    rank below valid timestamped revisions.

    Example:
        >>> _parse_nse_timestamp("16-Jan-2025 20:20")
        datetime.datetime(2025, 1, 16, 20, 20)
    """
    if not raw:
        return datetime.min
    txt = raw.strip()
    for fmt in ("%d-%b-%Y %H:%M:%S", "%d-%b-%Y %H:%M", "%d-%b-%Y", "%Y-%m-%d"):
        try:
            return datetime.strptime(txt.title(), fmt)
        except ValueError:
            continue
    return datetime.min


def compute_effective_pit_date(
    broadcast_timestamp: str | None,
    fallback_date: date,
) -> tuple[date, datetime | None]:
    """
    Convert an NSE broadcast timestamp (IST) into a close-to-close Point-in-Time
    `effective_pit_date` and timezone-aware `TIMESTAMPTZ`.

    NSE cash equities close at `15:30 IST`. Any filing broadcast strictly after `15:30 IST`
    (or on Saturday/Sunday) was NOT public at that calendar day's closing price, so its
    effective close-to-close PIT date advances to the next weekday (Mon-Fri).

    Example:
        >>> pit_dt, ts = compute_effective_pit_date("30-Oct-2026 21:32:55", date(2026, 10, 30))
        >>> pit_dt  # Oct 30 2026 is Friday -> next trading weekday is Monday Nov 2
        datetime.date(2026, 11, 2)
    """
    if not broadcast_timestamp:
        return fallback_date, None
    txt = broadcast_timestamp.strip()
    parsed_dt: datetime | None = None
    has_clock_time = False
    for fmt, has_time in (
        ("%d-%b-%Y %H:%M:%S", True),
        ("%d-%b-%Y %H:%M", True),
        ("%Y-%m-%d %H:%M:%S", True),
        ("%Y-%m-%dT%H:%M:%S", True),
        ("%d-%b-%Y", False),
        ("%Y-%m-%d", False),
    ):
        try:
            parsed_dt = datetime.strptime(txt.title() if "%b" in fmt else txt, fmt)
            has_clock_time = has_time
            break
        except ValueError:
            continue

    if parsed_dt is None:
        return fallback_date, None

    aware_ts = parsed_dt.replace(tzinfo=IST)
    eff_date = parsed_dt.date()
    if has_clock_time and parsed_dt.time() > NSE_MARKET_CLOSE_IST:
        eff_date = eff_date + timedelta(days=1)
    while eff_date.weekday() >= 5:
        eff_date = eff_date + timedelta(days=1)
    return eff_date, aware_ts


def _normalize_basis(raw: str | None) -> Literal["consolidated", "standalone"]:
    """Map NSE `consolidated` field strings to canonical `'consolidated'` or `'standalone'`.

    NSE APIs encode standalone filings inconsistently as `'Standalone'` or
    `'Non-Consolidated'`, while consolidated rows use `'Consolidated'`.

    Example:
        >>> _normalize_basis("Non-Consolidated")
        'standalone'
        >>> _normalize_basis("Consolidated")
        'consolidated'
    """
    low = (raw or "").strip().lower()
    if "non" in low or "stand" in low:
        return "standalone"
    return "consolidated"


def _safe_slug(raw: str) -> str:
    """Sanitize a date or sequence token into a filesystem-safe filename segment.

    Example:
        >>> _safe_slug("31-Dec-2025 / Rev 1")
        '31-Dec-2025_Rev_1'
    """
    return re.sub(r"[^A-Za-z0-9-]+", "_", raw.strip()).strip("_") or "unknown"


def deduplicate_integrated_filings(rows: list[dict]) -> list[dict]:
    """
    Deduplicate NSE Integrated Filing rows by `(symbol, qe_Date, consolidated)` keeping
    the latest revision (`type_Sub == "Revision"`, newest `revised_Date`/`broadcast_Date`,
    and highest numeric `seq_Id`).

    Example:
        >>> rows = [
        ...     {"symbol": "INFY", "qe_Date": "31-Dec-2025", "consolidated": "Consolidated",
        ...      "type_Sub": "Original", "broadcast_Date": "16-Jan-2026 16:00",
        ...      "seq_Id": "10", "xbrl": "https://www.nseindia.in/old.xml"},
        ...     {"symbol": "INFY", "qe_Date": "31-Dec-2025", "consolidated": "Consolidated",
        ...      "type_Sub": "Revision", "revised_Date": "17-Jan-2026 10:00",
        ...      "seq_Id": "11", "xbrl": "https://www.nseindia.in/rev.xml"},
        ... ]
        >>> [r["seq_Id"] for r in deduplicate_integrated_filings(rows)]
        ['11']
    """
    best: dict[tuple[str, str, str], dict] = {}
    for row in rows:
        if not row.get("xbrl"):
            continue
        sym = str(row.get("symbol", "")).upper()
        qe = str(row.get("qe_Date", "")).strip().upper()
        basis = _normalize_basis(row.get("consolidated"))
        key = (sym, qe, basis)

        prev = best.get(key)
        if prev is None:
            best[key] = row
            continue

        def _rank(r: dict) -> tuple[int, datetime, int]:
            # Rank Revisions strictly above Originals, then break ties by timestamp & seq_Id.
            is_rev = 1 if "revision" in str(r.get("type_Sub", "")).lower() else 0
            ts = _parse_nse_timestamp(r.get("revised_Date") or r.get("broadcast_Date"))
            try:
                seq = int(str(r.get("seq_Id", "0")).strip() or "0")
            except ValueError:
                seq = 0
            return (is_rev, ts, seq)

        if _rank(row) > _rank(prev):
            best[key] = row

    # Sort newest quarter-end / broadcast date first
    return sorted(
        best.values(),
        key=lambda r: _parse_nse_timestamp(r.get("broadcast_Date")),
        reverse=True,
    )


async def _warm_nse_session(
    client: httpx.AsyncClient,
    *,
    hard_timeout: float = 15.0,
) -> None:
    """
    Warm NSE session cookies (`nsit`/`nseappid`/WAF tokens) by hitting the NSE landing
    page before API calls or after an HTTP 401/403 challenge.
    """
    try:
        await asyncio.wait_for(client.get(f"{NSE_BASE_URL}/"), timeout=hard_timeout)
    except (httpx.HTTPError, TimeoutError):
        # Best-effort warmup; actual API errors are surfaced by `_safe_get`.
        pass


async def _safe_get(
    client: httpx.AsyncClient,
    url: str,
    *,
    params: dict[str, str] | None = None,
    hard_timeout: float = 20.0,
    retry_on_403: bool = True,
) -> httpx.Response:
    """
    Execute `client.get` wrapped in a hard `asyncio.wait_for` deadline with a single
    automatic cookie-refresh retry when NSE's Akamai/Cloudflare WAF returns HTTP 401/403.

    On Windows `SelectorEventLoop`, stalled TLS handshakes or unclosed sockets can
    occasionally outlive `httpx.Timeout`; `asyncio.wait_for` guarantees no single
    NSE request can ever hang past `hard_timeout` seconds.
    """
    resp = await asyncio.wait_for(client.get(url, params=params), timeout=hard_timeout)
    if retry_on_403 and resp.status_code in (401, 403):
        # Refresh WAF/session cookies once and pause briefly before retrying.
        await _warm_nse_session(client, hard_timeout=min(15.0, hard_timeout))
        await asyncio.sleep(0.5)
        resp = await asyncio.wait_for(client.get(url, params=params), timeout=hard_timeout)
    return resp


async def fetch_symbol_xbrl_filings(
    symbol: str,
    *,
    output_root: Path = Path("data/xbrl"),
    limit_integrated: int = 8,
    limit_legacy_reg33: int = 0,
    limit_legacy_annual: int = 0,
    limit_shp: int = 4,
    limit_rpt: int = 0,
    delay_seconds: float = 0.6,
    skip_existing: bool = True,
    client: httpx.AsyncClient | None = None,
    on_log: Callable[[str], None] | None = None,
) -> dict[str, int]:
    """
    Download NSE XBRL XML filings + `.meta.json` PIT sidecars for one NSE symbol into
    `data/xbrl/<SYMBOL>/`.

    Rate-limited and safe to re-run (`skip_existing=True` skips already-downloaded XMLs).
    Collects metadata across up to four NSE endpoints first (Integrated Financials, Legacy
    Reg-33, Reg-31 SHP, Reg-23(9) RPT), then fetches each queued XML sequentially.

    Returns:
        Counts dict with keys `"downloaded"`, `"skipped_existing"`, and `"failed"`.

    Example:
        >>> stats = await fetch_symbol_xbrl_filings("INFY", limit_integrated=4, limit_shp=2)
        >>> sorted(stats.keys())
        ['downloaded', 'failed', 'skipped_existing']
    """
    sym = symbol.upper()
    out_dir = output_root / sym
    out_dir.mkdir(parents=True, exist_ok=True)

    stats = {"downloaded": 0, "skipped_existing": 0, "failed": 0}

    def _log(msg: str) -> None:
        if on_log is not None:
            on_log(msg)

    own_client = client is None
    if own_client:
        client = httpx.AsyncClient(headers=NSE_HEADERS, follow_redirects=True, timeout=NSE_TIMEOUT)

    assert client is not None
    try:
        if own_client and not client.cookies:
            await _warm_nse_session(client)
        download_queue: list[tuple[str, DownloadedXbrlMeta]] = []
        if_count = 0
        leg_count = 0
        shp_count = 0
        rpt_count = 0

        # 1. SEBI Integrated Filing — Financials (Q3FY25+ Consolidated & Standalone)
        if limit_integrated > 0:
            try:
                r_if = await _safe_get(
                    client,
                    f"{NSE_BASE_URL}/api/integrated-filing-results",
                    params={
                        "index": "equities",
                        "symbol": sym,
                        # Exact spelling with space after hyphen is mandatory for NSE API!
                        "type": "Integrated Filing- Financials",
                    },
                )
                if r_if.status_code == 200:
                    raw_data = r_if.json().get("data", [])
                    if isinstance(raw_data, list):
                        deduped = deduplicate_integrated_filings(raw_data)[:limit_integrated]
                        for row in deduped:
                            xurl = str(row["xbrl"])
                            qe = _safe_slug(str(row.get("qe_Date", "unknown")))
                            basis = _normalize_basis(row.get("consolidated"))
                            seq_id = _safe_slug(str(row.get("seq_Id", "0")))
                            fname = f"{sym}_IF_{qe}_{basis}_{seq_id}.xml"
                            bdate_raw = row.get("revised_Date") or row.get("broadcast_Date")
                            raw_avail = parse_nse_broadcast_date(bdate_raw)
                            eff_pit, _ = compute_effective_pit_date(bdate_raw, raw_avail)
                            meta = DownloadedXbrlMeta(
                                company_id=sym,
                                filing_kind="xbrl_reg33",
                                source_endpoint="integrated-filing-results",
                                basis=basis,
                                period_end_raw=row.get("qe_Date"),
                                available_from=raw_avail,
                                effective_pit_date=eff_pit,
                                broadcast_timestamp=bdate_raw,
                                seq_id=str(row.get("seq_Id", "")),
                                is_revision="revision" in str(row.get("type_Sub", "")).lower(),
                                source_url=xurl,
                            )
                            download_queue.append((fname, meta))
                            if_count += 1
                else:
                    stats["failed"] += 1
                    _log(f"WARN {sym} integrated-filing-results HTTP {r_if.status_code}")
            except (httpx.HTTPError, TimeoutError, ValueError) as exc:
                stats["failed"] += 1
                _log(f"WARN {sym} integrated-filing-results error: {type(exc).__name__}: {exc}")
            if delay_seconds > 0:
                await asyncio.sleep(delay_seconds)

        # 2. Legacy Reg-33 Financials (pre-2025 historical quarters/annuals for 5Y depth)
        if limit_legacy_reg33 > 0:
            try:
                r_leg = await _safe_get(
                    client,
                    f"{NSE_BASE_URL}/api/corporates-financial-results",
                    params={"index": "equities", "symbol": sym, "period": "Quarterly"},
                )
                if r_leg.status_code == 200:
                    raw_leg = r_leg.json()
                    if isinstance(raw_leg, list):
                        seen_leg: set[tuple[str, str]] = set()
                        added = 0
                        for row in raw_leg:
                            xurl = row.get("xbrl")
                            if not xurl or not str(xurl).startswith("http"):
                                continue
                            to_dt = _safe_slug(str(row.get("toDate", "unknown")))
                            basis = _normalize_basis(row.get("consolidated"))
                            if (to_dt, basis) in seen_leg:
                                continue
                            seen_leg.add((to_dt, basis))
                            seq = _safe_slug(str(row.get("seqNumber", added)))
                            fname = f"{sym}_REG33_{to_dt}_{basis}_{seq}.xml"
                            bdate_raw = row.get("broadCastDate") or row.get("filingDate")
                            raw_avail = parse_nse_broadcast_date(bdate_raw)
                            eff_pit, _ = compute_effective_pit_date(bdate_raw, raw_avail)
                            meta = DownloadedXbrlMeta(
                                company_id=sym,
                                filing_kind="xbrl_reg33",
                                source_endpoint="corporates-financial-results",
                                basis=basis,
                                period_end_raw=row.get("toDate"),
                                available_from=raw_avail,
                                effective_pit_date=eff_pit,
                                broadcast_timestamp=bdate_raw,
                                seq_id=str(row.get("seqNumber", "")),
                                source_url=str(xurl),
                            )
                            download_queue.append((fname, meta))
                            added += 1
                            leg_count += 1
                            if added >= limit_legacy_reg33:
                                break
                else:
                    stats["failed"] += 1
                    _log(f"WARN {sym} corporates-financial-results HTTP {r_leg.status_code}")
            except (httpx.HTTPError, TimeoutError, ValueError) as exc:
                stats["failed"] += 1
                _log(f"WARN {sym} corporates-financial-results error: {type(exc).__name__}: {exc}")
            if delay_seconds > 0:
                await asyncio.sleep(delay_seconds)

        # 2B. Legacy Pre-2025 Annual Reg-33 Financial Results (12M FY20-FY24 for 5Y history)
        if limit_legacy_annual > 0:
            try:
                r_ann = await _safe_get(
                    client,
                    f"{NSE_BASE_URL}/api/corporates-financial-results",
                    params={"index": "equities", "symbol": sym, "period": "Annual"},
                )
                if r_ann.status_code == 200:
                    raw_ann = r_ann.json()
                    if isinstance(raw_ann, list):
                        seen_ann: set[tuple[str, str]] = set()
                        added_ann = 0
                        for row in raw_ann:
                            xurl = row.get("xbrl")
                            if not xurl or not str(xurl).startswith("http"):
                                continue
                            to_dt = _safe_slug(str(row.get("toDate", "unknown")))
                            basis = _normalize_basis(row.get("consolidated"))
                            if (to_dt, basis) in seen_ann:
                                continue
                            seen_ann.add((to_dt, basis))
                            seq = _safe_slug(str(row.get("seqNumber", added_ann)))
                            fname = f"{sym}_REG33_ANNUAL_{to_dt}_{basis}_{seq}.xml"
                            bdate_raw = row.get("broadCastDate") or row.get("filingDate")
                            raw_avail = parse_nse_broadcast_date(bdate_raw)
                            eff_pit, _ = compute_effective_pit_date(bdate_raw, raw_avail)
                            meta = DownloadedXbrlMeta(
                                company_id=sym,
                                filing_kind="xbrl_reg33",
                                source_endpoint="corporates-financial-results-annual",
                                basis=basis,
                                period_end_raw=row.get("toDate"),
                                available_from=raw_avail,
                                effective_pit_date=eff_pit,
                                broadcast_timestamp=bdate_raw,
                                seq_id=str(row.get("seqNumber", "")),
                                source_url=str(xurl),
                            )
                            download_queue.append((fname, meta))
                            added_ann += 1
                            leg_count += 1
                            if added_ann >= limit_legacy_annual:
                                break
                else:
                    stats["failed"] += 1
                    _log(f"WARN {sym} corporates-financial-results (Annual) HTTP {r_ann.status_code}")
            except (httpx.HTTPError, TimeoutError, ValueError) as exc:
                stats["failed"] += 1
                _log(f"WARN {sym} corporates-financial-results (Annual) error: {type(exc).__name__}: {exc}")
            if delay_seconds > 0:
                await asyncio.sleep(delay_seconds)

        # 3. Quarterly Reg-31 Shareholding Pattern (SHP + shares_outstanding)
        if limit_shp > 0:
            try:
                r_shp = await _safe_get(
                    client,
                    f"{NSE_BASE_URL}/api/corporate-share-holdings-master",
                    params={"index": "equities", "symbol": sym},
                )
                if r_shp.status_code == 200:
                    raw_shp = r_shp.json()
                    if isinstance(raw_shp, list):
                        seen_q: set[str] = set()
                        added_shp = 0
                        for row in raw_shp:
                            xurl = row.get("xbrl")
                            if not xurl or not str(xurl).startswith("http"):
                                continue
                            q_dt = _safe_slug(str(row.get("date", "unknown")))
                            if q_dt in seen_q:
                                continue
                            seen_q.add(q_dt)
                            rec_id = _safe_slug(str(row.get("recordId", added_shp)))
                            fname = f"{sym}_SHP_{q_dt}_{rec_id}.xml"
                            bdate_raw = row.get("broadcastDate") or row.get("submissionDate")
                            raw_avail = parse_nse_broadcast_date(bdate_raw)
                            eff_pit, _ = compute_effective_pit_date(bdate_raw, raw_avail)
                            meta = DownloadedXbrlMeta(
                                company_id=sym,
                                filing_kind="xbrl_reg31",
                                source_endpoint="corporate-share-holdings-master",
                                basis=None,
                                period_end_raw=row.get("date"),
                                available_from=raw_avail,
                                effective_pit_date=eff_pit,
                                broadcast_timestamp=bdate_raw,
                                seq_id=str(row.get("recordId", "")),
                                source_url=str(xurl),
                            )
                            download_queue.append((fname, meta))
                            added_shp += 1
                            shp_count += 1
                            if added_shp >= limit_shp:
                                break
                else:
                    stats["failed"] += 1
                    _log(f"WARN {sym} corporate-share-holdings-master HTTP {r_shp.status_code}")
            except (httpx.HTTPError, TimeoutError, ValueError) as exc:
                stats["failed"] += 1
                _log(f"WARN {sym} corporate-share-holdings-master error: {type(exc).__name__}: {exc}")
            if delay_seconds > 0:
                await asyncio.sleep(delay_seconds)

        # 4. Half-Yearly SEBI Reg-23(9) Related Party Transactions (RPT) XBRL
        if limit_rpt > 0:
            try:
                r_rpt = await _safe_get(
                    client,
                    f"{NSE_BASE_URL}/api/corporate-related-party-transactions",
                    params={"index": "equities", "symbol": sym},
                )
                if r_rpt.status_code == 200:
                    payload_rpt = r_rpt.json()
                    raw_rpt = (
                        payload_rpt.get("data", [])
                        if isinstance(payload_rpt, dict)
                        else payload_rpt
                    )
                    if isinstance(raw_rpt, list):
                        seen_rpt: set[str] = set()
                        added_rpt = 0
                        for row in raw_rpt:
                            xurl = row.get("xbrl") or row.get("xbrlFile") or row.get("attachment")
                            if not xurl or not str(xurl).startswith("http"):
                                continue
                            p_end = _safe_slug(
                                str(
                                    row.get("toDate")
                                    or row.get("periodEnd")
                                    or row.get("filingDate")
                                    or f"rpt_{added_rpt}"
                                )
                            )
                            if p_end in seen_rpt:
                                continue
                            seen_rpt.add(p_end)
                            seq_rpt = _safe_slug(
                                str(row.get("seqId") or row.get("seqNumber") or added_rpt)
                            )
                            fname = f"{sym}_RPT_{p_end}_{seq_rpt}.xml"
                            bdate_raw = (
                                row.get("broadcastDate")
                                or row.get("broadCastDate")
                                or row.get("filingDate")
                                or row.get("submissionDate")
                            )
                            raw_avail = parse_nse_broadcast_date(bdate_raw)
                            eff_pit, _ = compute_effective_pit_date(bdate_raw, raw_avail)
                            meta = DownloadedXbrlMeta(
                                company_id=sym,
                                filing_kind="xbrl_reg23_9",
                                source_endpoint="corporate-related-party-transactions",
                                basis=None,
                                period_end_raw=row.get("toDate") or row.get("periodEnd"),
                                available_from=raw_avail,
                                effective_pit_date=eff_pit,
                                broadcast_timestamp=bdate_raw,
                                seq_id=str(row.get("seqId") or row.get("seqNumber") or ""),
                                source_url=str(xurl),
                            )
                            download_queue.append((fname, meta))
                            added_rpt += 1
                            rpt_count += 1
                            if added_rpt >= limit_rpt:
                                break
                elif r_rpt.status_code == 404:
                    # NSE retired standalone `/api/corporate-related-party-transactions` after
                    # SEBI Integrated Filings merged Reg-23(9) RPTs into `integrated-filing-results`.
                    _log(
                        f"INFO {sym} corporate-related-party-transactions HTTP 404 "
                        "(retired endpoint; RPTs are embedded in Integrated Filings)"
                    )
                else:
                    stats["failed"] += 1
                    _log(
                        f"WARN {sym} corporate-related-party-transactions HTTP {r_rpt.status_code}"
                    )
            except (httpx.HTTPError, TimeoutError, ValueError) as exc:
                stats["failed"] += 1
                _log(
                    f"WARN {sym} corporate-related-party-transactions error: "
                    f"{type(exc).__name__}: {exc}"
                )
            if delay_seconds > 0:
                await asyncio.sleep(delay_seconds)

        _log(
            f"  {sym}: queued {len(download_queue)} XMLs "
            f"(IF={if_count}, legacy={leg_count}, SHP={shp_count}, RPT={rpt_count})"
        )

        # Download queued XML files politely one by one
        for fname, meta in download_queue:
            xml_path = out_dir / fname
            meta_path = xml_path.with_suffix(".meta.json")
            if skip_existing and xml_path.exists() and meta_path.exists():
                stats["skipped_existing"] += 1
                continue

            try:
                xr = await _safe_get(client, meta.source_url, hard_timeout=25.0)
                if xr.status_code == 200 and xr.content.lstrip().startswith(b"<"):
                    xml_path.write_bytes(xr.content)
                    meta_path.write_text(
                        json.dumps(meta.model_dump(mode="json"), indent=2),
                        encoding="utf-8",
                    )
                    stats["downloaded"] += 1
                else:
                    # NSE occasionally returns HTTP 200 with a JSON/HTML error page instead of XML.
                    stats["failed"] += 1
                    _log(f"WARN {sym} {fname}: HTTP {xr.status_code} ({len(xr.content)} B)")
            except (httpx.HTTPError, TimeoutError) as exc:
                stats["failed"] += 1
                _log(f"WARN {sym} {fname}: {type(exc).__name__}: {exc}")

            if delay_seconds > 0:
                await asyncio.sleep(delay_seconds)

    finally:
        if own_client:
            await client.aclose()

    return stats


async def fetch_multiple_symbols_xbrl(
    symbols: list[str],
    *,
    output_root: Path = Path("data/xbrl"),
    limit_integrated: int = 8,
    limit_legacy_reg33: int = 0,
    limit_legacy_annual: int = 0,
    limit_shp: int = 4,
    limit_rpt: int = 0,
    delay_seconds: float = 0.6,
    skip_existing: bool = True,
    on_symbol_done: Callable[[int, int, str, dict[str, int], float], None] | None = None,
    on_log: Callable[[str], None] | None = None,
) -> dict[str, dict[str, int]]:
    """
    Politely download NSE XBRL XML filings for a list of symbols sharing one `httpx.AsyncClient`
    session (sequentially, respecting NSE archive rate limits) with optional live per-symbol
    progress and warning logs.

    Sharing a single warmed client preserves `nsit`/`nseappid` cookies across symbols and
    prevents triggering Akamai/Cloudflare rate-limit blocks.

    Example:
        >>> summary = await fetch_multiple_symbols_xbrl(["TCS", "INFY"], limit_integrated=4)
        >>> set(summary.keys()) == {"TCS", "INFY"}
        True
    """
    results: dict[str, dict[str, int]] = {}
    total = len(symbols)
    async with httpx.AsyncClient(
        headers=NSE_HEADERS, follow_redirects=True, timeout=NSE_TIMEOUT
    ) as client:
        await _warm_nse_session(client)
        for idx, sym in enumerate(symbols, start=1):
            sym_u = sym.upper()
            if on_log is not None:
                on_log(f"[{idx}/{total}] {sym_u}: fetching NSE metadata...")
            t0 = time.perf_counter()
            sym_stats = await fetch_symbol_xbrl_filings(
                sym_u,
                output_root=output_root,
                limit_integrated=limit_integrated,
                limit_legacy_reg33=limit_legacy_reg33,
                limit_legacy_annual=limit_legacy_annual,
                limit_shp=limit_shp,
                limit_rpt=limit_rpt,
                delay_seconds=delay_seconds,
                skip_existing=skip_existing,
                client=client,
                on_log=on_log,
            )
            results[sym_u] = sym_stats
            if on_symbol_done is not None:
                on_symbol_done(idx, total, sym_u, sym_stats, time.perf_counter() - t0)
    return results
