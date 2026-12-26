"""
NSE Bhavcopy price parser & auditable Indian corporate-action normalizers (Phase 0).

Design invariants (v2.6):
- Supports BOTH modern SEBI/NSE UDiFF Bhavcopy CSV (`TckrSymb`, `SctySrs`, `TradDt`,
  `OpnPric`, `HghPric`, `LwPric`, `ClsPric`, `TtlTradgVol`) and legacy NSE CM Bhavcopy
  CSV (`SYMBOL`, `SERIES`, `TIMESTAMP`, `OPEN`, `HIGH`, `LOW`, `CLOSE`, `TOTTRDQTY`).
- Strictly separates corporate-action multipliers matching `001_initial_schema.sql`:
  1. `split` / `bonus` / `rights` (TERP): sets `split_bonus_factor <= 1.0` (applied to
     prices, per-share EPS/DPS/BVPS, and inversely `1 / factor` to `shares_outstanding`);
     keeps `price_adj_multiplier = 1.0`.
  2. `demerger` (NSE SPOS): sets `price_adj_multiplier` ONLY (applied strictly to `prices`,
     NEVER to EPS/DPS/BVPS or `shares_outstanding`); keeps `split_bonus_factor = 1.0`.
  3. `dividend`: records `cash_dividend_inr` ONLY; keeps both multipliers at `1.0` so cash
     dividends never corrupt historical P/E price series.
"""

from __future__ import annotations

import asyncio
import csv
import io
import re
import zipfile
from datetime import date, datetime, timedelta
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Literal

import httpx
import yaml
from pydantic import BaseModel, Field

EQUITY_SERIES = {"EQ", "BE", "BZ", "ST"}
_SERIES_PRIORITY = {"EQ": 0, "BE": 1, "BZ": 2, "ST": 3}
CRORE = Decimal(10000000)
DEFAULT_CORP_ACTION_OVERRIDES_PATH = Path("config/corporate_actions_overrides.yaml")
NSE_ARCHIVE_BHAVCOPY_URL = (
    "https://nsearchives.nseindia.com/content/cm/BhavCopy_NSE_CM_0_0_0_{ymd}_F_0000.csv.zip"
)
NSE_ARCHIVE_SEC_BHAVDATA_URL = (
    "https://nsearchives.nseindia.com/products/content/sec_bhavdata_full_{dmy}.csv"
)
NSE_CORP_ACTIONS_URL = "https://www.nseindia.in/api/corporates-corporateActions"
NSE_MARKET_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "*/*",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://www.nseindia.in/all-reports",
}

# Match both plural (`Rs.`, `Rs`, `INR`) and singular (`Re.`, `Re`) NSE dividend announcements
_DIVIDEND_RE = re.compile(r"(?:rs\.?|re\.?|inr)\s*(\d+(?:\.\d+)?)", re.IGNORECASE)
_BONUS_RE = re.compile(r"bonus\s+(\d+)\s*:\s*(\d+)", re.IGNORECASE)
_RIGHTS_RE = re.compile(r"rights?(?:\s+issue)?\s+(\d+)\s*:\s*(\d+)", re.IGNORECASE)
_SPLIT_RE = re.compile(
    r"from\s+(?:rs\.?|re\.?)\s*(\d+(?:\.\d+)?)\s*/?-?.*?to\s+(?:rs\.?|re\.?)\s*(\d+(?:\.\d+)?)",
    re.IGNORECASE,
)


class PriceRecord(BaseModel):
    """Raw unadjusted daily OHLCV + NSE series, turnover & delivery row for PostgreSQL `prices`."""

    company_id: str
    trade_date: date
    open: Decimal | None = None
    high: Decimal | None = None
    low: Decimal | None = None
    close: Decimal
    volume: int | None = None
    series: str = "EQ"
    turnover_inr_crore: Decimal | None = None
    delivery_qty: int | None = None
    delivery_pct: Decimal | None = None
    asm_gsm_stage: str | None = None


class CorporateActionRecord(BaseModel):
    """Auditable corporate-action row for PostgreSQL `corporate_actions`."""

    company_id: str
    ex_date: date
    action_type: Literal["split", "bonus", "dividend", "demerger", "buyback", "rights", "merger"]
    ratio_num: Decimal | None = None
    ratio_den: Decimal | None = None
    split_bonus_factor: Decimal = Field(default=Decimal("1.0"))
    price_adj_multiplier: Decimal = Field(default=Decimal("1.0"))
    shares_dilation_factor: Decimal = Field(default=Decimal("1.0"))
    cash_dividend_inr: Decimal | None = None
    source_doc_id: str | None = None
    is_curated: bool = False


def _parse_nse_date(raw: str) -> date:
    """
    Parse either ISO `YYYY-MM-DD` (UDiFF) or legacy `DD-MMM-YYYY` (e.g. `28-MAR-2025`).

    Example:
        >>> _parse_nse_date("28-MAR-2025")
        datetime.date(2025, 3, 28)
        >>> _parse_nse_date("2025-03-28")
        datetime.date(2025, 3, 28)
    """
    txt = raw.strip()
    for fmt in ("%Y-%m-%d", "%d-%b-%Y", "%d-%B-%Y", "%Y/%m/%d", "%d/%m/%Y"):
        try:
            return datetime.strptime(txt, fmt).date()
        except ValueError:
            continue
    raise ValueError(f"Unrecognized NSE Bhavcopy date format: {raw!r}")


def _opt_decimal(raw: str | None) -> Decimal | None:
    """
    Parse an optional comma-formatted numeric string into `Decimal`, returning `None`
    for empty/whitespace cells.

    Example:
        >>> _opt_decimal("1,234.50")
        Decimal('1234.50')
        >>> _opt_decimal("  ") is None
        True
    """
    if raw is None or not raw.strip():
        return None
    return Decimal(raw.strip().replace(",", ""))


def parse_nse_bhavcopy_csv(
    csv_text: str,
    *,
    allowed_symbols: set[str] | None = None,
    symbol_crosswalk: dict[str, str] | None = None,
) -> list[PriceRecord]:
    """
    Parse an NSE UDiFF or legacy CM Bhavcopy CSV string into raw `PriceRecord`s.

    Filters strictly to equity series (`EQ`, `BE`, `BZ`, `ST`), resolves historical
    rebranded tickers via `symbol_crosswalk` (e.g., `ZOMATO -> ETERNAL`, `TATAMOTORS -> TMPV`),
    and keeps only registered `allowed_symbols` when supplied.

    Example:
        >>> csv_data = "SYMBOL,SERIES,TIMESTAMP,OPEN,HIGH,LOW,CLOSE,TOTTRDQTY\\n"
        >>> csv_data += "TCS,EQ,28-MAR-2025,3500,3550,3480,3520,100000\\n"
        >>> recs = parse_nse_bhavcopy_csv(csv_data, allowed_symbols={"TCS"})
        >>> recs[0].close
        Decimal('3520')
    """
    # Strip UTF-8 BOM (`\ufeff`) emitted by NSE UDiFF exports so header keys match cleanly.
    reader = csv.DictReader(io.StringIO(csv_text.lstrip("\ufeff")))
    if not reader.fieldnames:
        return []

    reader.fieldnames = [f.strip() if f else "" for f in reader.fieldnames]
    fields = set(reader.fieldnames)
    # Auto-detect SEBI/NSE UDiFF vs `sec_bhavdata_full` (with delivery) vs legacy CM Bhavcopy.
    is_udiff = "TckrSymb" in fields and "ClsPric" in fields
    is_sec_full = (not is_udiff) and ("DATE1" in fields and "CLOSE_PRICE" in fields)
    xwalk = {k.upper(): v.upper() for k, v in (symbol_crosswalk or {}).items()}
    sym_col, ser_col = ("TckrSymb", "SctySrs") if is_udiff else ("SYMBOL", "SERIES")

    # Deduplicate `(company_id, trade_date)` strictly preferring `EQ` rolling settlement
    # over surveillance trade-for-trade series (`BE`, `BZ`, `ST`) when multiple rows appear.
    by_key: dict[tuple[str, date], PriceRecord] = {}
    for raw_row in reader:
        sym = (raw_row.get(sym_col) or "").strip().upper()
        series = (raw_row.get(ser_col) or "").strip().upper()
        if not sym or series not in EQUITY_SERIES:
            continue
        canonical_cid = xwalk.get(sym, sym)
        if allowed_symbols is not None and canonical_cid not in allowed_symbols and sym not in allowed_symbols:
            continue

        turnover_cr: Decimal | None = None
        if is_udiff:
            dt_str = (raw_row.get("TradDt") or "").strip()
            open_s = (raw_row.get("OpnPric") or "").strip()
            high_s = (raw_row.get("HghPric") or "").strip()
            low_s = (raw_row.get("LwPric") or "").strip()
            close_s = (raw_row.get("ClsPric") or "").strip()
            vol_s = (raw_row.get("TtlTradgVol") or "").strip()
            val_s = (raw_row.get("TtlTrfVal") or "").strip()
            raw_val_dec = _opt_decimal(val_s)
            if raw_val_dec is not None and raw_val_dec >= 0:
                turnover_cr = (raw_val_dec / CRORE).quantize(Decimal("0.0001"))
        elif is_sec_full:
            dt_str = (raw_row.get("DATE1") or "").strip()
            open_s = (raw_row.get("OPEN_PRICE") or "").strip()
            high_s = (raw_row.get("HIGH_PRICE") or "").strip()
            low_s = (raw_row.get("LOW_PRICE") or "").strip()
            close_s = (raw_row.get("CLOSE_PRICE") or "").strip()
            vol_s = (raw_row.get("TTL_TRD_QNTY") or "").strip()
            lacs_dec = _opt_decimal((raw_row.get("TURNOVER_LACS") or "").strip())
            if lacs_dec is not None and lacs_dec >= 0:
                turnover_cr = (lacs_dec / Decimal(100)).quantize(Decimal("0.0001"))
        else:
            dt_str = (raw_row.get("TIMESTAMP") or "").strip()
            open_s = (raw_row.get("OPEN") or "").strip()
            high_s = (raw_row.get("HIGH") or "").strip()
            low_s = (raw_row.get("LOW") or "").strip()
            close_s = (raw_row.get("CLOSE") or "").strip()
            vol_s = (raw_row.get("TOTTRDQTY") or "").strip()
            val_s = (raw_row.get("TOTTRDVAL") or "").strip()
            raw_val_dec = _opt_decimal(val_s)
            if raw_val_dec is not None and raw_val_dec >= 0:
                turnover_cr = (raw_val_dec / CRORE).quantize(Decimal("0.0001"))
        close_val = _opt_decimal(close_s)
        if close_val is None or close_val <= 0:
            continue

        vol_int: int | None = None
        if vol_s:
            try:
                vol_int = int(Decimal(vol_s.replace(",", "")))
            except (InvalidOperation, ValueError):
                vol_int = None

        raw_deliv_qty = (
            raw_row.get("DELIV_QTY") or raw_row.get("Deliv_Qty") or raw_row.get("DlvryQty") or ""
        ).strip()
        raw_deliv_pct = (
            raw_row.get("DELIV_PER") or raw_row.get("Deliv_Per") or raw_row.get("DlvryPct") or ""
        ).strip()
        deliv_qty_int: int | None = None
        if raw_deliv_qty and raw_deliv_qty not in ("-", "NA"):
            try:
                deliv_qty_int = int(Decimal(raw_deliv_qty.replace(",", "")))
            except (InvalidOperation, ValueError):
                deliv_qty_int = None
        deliv_pct_dec = _opt_decimal(raw_deliv_pct) if raw_deliv_pct not in ("-", "NA") else None
        if deliv_pct_dec is None and deliv_qty_int is not None and vol_int and vol_int > 0:
            deliv_pct_dec = ((Decimal(deliv_qty_int) / Decimal(vol_int)) * Decimal(100)).quantize(
                Decimal("0.01")
            )

        trade_dt = _parse_nse_date(dt_str)
        rec = PriceRecord(
            company_id=canonical_cid,
            trade_date=trade_dt,
            open=_opt_decimal(open_s),
            high=_opt_decimal(high_s),
            low=_opt_decimal(low_s),
            close=close_val,
            volume=vol_int,
            series=series,
            turnover_inr_crore=turnover_cr,
            delivery_qty=deliv_qty_int,
            delivery_pct=deliv_pct_dec,
        )
        key = (canonical_cid, trade_dt)
        existing = by_key.get(key)
        if existing is None or _SERIES_PRIORITY.get(series, 99) < _SERIES_PRIORITY.get(
            existing.series, 99
        ):
            by_key[key] = rec
    return list(by_key.values())


def merge_delivery_into_price_records(
    base_records: list[PriceRecord],
    delivery_records: list[PriceRecord],
) -> list[PriceRecord]:
    """Overlay `delivery_qty` & `delivery_pct` from `sec_bhavdata_full` onto UDiFF `PriceRecord`s."""
    deliv_map = {
        (r.company_id, r.trade_date): (r.delivery_qty, r.delivery_pct)
        for r in delivery_records
        if r.delivery_qty is not None or r.delivery_pct is not None
    }
    if not deliv_map:
        return base_records
    out: list[PriceRecord] = []
    for rec in base_records:
        pair = deliv_map.get((rec.company_id, rec.trade_date))
        if pair is not None:
            dq, dp = pair
            out.append(
                rec.model_copy(
                    update={
                        "delivery_qty": dq if dq is not None else rec.delivery_qty,
                        "delivery_pct": dp if dp is not None else rec.delivery_pct,
                    }
                )
            )
        else:
            out.append(rec)
    return out


def parse_nse_bhavcopy_file(
    csv_path: Path,
    *,
    allowed_symbols: set[str] | None = None,
    symbol_crosswalk: dict[str, str] | None = None,
) -> list[PriceRecord]:
    """Read an NSE Bhavcopy CSV file from disk and parse into `PriceRecord`s."""
    return parse_nse_bhavcopy_csv(
        csv_path.read_text(encoding="utf-8", errors="replace"),
        allowed_symbols=allowed_symbols,
        symbol_crosswalk=symbol_crosswalk,
    )


# =====================================================================
# CORPORATE ACTION CONSTRUCTORS (STRICT v2.6 MULTIPLIER SEPARATION)
# =====================================================================


def make_split_action(
    company_id: str,
    ex_date: date,
    *,
    new_shares: int | Decimal,
    old_shares: int | Decimal = 1,
    source_doc_id: str | None = None,
) -> CorporateActionRecord:
    """
    Build a stock split record (e.g., 10-for-1 split -> `split_bonus_factor = 0.1`,
    applied to pre-split prices & EPS/DPS/BVPS and inversely `10x` to `shares_outstanding`).

    Example:
        >>> act = make_split_action("TATASTEEL", date(2022, 7, 28), new_shares=10, old_shares=1)
        >>> act.split_bonus_factor
        Decimal('0.10000000')
    """
    num, den = Decimal(new_shares), Decimal(old_shares)
    if num <= 0 or den <= 0:
        raise ValueError("Split ratio values must be positive.")
    return CorporateActionRecord(
        company_id=company_id,
        ex_date=ex_date,
        action_type="split",
        ratio_num=num,
        ratio_den=den,
        split_bonus_factor=(den / num).quantize(Decimal("0.00000001")),
        price_adj_multiplier=Decimal("1.0"),
        shares_dilation_factor=(num / den).quantize(Decimal("0.00000001")),
        source_doc_id=source_doc_id,
    )


def make_bonus_action(
    company_id: str,
    ex_date: date,
    *,
    bonus_shares: int | Decimal,
    for_every_held: int | Decimal,
    source_doc_id: str | None = None,
) -> CorporateActionRecord:
    """
    Build a bonus issue record (e.g., 1:1 bonus -> `1` free share for every `1` held ->
    total shares double -> `split_bonus_factor = 1 / (1 + 1) = 0.5`).

    Example:
        >>> act = make_bonus_action("INFY", date(2018, 9, 4), bonus_shares=1, for_every_held=1)
        >>> act.split_bonus_factor
        Decimal('0.50000000')
    """
    b, h = Decimal(bonus_shares), Decimal(for_every_held)
    if b <= 0 or h <= 0:
        raise ValueError("Bonus ratio values must be positive.")
    return CorporateActionRecord(
        company_id=company_id,
        ex_date=ex_date,
        action_type="bonus",
        ratio_num=b,
        ratio_den=h,
        split_bonus_factor=(h / (h + b)).quantize(Decimal("0.00000001")),
        price_adj_multiplier=Decimal("1.0"),
        shares_dilation_factor=((h + b) / h).quantize(Decimal("0.00000001")),
        source_doc_id=source_doc_id,
    )


def make_demerger_action(
    company_id: str,
    ex_date: date,
    *,
    ex_demerger_spos_price: Decimal,
    cum_demerger_close_price: Decimal,
    source_doc_id: str | None = None,
) -> CorporateActionRecord:
    """
    Build an NSE SPOS demerger record (e.g., RIL / Jio Financial Services demerger).

    Sets ONLY `price_adj_multiplier = ex_spos_price / cum_close_price` and leaves
    `split_bonus_factor = 1.0` so historical EPS/DPS/BVPS and share counts are NEVER altered.

    Example:
        >>> act = make_demerger_action(
        ...     "RELIANCE",
        ...     date(2023, 7, 20),
        ...     ex_demerger_spos_price=Decimal("2580"),
        ...     cum_demerger_close_price=Decimal("2841.85"),
        ... )
        >>> act.split_bonus_factor
        Decimal('1.0')
    """
    if ex_demerger_spos_price <= 0 or cum_demerger_close_price <= 0:
        raise ValueError("Demerger prices must be positive.")
    mult = (ex_demerger_spos_price / cum_demerger_close_price).quantize(Decimal("0.00000001"))
    return CorporateActionRecord(
        company_id=company_id,
        ex_date=ex_date,
        action_type="demerger",
        split_bonus_factor=Decimal("1.0"),
        price_adj_multiplier=mult,
        shares_dilation_factor=Decimal("1.0"),
        source_doc_id=source_doc_id,
        is_curated=True,
    )


def make_rights_action(
    company_id: str,
    ex_date: date,
    *,
    rights_shares: Decimal,
    for_every_held: Decimal,
    subscription_price: Decimal,
    cum_rights_close_price: Decimal,
    source_doc_id: str | None = None,
) -> CorporateActionRecord:
    """
    Build a Rights Issue record using the standard Theoretical Ex-Rights Price (TERP)
    dilution factor: `split_bonus_factor = TERP / cum_rights_close_price`.

    Example:
        >>> act = make_rights_action(
        ...     "BHARTIARTL",
        ...     date(2021, 9, 27),
        ...     rights_shares=Decimal("1"),
        ...     for_every_held=Decimal("14"),
        ...     subscription_price=Decimal("535"),
        ...     cum_rights_close_price=Decimal("715"),
        ... )
        >>> act.action_type
        'rights'
    """
    if cum_rights_close_price <= 0 or for_every_held <= 0 or rights_shares <= 0:
        raise ValueError("Rights parameters must be positive.")
    terp = (for_every_held * cum_rights_close_price + rights_shares * subscription_price) / (
        for_every_held + rights_shares
    )
    factor = (terp / cum_rights_close_price).quantize(Decimal("0.00000001"))
    return CorporateActionRecord(
        company_id=company_id,
        ex_date=ex_date,
        action_type="rights",
        ratio_num=rights_shares,
        ratio_den=for_every_held,
        split_bonus_factor=factor,
        price_adj_multiplier=Decimal("1.0"),
        shares_dilation_factor=((for_every_held + rights_shares) / for_every_held).quantize(
            Decimal("0.00000001")
        ),
        source_doc_id=source_doc_id,
        is_curated=True,
    )


def make_dividend_action(
    company_id: str,
    ex_date: date,
    *,
    cash_dividend_inr: Decimal,
    source_doc_id: str | None = None,
) -> CorporateActionRecord:
    """
    Build a cash dividend record. Strictly keeps `split_bonus_factor = 1.0` and
    `price_adj_multiplier = 1.0` so cash dividends never distort historical P/E prices.

    Example:
        >>> act = make_dividend_action("ITC", date(2025, 5, 28), cash_dividend_inr=Decimal("7.50"))
        >>> (act.split_bonus_factor, act.price_adj_multiplier, act.cash_dividend_inr)
        (Decimal('1.0'), Decimal('1.0'), Decimal('7.50'))
    """
    return CorporateActionRecord(
        company_id=company_id,
        ex_date=ex_date,
        action_type="dividend",
        split_bonus_factor=Decimal("1.0"),
        price_adj_multiplier=Decimal("1.0"),
        cash_dividend_inr=cash_dividend_inr,
        source_doc_id=source_doc_id,
    )


# =====================================================================
# AUTOMATED NSE UDiFF BHAVCOPY & CORPORATE ACTIONS FETCHERS
# =====================================================================


async def fetch_nse_bhavcopy_days(
    *,
    num_trading_days: int = 1,
    end_date: date | None = None,
    output_dir: Path = Path("data/prices"),
    allowed_symbols: set[str] | None = None,
    symbol_crosswalk: dict[str, str] | None = None,
    delay_seconds: float = 0.5,
    skip_existing: bool = True,
) -> tuple[list[date], list[PriceRecord]]:
    """
    Download up to `num_trading_days` recent NSE UDiFF CM Bhavcopy CSV ZIPs ending at
    `end_date` (default: today), automatically skipping weekends and NSE market holidays.

    Caches extracted CSVs under `data/prices/BhavCopy_NSE_CM_YYYYMMDD.csv` and returns
    `(fetched_trade_dates, parsed_price_records)`.

    Example:
        >>> # dates, recs = await fetch_nse_bhavcopy_days(num_trading_days=5)
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    cursor_date = end_date or date.today()
    max_calendar_lookback = max(14, num_trading_days * 3)

    fetched_dates: list[date] = []
    all_records: list[PriceRecord] = []

    async with httpx.AsyncClient(
        headers=NSE_MARKET_HEADERS, follow_redirects=True, timeout=30.0
    ) as client:
        checked = 0
        while len(fetched_dates) < num_trading_days and checked < max_calendar_lookback:
            d = cursor_date - timedelta(days=checked)
            checked += 1
            if d.weekday() >= 5:  # Skip Saturday/Sunday
                continue

            ymd = d.strftime("%Y%m%d")
            dmy = d.strftime("%d%m%Y")
            csv_path = output_dir / f"BhavCopy_NSE_CM_{ymd}.csv"
            deliv_path = output_dir / f"sec_bhavdata_full_{dmy}.csv"

            async def _enrich_with_delivery(
                day_recs: list[PriceRecord],
                _dmy: str = dmy,
                _deliv_path: Path = deliv_path,
            ) -> list[PriceRecord]:
                deliv_csv: str | None = None
                if _deliv_path.exists():
                    deliv_csv = _deliv_path.read_text(encoding="utf-8", errors="replace")
                else:
                    try:
                        d_resp = await client.get(NSE_ARCHIVE_SEC_BHAVDATA_URL.format(dmy=_dmy))
                        if d_resp.status_code == 200 and "DELIV_QTY" in d_resp.text[:300]:
                            deliv_csv = d_resp.text
                            _deliv_path.write_text(deliv_csv, encoding="utf-8")
                    except httpx.HTTPError:
                        deliv_csv = None
                if not deliv_csv:
                    return day_recs
                deliv_recs = parse_nse_bhavcopy_csv(
                    deliv_csv,
                    allowed_symbols=allowed_symbols,
                    symbol_crosswalk=symbol_crosswalk,
                )
                return merge_delivery_into_price_records(day_recs, deliv_recs)

            if skip_existing and csv_path.exists():
                csv_text = csv_path.read_text(encoding="utf-8", errors="replace")
                fetched_dates.append(d)
                day_recs = parse_nse_bhavcopy_csv(
                    csv_text,
                    allowed_symbols=allowed_symbols,
                    symbol_crosswalk=symbol_crosswalk,
                )
                all_records.extend(await _enrich_with_delivery(day_recs))
                continue

            url = NSE_ARCHIVE_BHAVCOPY_URL.format(ymd=ymd)
            try:
                resp = await client.get(url)
            except httpx.HTTPError:
                continue

            # Check ZIP magic bytes (`PK`) because NSE may return an HTML page on holidays.
            if resp.status_code == 200 and resp.content[:2] == b"PK":
                with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
                    csv_name = next((n for n in zf.namelist() if n.lower().endswith(".csv")), None)
                    if csv_name is None:
                        continue
                    csv_text = zf.read(csv_name).decode("utf-8", errors="replace")
                csv_path.write_text(csv_text, encoding="utf-8")
                fetched_dates.append(d)
                day_recs = parse_nse_bhavcopy_csv(
                    csv_text,
                    allowed_symbols=allowed_symbols,
                    symbol_crosswalk=symbol_crosswalk,
                )
                all_records.extend(await _enrich_with_delivery(day_recs))

            if delay_seconds > 0 and len(fetched_dates) < num_trading_days:
                await asyncio.sleep(delay_seconds)

    return fetched_dates, all_records


def parse_nse_corporate_action_rows(
    row: dict,
    *,
    symbol_crosswalk: dict[str, str] | None = None,
) -> list[CorporateActionRecord]:
    """
    Convert one JSON item from NSE's `/api/corporates-corporateActions` into one or more
    auditable `CorporateActionRecord`s following v2.6 multiplier-separation rules.

    Handles combined NSE subjects (e.g., `"Bonus 1:1 And Dividend Rs 5"`, or
    `"Interim Dividend - Rs 10 Per Share Special Dividend - Rs 66 Per Share"`) without
    dropping co-announced dividends or singular-rupee (`Re 1`) payouts.
    """
    raw_sym = str(row.get("symbol", "")).strip().upper()
    ex_raw = str(row.get("exDate", "")).strip()
    subject = str(row.get("subject", "")).strip()
    if not raw_sym or not ex_raw or ex_raw == "-" or not subject:
        return []
    try:
        ex_dt = _parse_nse_date(ex_raw)
    except ValueError:
        return []

    if symbol_crosswalk:
        mapped = symbol_crosswalk.get(raw_sym)
        if mapped is None:
            mapped = next(
                (v for k, v in symbol_crosswalk.items() if k.upper() == raw_sym),
                None,
            )
        sym = mapped.upper() if mapped else raw_sym
    else:
        sym = raw_sym
    low = subject.lower()
    out: list[CorporateActionRecord] = []

    # 1. Bonus issue (e.g., "Bonus 1:1")
    m_bonus = _BONUS_RE.search(subject)
    if m_bonus:
        out.append(
            make_bonus_action(
                sym,
                ex_dt,
                bonus_shares=Decimal(m_bonus.group(1)),
                for_every_held=Decimal(m_bonus.group(2)),
            )
        )

    # 2. Face value split / sub-division (e.g., "From Rs 10/- Per Share To Rs 2/- Per Share")
    if "split" in low or "sub-division" in low or "sub division" in low:
        m_split = _SPLIT_RE.search(subject)
        if m_split:
            old_fv, new_fv = Decimal(m_split.group(1)), Decimal(m_split.group(2))
            if old_fv > 0 and new_fv > 0 and old_fv != new_fv:
                out.append(make_split_action(sym, ex_dt, new_shares=old_fv, old_shares=new_fv))

    # 3. Rights Issue: leave uncurated rights neutral (`1.0`) until audited TERP & paid-up
    # schedule are supplied via `corporate_actions_overrides.yaml`, preventing asymmetric
    # share-count inflation without matching TERP price adjustment ([HIGH-06]).
    if "rights" in low:
        m_rights = _RIGHTS_RE.search(subject)
        if m_rights:
            r_num, r_den = Decimal(m_rights.group(1)), Decimal(m_rights.group(2))
            if r_num > 0 and r_den > 0:
                out.append(
                    CorporateActionRecord(
                        company_id=sym,
                        ex_date=ex_dt,
                        action_type="rights",
                        ratio_num=r_num,
                        ratio_den=r_den,
                        split_bonus_factor=Decimal("1.0"),
                        price_adj_multiplier=Decimal("1.0"),
                        shares_dilation_factor=Decimal("1.0"),
                    )
                )

    # 4. Demerger (never alters split_bonus_factor; price_adj_multiplier overlaid by SPOS overrides)
    if "demerger" in low:
        out.append(
            CorporateActionRecord(
                company_id=sym,
                ex_date=ex_dt,
                action_type="demerger",
                split_bonus_factor=Decimal("1.0"),
                price_adj_multiplier=Decimal("1.0"),
                shares_dilation_factor=Decimal("1.0"),
            )
        )

    # 5. Buyback
    if "buyback" in low or "buy back" in low:
        out.append(
            CorporateActionRecord(
                company_id=sym,
                ex_date=ex_dt,
                action_type="buyback",
                split_bonus_factor=Decimal("1.0"),
                price_adj_multiplier=Decimal("1.0"),
                shares_dilation_factor=Decimal("1.0"),
            )
        )

    # 6. Cash dividend — strip face-value split clauses first so split Rs values are never
    #    counted as dividend, then sum ALL dividend components (e.g. Interim + Special) ([HIGH-6]).
    if "dividend" in low:
        div_text = _SPLIT_RE.sub(" ", subject)
        div_matches = _DIVIDEND_RE.findall(div_text)
        if div_matches:
            total_div = sum((Decimal(m) for m in div_matches), Decimal(0))
            if total_div > 0:
                out.append(make_dividend_action(sym, ex_dt, cash_dividend_inr=total_div))

    return out


def parse_nse_corporate_action_row(
    row: dict,
    *,
    symbol_crosswalk: dict[str, str] | None = None,
) -> CorporateActionRecord | None:
    """
    Convert one JSON item from NSE's `/api/corporates-corporateActions` into an
    auditable `CorporateActionRecord` following v2.6 multiplier-separation rules.

    Example:
        >>> row = {"symbol": "INFY", "exDate": "04-Sep-2018", "subject": "Bonus 1:1"}
        >>> act = parse_nse_corporate_action_row(row)
        >>> (act.action_type, act.split_bonus_factor)
        ('bonus', Decimal('0.50000000'))
    """
    parsed = parse_nse_corporate_action_rows(row, symbol_crosswalk=symbol_crosswalk)
    return parsed[0] if parsed else None


def load_corporate_action_overrides(
    overrides_path: Path | None = None,
) -> list[CorporateActionRecord]:
    """Load audited SPOS demerger & TERP rights overrides from `config/corporate_actions_overrides.yaml`."""
    path = overrides_path or DEFAULT_CORP_ACTION_OVERRIDES_PATH
    if not path.exists():
        repo_fallback = Path(__file__).resolve().parents[3] / "config" / "corporate_actions_overrides.yaml"
        if repo_fallback.exists():
            path = repo_fallback
        else:
            return []
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    out: list[CorporateActionRecord] = []
    for item in raw.get("overrides", []):
        out.append(
            CorporateActionRecord(
                company_id=str(item["company_id"]).upper(),
                ex_date=date.fromisoformat(str(item["ex_date"])),
                action_type=item["action_type"],
                ratio_num=Decimal(str(item["ratio_num"])) if item.get("ratio_num") is not None else None,
                ratio_den=Decimal(str(item["ratio_den"])) if item.get("ratio_den") is not None else None,
                split_bonus_factor=Decimal(str(item.get("split_bonus_factor", "1.0"))),
                price_adj_multiplier=Decimal(str(item.get("price_adj_multiplier", "1.0"))),
                shares_dilation_factor=Decimal(str(item.get("shares_dilation_factor", "1.0"))),
                is_curated=True,
            )
        )
    return out


def apply_corporate_action_overrides(
    actions: list[CorporateActionRecord],
    *,
    allowed_symbols: set[str] | None = None,
    overrides_path: Path | None = None,
) -> list[CorporateActionRecord]:
    """
    Overlay curated SPOS demerger multipliers and TERP rights adjustments onto parsed
    NSE corporate actions so demergers never remain stuck at `price_adj_multiplier = 1.0`.
    Also aggregates separate same-day cash dividends (e.g., Interim + Special sharing an ex-date).
    """
    by_key: dict[tuple[str, date, str], CorporateActionRecord] = {}
    for a in actions:
        key = (a.company_id, a.ex_date, a.action_type)
        existing = by_key.get(key)
        if (
            existing is not None
            and a.action_type == "dividend"
            and existing.cash_dividend_inr is not None
            and a.cash_dividend_inr is not None
        ):
            by_key[key] = make_dividend_action(
                a.company_id,
                a.ex_date,
                cash_dividend_inr=existing.cash_dividend_inr + a.cash_dividend_inr,
                source_doc_id=a.source_doc_id or existing.source_doc_id,
            )
        else:
            by_key[key] = a
    for ov in load_corporate_action_overrides(overrides_path):
        if allowed_symbols is not None and ov.company_id not in allowed_symbols:
            continue
        by_key[(ov.company_id, ov.ex_date, ov.action_type)] = ov
    return sorted(by_key.values(), key=lambda r: (r.company_id, r.ex_date, r.action_type))


async def fetch_nse_corporate_actions(
    symbols: list[str],
    *,
    symbol_crosswalk: dict[str, str] | None = None,
    delay_seconds: float = 0.5,
) -> list[CorporateActionRecord]:
    """
    Fetch & parse historical NSE corporate actions for a list of Nifty symbols,
    automatically overlaying curated SPOS demerger and TERP rights multipliers.
    """
    actions: list[CorporateActionRecord] = []
    xwalk = {k.upper(): v.upper() for k, v in (symbol_crosswalk or {}).items()}
    sym_set = {xwalk.get(s.upper(), s.upper()) for s in symbols}
    async with httpx.AsyncClient(
        headers={**NSE_MARKET_HEADERS, "Accept": "application/json, text/plain, */*"},
        follow_redirects=True,
        timeout=30.0,
    ) as client:
        for idx, sym in enumerate(symbols):
            if idx > 0 and delay_seconds > 0:
                await asyncio.sleep(delay_seconds)
            try:
                resp = await client.get(
                    NSE_CORP_ACTIONS_URL,
                    params={"index": "equities", "symbol": sym.upper()},
                )
                if resp.status_code != 200:
                    continue
                rows = resp.json()
                if not isinstance(rows, list):
                    continue
                for r in rows:
                    actions.extend(parse_nse_corporate_action_rows(r, symbol_crosswalk=xwalk))
            except (httpx.HTTPError, ValueError):
                continue
    return apply_corporate_action_overrides(actions, allowed_symbols=sym_set)
