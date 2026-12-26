"""
Tier-1 NSE/BSE Flat XBRL 4-Taxonomy Parser & Tolerance-Banded Reconciler.

Supports all three Tier-1 SEBI LODR XBRL filing types across all 4 Indian accounting regimes:
  1. **Reg-33 Financial Results (`parse_reg33_xbrl`)** — Consolidated & Standalone:
     - `c_and_i_indas`: Commercial & Industrial Ind-AS (IT, FMCG, Pharma, Auto, Retail, Telecom, Metals, Holdcos)
     - `nbfc_indas`: NBFC Ind-AS (Bajaj Finance, Shriram Finance, Bajaj Finserv, Jio Financial)
     - `bank_igaap`: Banking Regulation Act Form A/B I-GAAP (HDFC Bank, ICICI Bank, SBI, Kotak, Axis, IndusInd)
     - `insurer_irdai_indas117`: IRDAI / Ind-AS 117 Policyholders' + Shareholders' P&L (HDFC Life, SBI Life)
  2. **Reg-23(9) Half-Yearly Related Party Transactions (`parse_reg23_9_rpt_xbrl`)**:
     - Flat `in-capmkt` RPT disclosures -> `rpt_transactions` (promoter loans, guarantees, MNC royalties, sales).
  3. **Reg-31 Quarterly Shareholding Pattern (`parse_reg31_shp_xbrl`)**:
     - `in-bse-shp` / `in-capmkt` SHP -> `shareholding` (promoter %, **pledged % of promoter holding**,
       FII %, DII %, public %) AND `shares_outstanding` (`issued_shares_crore`).

Key v2.6 Design Invariants:
- **Raw lineage first:** Every parsed fact is staged in `RawXbrlFact` (`raw_xbrl_facts`) before mapping.
- **Canonical ₹ Crores:** Every monetary line item is normalized to `value_inr_crore` (`unit='inr_crore'`),
  while per-share items stay in `inr_per_share` with `share_basis_date = period_end` (preventing
  Ind-AS 33 double split/bonus adjustment) and share counts normalize to `shares_crore`.
- **Reported 3M Q4 Priority:** Explicitly classifies 85–95 day Q4 contexts as `period_type='quarterly'`,
  `derived_source='reported'` rather than blindly computing `FY - 9M`. Preserves exact `period_months`
  for transitional FYs (e.g., 15M Nestle India FY24).
- **Taxonomy-Specific Reconciliation (`FinMR`-style checks):** Never runs industrial
  `Revenue - Expenses = PBT` on Banks/Insurers, and never quarantines Q1/Q3 P&L-only filings for
  missing Balance Sheet / Cash Flow statements (which SEBI Reg-33 mandates half-yearly/annually).
"""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Literal

from lxml import etree
from pydantic import BaseModel, Field

from fa_rag.ingestion.chunking import DocumentRecord

TaxonomyType = Literal["c_and_i_indas", "nbfc_indas", "bank_igaap", "insurer_irdai_indas117"]
AccountingStandardType = Literal["ind_as", "bank_igaap", "irdai_schedule_ii", "irdai_ind_as_117"]
BasisType = Literal["consolidated", "standalone"]
StatementType = Literal["pl", "bs", "cf", "kpi", "policyholder_pl", "shareholder_pl"]
UnitType = Literal["inr_crore", "inr_per_share", "shares_crore", "pct", "ratio", "days"]

CRORE = Decimal(10000000)  # 1 Crore = 10^7 INR
LAKH = Decimal(100000)  # 1 Lakh = 10^5 INR

# Hardened XML parser blocking XXE, external network DTDs, and Billion-Laughs expansion
_SAFE_XML_PARSER = etree.XMLParser(
    resolve_entities=False,
    no_network=True,
    load_dtd=False,
    huge_tree=False,
)


def _parse_xml_bytes(xml_bytes: bytes) -> etree._Element:
    """Parse XBRL XML bytes safely with entity resolution and external DTDs disabled."""
    return etree.fromstring(xml_bytes, parser=_SAFE_XML_PARSER)


# =====================================================================
# 1. TYPED RECORD MODELS (MATCHING 001_initial_schema.sql 1:1)
# =====================================================================


class XbrlContext(BaseModel):
    """Parsed `<xbrli:context>` window + optional dimensional members (segments / RPT rows)."""

    context_id: str
    period_start: date | None = None
    period_end: date
    is_instant: bool = False
    dimensions: dict[str, str] = Field(default_factory=dict)


class RawXbrlFact(BaseModel):
    """Staged raw XML fact for `raw_xbrl_facts` lineage table."""

    doc_id: str
    taxonomy_type: str
    tag_name: str
    context_ref: str
    period_start: date | None = None
    period_end: date
    value_raw: str
    unit_ref: str | None = None
    raw_scale: str | None = None
    decimals: str | None = None


class FinancialRecord(BaseModel):
    """Normalized row for `financials` table."""

    company_id: str
    period: str
    period_type: Literal["annual", "quarterly", "half_yearly"]
    period_end: date
    period_months: int = 12
    basis: BasisType
    statement: StatementType
    line_item: str
    value_inr_crore: Decimal
    unit: UnitType
    is_discontinued_ops: bool = False
    derived_source: Literal["reported", "derived_fy_minus_9m", "extracted"] = "reported"
    accounting_standard: AccountingStandardType = "ind_as"
    share_basis_date: date | None = None
    source_doc_id: str
    available_from: date
    version: int = 1


class SegmentRecord(BaseModel):
    """Normalized row for `segments` table."""

    company_id: str
    period: str
    period_type: Literal["annual", "quarterly"]
    basis: BasisType
    segment_name: str
    revenue_inr_crore: Decimal | None = None
    ebit_inr_crore: Decimal | None = None
    assets_inr_crore: Decimal | None = None
    liabilities_inr_crore: Decimal | None = None
    source_doc_id: str
    available_from: date
    version: int = 1


class RptRecord(BaseModel):
    """Normalized row for `rpt_transactions` (SEBI Reg 23(9) Half-Yearly RPT)."""

    company_id: str
    half_year_period: str
    counterparty_name: str
    relationship_type: Literal["promoter", "subsidiary", "associate_jv", "kmp", "other_group"]
    tx_category: Literal[
        "loan_given", "guarantee_given", "royalty", "sale_purchase", "investment", "other"
    ]
    value_inr_crore: Decimal
    closing_balance_crore: Decimal | None = None
    source_doc_id: str
    available_from: date


class ShareholdingRecord(BaseModel):
    """Normalized row for `shareholding` (SEBI LODR Reg 31 SHP)."""

    company_id: str
    quarter: str
    promoter_pct: Decimal | None = None
    pledged_pct: Decimal | None = None  # Strictly % of promoter holding encumbered
    fii_pct: Decimal | None = None
    dii_pct: Decimal | None = None
    public_pct: Decimal | None = None
    source_doc_id: str
    available_from: date
    version: int = 1


class SharesOutstandingRecord(BaseModel):
    """Normalized row for `shares_outstanding` (point-in-time issued shares in Crores)."""

    company_id: str
    as_of_date: date
    issued_shares_crore: Decimal
    source_doc_id: str
    available_from: date
    version: int = 1


class ReconciliationCheck(BaseModel):
    """Outcome of one taxonomy-specific accounting identity check."""

    check_name: str
    period: str
    expected: Decimal
    actual: Decimal
    diff: Decimal
    tolerance: Decimal
    passed: bool


class ReconciliationReport(BaseModel):
    """Full audit report deciding whether a parsed Reg-33 bundle loads or quarantines."""

    taxonomy_type: TaxonomyType
    passed: bool
    checks: list[ReconciliationCheck] = Field(default_factory=list)
    quarantined_reasons: list[str] = Field(default_factory=list)


class AuditEventRecord(BaseModel):
    """Statutory audit / governance event auto-extracted from XBRL filings (`events`)."""

    company_id: str
    event_date: date
    category: Literal["forensic_audit", "announcement", "accounting_regime_break"]
    title: str
    url: str | None = None
    summary: str | None = None


class Reg33Bundle(BaseModel):
    """Complete parsed & reconciled output of a single Reg-33 XBRL XML filing."""

    document: DocumentRecord
    raw_facts: list[RawXbrlFact] = Field(default_factory=list)
    financials: list[FinancialRecord] = Field(default_factory=list)
    segments: list[SegmentRecord] = Field(default_factory=list)
    rpts: list[RptRecord] = Field(default_factory=list)
    audit_events: list[AuditEventRecord] = Field(default_factory=list)
    reconciliation: ReconciliationReport


class Reg239Bundle(BaseModel):
    """Complete parsed output of a SEBI Reg-23(9) Half-Yearly RPT XBRL filing."""

    document: DocumentRecord
    raw_facts: list[RawXbrlFact] = Field(default_factory=list)
    transactions: list[RptRecord] = Field(default_factory=list)


class Reg31Bundle(BaseModel):
    """Complete parsed output of a SEBI Reg-31 Shareholding Pattern XBRL filing."""

    document: DocumentRecord
    raw_facts: list[RawXbrlFact] = Field(default_factory=list)
    shareholding: ShareholdingRecord | None = None
    shares_outstanding: SharesOutstandingRecord | None = None


# =====================================================================
# 2. XML HELPERS, SCALE NORMALIZATION & INDIAN FISCAL PERIOD LABELING
# =====================================================================


def _local_name(tag: object) -> str:
    """
    Strip XML `{namespace}` prefix to get the canonical XBRL element local name.

    Returns `""` for non-element nodes yielded by `lxml.etree` (such as XML comments
    or processing instructions whose `.tag` is a callable rather than a `str`).

    Example:
        >>> _local_name("{http://www.xbrl.org/2003/instance}context")
        'context'
    """
    if not isinstance(tag, str):
        return ""
    if "}" in tag:
        return tag.rsplit("}", 1)[1]
    return tag


def _parse_iso_date(raw: str | None) -> date | None:
    """Parse ISO `YYYY-MM-DD` dates from XBRL `<startDate>`, `<endDate>`, `<instant>`.

    Example:
        >>> _parse_iso_date("2025-12-31T00:00:00")
        datetime.date(2025, 12, 31)
    """
    if not raw:
        return None
    m = re.search(r"(\d{4}-\d{2}-\d{2})", raw.strip())
    if not m:
        return None
    return date.fromisoformat(m.group(1))


def _parse_decimal(raw: str | None) -> Decimal | None:
    """Parse numeric XBRL fact strings (stripping commas/whitespace); return None if non-numeric.

    Example:
        >>> _parse_decimal("1,234.50")
        Decimal('1234.50')
        >>> _parse_decimal("nil") is None
        True
    """
    if raw is None:
        return None
    cleaned = raw.strip().replace(",", "")
    if not cleaned or cleaned.lower() in {"na", "n/a", "nil", "none", "-"}:
        return None
    try:
        return Decimal(cleaned)
    except InvalidOperation:
        return None


def normalize_monetary_to_crore(
    value: Decimal,
    *,
    unit_ref: str | None = None,
    scale_attr: str | None = None,
) -> Decimal:
    """
    Canonicalize a monetary XBRL fact value into **₹ Crores (`inr_crore`)**.

    Handles both:
    - Standard NSE/BSE XBRL (`unitRef="INR"`, raw value in exact Rupees -> divide by `10^7`),
    - Inline XBRL (`scale="7"` -> multiply by `10^scale` then divide by `10^7`), and
    - Explicitly unit-scaled custom XMLs (`INR_Crores`, `INR_Lakhs`, `INR_Millions`, `INR_Thousands`).

    Example:
        >>> normalize_monetary_to_crore(Decimal("250000000"), unit_ref="INR")
        Decimal('25.0000')
        >>> normalize_monetary_to_crore(Decimal("150"), unit_ref="INR_Lakhs")
        Decimal('1.5000')
    """
    if scale_attr is not None and scale_attr.strip():
        try:
            scale_pow = int(scale_attr.strip())
            value = value * (Decimal(10) ** scale_pow)
            return (value / CRORE).quantize(Decimal("0.0001"))
        except ValueError:
            pass

    u = (unit_ref or "inr").lower()
    if "crore" in u or u.endswith("_cr") or u == "cr":
        return value.quantize(Decimal("0.0001"))
    if "lakh" in u or "lac" in u:
        return (value / Decimal(100)).quantize(Decimal("0.0001"))
    if "million" in u or u.endswith("_mn"):
        return (value / Decimal(10)).quantize(Decimal("0.0001"))
    if "thousand" in u or u.endswith("_k"):
        return (value / Decimal(10000)).quantize(Decimal("0.0001"))
    # Default standard XBRL ISO-4217 `INR`: raw value is in Rupees -> divide by 10^7
    return (value / CRORE).quantize(Decimal("0.0001"))


def normalize_shares_to_crore(value: Decimal, *, unit_ref: str | None = None) -> Decimal:
    """Convert raw share counts (`unitRef='shares'`) into `shares_crore` (10^7 shares).

    Example:
        >>> normalize_shares_to_crore(Decimal("4150000000"), unit_ref="shares")
        Decimal('415.000000')
    """
    u = (unit_ref or "shares").lower()
    if "crore" in u:
        return value.quantize(Decimal("0.000001"))
    if "lakh" in u or "lac" in u:
        return (value / Decimal(100)).quantize(Decimal("0.000001"))
    return (value / CRORE).quantize(Decimal("0.000001"))


def normalize_percentage(
    value: Decimal,
    *,
    unit_ref: str | None = None,
    scale_mode: Literal["auto", "fraction_0_1", "percent_0_100"] = "auto",
) -> Decimal:
    """
    Normalize XBRL percentage facts into 0–100 scale (e.g., `1.11` for 1.11% GNPA,
    `0.41` for 0.41% NNPA, `50.44` for 50.44% promoter holding).

    Filing-level scale detection (`scale_mode="percent_0_100"` vs `"fraction_0_1"`)
    prevents sub-1% metrics such as 0.41% NNPA or 0.85% promoter pledge from being
    erroneously multiplied by 100 into 41% / 85% when the filing already reports
    percentages on a 0..100 scale under `unitRef="pure"`.

    Example:
        >>> normalize_percentage(Decimal("0.41"), unit_ref="pure", scale_mode="percent_0_100")
        Decimal('0.4100')
        >>> normalize_percentage(Decimal("0.198"), unit_ref="pure", scale_mode="fraction_0_1")
        Decimal('19.8000')
    """
    u = (unit_ref or "").lower()
    if "fraction" in u or "ratio_0_1" in u:
        return (value * Decimal(100)).quantize(Decimal("0.0001"))
    if scale_mode == "fraction_0_1":
        return (value * Decimal(100)).quantize(Decimal("0.0001"))
    if scale_mode == "percent_0_100":
        return value.quantize(Decimal("0.0001"))
    if ("pure" in u or u == "") and Decimal(0) < abs(value) <= Decimal(1):
        return (value * Decimal(100)).quantize(Decimal("0.0001"))
    return value.quantize(Decimal("0.0001"))


def _infer_pct_scale_mode(pct_values: list[Decimal]) -> Literal["auto", "fraction_0_1", "percent_0_100"]:
    """
    Infer whether percentage tags in a single XBRL filing use 0..1 fractions or 0..100
    percentages by inspecting all percentage values present in the filing together.

    Example:
        >>> _infer_pct_scale_mode([Decimal("0.41"), Decimal("1.11"), Decimal("19.80")])
        'percent_0_100'
        >>> _infer_pct_scale_mode([Decimal("0.0041"), Decimal("0.198")])
        'fraction_0_1'
    """
    non_zero = [abs(v) for v in pct_values if v != 0]
    if not non_zero:
        return "auto"
    # Any value > 1.0 proves the filing uses 0..100 percentages (not 0..1 fractions).
    if any(v > Decimal("1.0") for v in non_zero):
        return "percent_0_100"
    # All non-zero percentages are <= 1.0 (e.g. CRAR=0.198, Promoter=0.5044, GNPA=0.0136)
    return "fraction_0_1"


def label_indian_fiscal_period(
    period_start: date | None,
    period_end: date,
    *,
    fy_end_month: int = 3,
) -> tuple[str, Literal["annual", "quarterly", "half_yearly"], int] | None:
    """
    Map an XBRL `(period_start, period_end)` duration to an Indian fiscal period label,
    `period_type`, and exact `period_months`.

    Returns `None` for 9-month YTD contexts (`~270 days`), which are intentionally skipped
    so 3M Q3/Q4 and 12M FY series remain unambiguous.

    Example:
        >>> label_indian_fiscal_period(date(2026, 1, 1), date(2026, 3, 31))
        ('Q4FY26', 'quarterly', 3)
        >>> label_indian_fiscal_period(date(2025, 4, 1), date(2025, 12, 31)) is None
        True
        >>> label_indian_fiscal_period(date(2025, 4, 1), date(2026, 3, 31))
        ('FY26', 'annual', 12)
    """
    if period_start is None:
        return None
    days = (period_end - period_start).days + 1
    if days <= 0:
        return None

    # Compute FY year label (for Apr-Mar fy_end_month=3, Apr 2025..Mar 2026 -> FY26)
    if fy_end_month == 3:
        fy_year = period_end.year + 1 if period_end.month >= 4 else period_end.year
        quarter_map = {6: 1, 9: 2, 12: 3, 3: 4}
    else:
        fy_year = period_end.year
        quarter_map = {3: 1, 6: 2, 9: 3, 12: 4}
    fy_short = f"FY{fy_year % 100:02d}"

    # 1. Explicit 3-month quarter (includes SEBI Reg-33(3)(e) reported 3M Q4!)
    if 80 <= days <= 98:
        q_num = quarter_map.get(period_end.month)
        if q_num is None:
            # Map non-standard month ends to nearest quarter
            offset = (period_end.month - fy_end_month - 1) % 12
            q_num = (offset // 3) + 1
        return f"Q{q_num}{fy_short}", "quarterly", 3

    # 2. Half-year (6M H1 or H2)
    if 170 <= days <= 195:
        if fy_end_month == 3:
            h_num = 1 if period_end.month in (9, 10) else 2
        else:
            h_num = 1 if period_end.month in (6, 7) else 2
        return f"H{h_num}{fy_short}", "half_yearly", 6

    # 3. 9-month YTD context (~265-280 days) -> skip (only used if explicitly deriving Q4)
    if 255 <= days <= 290:
        return None

    # 4. Annual or transitional extended FY (e.g., 12M standard or 15M Nestle FY24)
    if 345 <= days <= 475:
        months = max(12, round(days / 30.4375))
        return fy_short, "annual", months

    return None


def _parse_contexts(root: etree._Element) -> dict[str, XbrlContext]:
    """Extract all `<xbrli:context>` definitions including period dates and explicit/typed dimensions."""
    contexts: dict[str, XbrlContext] = {}
    for ctx_el in root.iter():
        if _local_name(ctx_el.tag) != "context":
            continue
        ctx_id = ctx_el.get("id")
        if not ctx_id:
            continue

        start_dt: date | None = None
        end_dt: date | None = None
        is_instant = False
        dims: dict[str, str] = {}

        for child in ctx_el.iter():
            lname = _local_name(child.tag)
            if lname == "startDate":
                start_dt = _parse_iso_date(child.text)
            elif lname == "endDate":
                end_dt = _parse_iso_date(child.text)
            elif lname == "instant":
                end_dt = _parse_iso_date(child.text)
                is_instant = True
            elif lname == "explicitMember":
                dim_name = child.get("dimension", "")
                dim_key = dim_name.split(":")[-1] if dim_name else "dimension"
                val = (child.text or "").strip().split(":")[-1]
                if val:
                    dims[dim_key] = val
            elif lname == "typedMember":
                dim_name = child.get("dimension", "")
                dim_key = dim_name.split(":")[-1] if dim_name else "typed_dimension"
                val = "".join(child.itertext()).strip()
                if val:
                    dims[dim_key] = val

        if end_dt is not None:
            contexts[ctx_id] = XbrlContext(
                context_id=ctx_id,
                period_start=start_dt,
                period_end=end_dt,
                is_instant=is_instant,
                dimensions=dims,
            )

    # Reconcile legacy 2020-2024 NSE/BSE `in-bse-fin` XBRL generator quirks:
    # 1. FY20-FY23 `banking_entry_point_2019-09-30.xsd` `*_WEB.xml` filings omit
    #    `<xbrli:context id="OneD|FourD|OneI|FourI">` while declaring `DateOfStartOfFinancialYear`,
    #    `DateOfEndOfFinancialYear`, `DateOfEndOfReportingPeriod`, and sibling `One*D`/`Four*D`
    #    dimensional contexts.
    # 2. FY23-FY24 Annual XMLs frequently copy `OneD`'s 3-month `startDate` onto `FourD`'s XML
    #    header even though `DateOfStartOfReportingPeriod[FourD]` explicitly declares the full 12M FY.
    rep_starts: dict[str, date] = {}
    rep_ends: dict[str, date] = {}
    fy_start_fallback: date | None = None
    fy_end_fallback: date | None = None
    referenced_instants: set[str] = set()
    referenced_durations: set[str] = set()

    for el in root.iter():
        if not isinstance(el.tag, str):
            continue
        cref = el.get("contextRef")
        if not cref:
            continue
        lname = _local_name(el.tag)
        if cref in ("OneI", "FourI") and cref not in contexts:
            referenced_instants.add(cref)
        elif cref in ("OneD", "FourD") and cref not in contexts:
            referenced_durations.add(cref)
        if lname == "DateOfStartOfReportingPeriod":
            dt = _parse_iso_date(el.text)
            if dt is not None:
                rep_starts[cref] = dt
        elif lname == "DateOfEndOfReportingPeriod":
            dt = _parse_iso_date(el.text)
            if dt is not None:
                rep_ends[cref] = dt
        elif lname == "DateOfStartOfFinancialYear":
            dt = _parse_iso_date(el.text)
            if dt is not None and (fy_start_fallback is None or dt < fy_start_fallback):
                fy_start_fallback = dt
        elif lname == "DateOfEndOfFinancialYear":
            dt = _parse_iso_date(el.text)
            if dt is not None and (fy_end_fallback is None or dt > fy_end_fallback):
                fy_end_fallback = dt

    # Synthesize missing `rep_ends` for referenced `OneD`/`FourD` when only `fy_end_fallback` exists
    if fy_end_fallback is not None:
        for dcref in referenced_durations:
            rep_ends.setdefault(dcref, fy_end_fallback)

    def _infer_quarter_start(end_dt: date) -> date:
        # 3-month Indian quarter ending on end_dt (e.g., 2022-03-31 -> 2022-01-01)
        m_start = end_dt.month - 2
        y_start = end_dt.year
        if m_start <= 0:
            m_start += 12
            y_start -= 1
        return date(y_start, m_start, 1)

    for cref, r_end in rep_ends.items():
        r_start = rep_starts.get(cref)
        if r_start is None:
            if cref == "FourD" and fy_start_fallback is not None and fy_start_fallback <= r_end:
                r_start = fy_start_fallback
            elif cref == "OneD":
                # Prefer exact period_start from sibling dimensional `One*D` contexts matching r_end
                sib_starts = [
                    c.period_start
                    for cid_k, c in contexts.items()
                    if not c.is_instant
                    and c.period_start is not None
                    and c.period_end == r_end
                    and cid_k.startswith("One")
                    and cid_k.endswith("D")
                    and (r_end - c.period_start).days <= 100
                ]
                r_start = min(sib_starts) if sib_starts else _infer_quarter_start(r_end)
            elif fy_start_fallback is not None and fy_start_fallback <= r_end:
                r_start = fy_start_fallback
        if r_start is None or r_start > r_end:
            continue
        existing = contexts.get(cref)
        if existing is None:
            contexts[cref] = XbrlContext(
                context_id=cref,
                period_start=r_start,
                period_end=r_end,
                is_instant=False,
                dimensions={},
            )
        elif not existing.dimensions and not existing.is_instant:
            # Override copy-pasted 3M header dates when the filing's own reporting-period tags
            # declare a strictly wider duration (e.g., 12M `FourD` mis-headered as 3M Q4).
            existing_days = (
                (existing.period_end - existing.period_start).days
                if existing.period_start is not None
                else 0
            )
            declared_days = (r_end - r_start).days
            if declared_days > existing_days + 30:
                contexts[cref] = XbrlContext(
                    context_id=cref,
                    period_start=r_start,
                    period_end=r_end,
                    is_instant=False,
                    dimensions={},
                )

    latest_end = max(rep_ends.values(), default=fy_end_fallback)
    if latest_end is not None:
        for icref in referenced_instants:
            contexts[icref] = XbrlContext(
                context_id=icref,
                period_start=None,
                period_end=latest_end,
                is_instant=True,
                dimensions={},
            )

    return contexts


def _parse_units(root: etree._Element) -> dict[str, str]:
    """Map XBRL `<xbrli:unit id="...">` references to readable measure strings."""
    units: dict[str, str] = {}
    for unit_el in root.iter():
        if _local_name(unit_el.tag) != "unit":
            continue
        uid = unit_el.get("id")
        if not uid:
            continue
        measures = [
            (m.text or "").strip()
            for m in unit_el.iter()
            if _local_name(m.tag) == "measure" and m.text
        ]
        units[uid] = "/".join(measures) if measures else uid
    return units


# =====================================================================
# 3. 4-TAXONOMY TAG MAPS (LOCAL-NAME -> (statement, canonical_line_item, unit))
# =====================================================================
# Each tuple is `(statement, canonical_line_item, unit)`.
# Tag lists cover standard NSE `in-bse-fin` / `in-capmkt` / `ind-as` local names.

_COMMON_INDAS_BS_CF: dict[str, tuple[StatementType, str, UnitType]] = {
    # Balance Sheet
    "Assets": ("bs", "total_assets", "inr_crore"),
    "EquityAndLiabilities": ("bs", "total_equity_and_liabilities", "inr_crore"),
    "Equity": ("bs", "total_equity", "inr_crore"),
    "EquityAttributableToOwnersOfParent": ("bs", "attributable_net_worth", "inr_crore"),
    "NonControllingInterest": ("bs", "minority_interest", "inr_crore"),
    "Liabilities": ("bs", "total_liabilities", "inr_crore"),
    "NoncurrentLiabilities": ("bs", "non_current_liabilities", "inr_crore"),
    "CurrentLiabilities": ("bs", "current_liabilities", "inr_crore"),
    "BorrowingsNoncurrent": ("bs", "long_term_borrowings", "inr_crore"),
    "BorrowingsCurrent": ("bs", "short_term_borrowings", "inr_crore"),
    "LeaseLiabilitiesNoncurrent": ("bs", "lease_liabilities_noncurrent", "inr_crore"),
    "LeaseLiabilitiesCurrent": ("bs", "lease_liabilities_current", "inr_crore"),
    "RightOfUseAssets": ("bs", "rou_assets", "inr_crore"),
    "CashAndCashEquivalents": ("bs", "cash_and_cash_equivalents", "inr_crore"),
    "BankBalanceOtherThanCashAndCashEquivalents": ("bs", "other_bank_balances", "inr_crore"),
    "CurrentInvestments": ("bs", "current_investments", "inr_crore"),
    "TradeReceivablesCurrent": ("bs", "trade_receivables", "inr_crore"),
    "TradeReceivables": ("bs", "trade_receivables", "inr_crore"),
    "Inventories": ("bs", "inventories", "inr_crore"),
    "TradePayablesCurrent": ("bs", "trade_payables", "inr_crore"),
    "TradePayables": ("bs", "trade_payables", "inr_crore"),
    "Goodwill": ("bs", "goodwill", "inr_crore"),
    "PropertyPlantAndEquipment": ("bs", "net_ppe", "inr_crore"),
    "CapitalWorkInProgress": ("bs", "cwip", "inr_crore"),
    "InvestmentsAccountedForUsingEquityMethod": ("bs", "associates_investments", "inr_crore"),
    "PreferenceShareCapital": ("bs", "preference_capital", "inr_crore"),
    "PaidUpValueOfEquityShareCapital": ("bs", "paid_up_equity_capital", "inr_crore"),
    "EquityShareCapital": ("bs", "paid_up_equity_capital", "inr_crore"),
    "OtherEquity": ("bs", "reserves_and_surplus", "inr_crore"),
    "ReserveExcludingRevaluationReserves": ("bs", "reserves_and_surplus", "inr_crore"),
    "FaceValueOfEquityShareCapital": ("bs", "face_value_inr", "inr_per_share"),
    # Cash Flow Statement (covers both legacy `in-bse-fin` and SEBI 2025/26 `IFIndAs` tags)
    "CashFlowsFromUsedInOperatingActivities": ("cf", "cfo", "inr_crore"),
    "CashFlowsFromUsedInInvestingActivities": ("cf", "cfi", "inr_crore"),
    "CashFlowsFromUsedInFinancingActivities": ("cf", "cff", "inr_crore"),
    "PurchaseOfPropertyPlantAndEquipment": ("cf", "capex", "inr_crore"),
    "PurchaseOfPropertyPlantAndEquipmentClassifiedAsInvestingActivities": (
        "cf",
        "capex_ppe",
        "inr_crore",
    ),
    "PurchaseOfIntangibleAssetsClassifiedAsInvestingActivities": (
        "cf",
        "capex_intangibles",
        "inr_crore",
    ),
    "PaymentOfLeaseLiabilities": ("cf", "lease_payments", "inr_crore"),
    "PaymentsOfLeaseLiabilitiesClassifiedAsFinancingActivities": (
        "cf",
        "lease_payments",
        "inr_crore",
    ),
    "InterestPaidClassifiedAsFinancingActivities": ("cf", "interest_paid_cf", "inr_crore"),
    "NetIncreaseDecreaseInCashAndCashEquivalents": ("cf", "net_change_in_cash", "inr_crore"),
    # Statutory KPIs disclosed in SEBI Integrated Filings
    "DebtEquityRatio": ("kpi", "reported_d_e_ratio", "ratio"),
    "InterestServiceCoverageRatio": ("kpi", "reported_iscr", "ratio"),
}

_C_AND_I_PL: dict[str, tuple[StatementType, str, UnitType]] = {
    "RevenueFromOperations": ("pl", "revenue_from_ops", "inr_crore"),
    "OtherIncome": ("pl", "other_income", "inr_crore"),
    "Income": ("pl", "total_income", "inr_crore"),
    "TotalIncome": ("pl", "total_income", "inr_crore"),
    "CostOfMaterialsConsumed": ("pl", "cost_of_materials", "inr_crore"),
    "PurchasesOfStockInTrade": ("pl", "purchases_stock_in_trade", "inr_crore"),
    "ChangesInInventoriesOfFinishedGoodsWorkInProgressAndStockInTrade": (
        "pl",
        "inventory_change",
        "inr_crore",
    ),
    "EmployeeBenefitExpense": ("pl", "employee_benefit_expense", "inr_crore"),
    "FinanceCosts": ("pl", "finance_costs", "inr_crore"),
    "DepreciationDepletionAndAmortisationExpense": ("pl", "depreciation", "inr_crore"),
    "OtherExpenses": ("pl", "other_expenses", "inr_crore"),
    "Expenses": ("pl", "total_expenses", "inr_crore"),
    "TotalExpenses": ("pl", "total_expenses", "inr_crore"),
    "ProfitBeforeExceptionalItemsAndTax": ("pl", "pbt_before_exceptionals", "inr_crore"),
    "ExceptionalItemsBeforeTax": ("pl", "exceptional_items", "inr_crore"),
    "ShareOfProfitLossOfAssociatesAndJointVenturesAccountedForUsingEquityMethod": (
        "pl",
        "share_of_associates_jv",
        "inr_crore",
    ),
    "ProfitBeforeTax": ("pl", "pbt", "inr_crore"),
    "TaxExpense": ("pl", "tax_expense", "inr_crore"),
    "ProfitLossForPeriod": ("pl", "pat", "inr_crore"),
    "ProfitOrLossAttributableToOwnersOfParent": ("pl", "attributable_pat", "inr_crore"),
    "ProfitLossForPeriodAttributableToOwnersOfParent": ("pl", "attributable_pat", "inr_crore"),
    "ProfitLossAttributableToOwnersOfParent": ("pl", "attributable_pat", "inr_crore"),
    "ProfitOrLossAttributableToNonControllingInterests": ("pl", "minority_pat", "inr_crore"),
    "ProfitLossForPeriodAttributableToNonControllingInterests": ("pl", "minority_pat", "inr_crore"),
    "ProfitLossAttributableToNonControllingInterests": ("pl", "minority_pat", "inr_crore"),
    "ComprehensiveIncomeForThePeriodAttributableToOwnersOfParentNonControllingInterests": (
        "pl",
        "nci_total_ci",
        "inr_crore",
    ),
    "BasicEarningsLossPerShareFromContinuingOperations": ("pl", "raw_basic_eps", "inr_per_share"),
    "BasicEarningsLossPerShareFromContinuingAndDiscontinuedOperations": (
        "pl",
        "raw_basic_eps",
        "inr_per_share",
    ),
    "DilutedEarningsLossPerShareFromContinuingOperations": (
        "pl",
        "raw_diluted_eps",
        "inr_per_share",
    ),
    "DilutedEarningsLossPerShareFromContinuingAndDiscontinuedOperations": (
        "pl",
        "raw_diluted_eps",
        "inr_per_share",
    ),
}

_NBFC_INDAS_EXTRA: dict[str, tuple[StatementType, str, UnitType]] = {
    "InterestIncome": ("pl", "interest_income", "inr_crore"),
    "InterestEarned": ("pl", "interest_income", "inr_crore"),
    "FeesAndCommissionIncome": ("pl", "fee_and_commission_income", "inr_crore"),
    "NetGainOnFairValueChanges": ("pl", "net_gain_fair_value", "inr_crore"),
    "ImpairmentOnFinancialInstruments": ("pl", "impairment_provisions", "inr_crore"),
    "Loans": ("bs", "loans_and_advances", "inr_crore"),
    "DebtSecurities": ("bs", "debt_securities", "inr_crore"),
    "BorrowingsOtherThanDebtSecurities": ("bs", "other_borrowings", "inr_crore"),
    "Borrowings": ("bs", "other_borrowings", "inr_crore"),
    "SubordinatedLiabilities": ("bs", "subordinated_liabilities", "inr_crore"),
    # Schedule III Division III NBFC Financial vs Non-Financial BS pillars (including SEBI typo)
    "FinancialAssets": ("bs", "financial_assets", "inr_crore"),
    "FinanicalAssets": ("bs", "financial_assets", "inr_crore"),
    "FinancialLiabilities": ("bs", "financial_liabilities", "inr_crore"),
    "NonFinancialAssets": ("bs", "non_financial_assets", "inr_crore"),
    "NonFinancialLiabilities": ("bs", "non_financial_liabilities", "inr_crore"),
    "CapitalAdequacyRatio": ("kpi", "crar_pct", "pct"),
    "PercentageOfGrossNpa": ("kpi", "gnpa_pct", "pct"),
    "PercentageOfNetNpa": ("kpi", "nnpa_pct", "pct"),
    "ReturnOnAssets": ("kpi", "roa_pct", "pct"),
}

_BANK_IGAAP_MAP: dict[str, tuple[StatementType, str, UnitType]] = {
    # Banking Regulation Act Form A/B P&L (covers both legacy `in-bse-fin` and 2026 `IFBanking V2.1`)
    "InterestEarned": ("pl", "interest_earned", "inr_crore"),
    "InterestExpended": ("pl", "interest_expended", "inr_crore"),
    "OtherIncome": ("pl", "other_income", "inr_crore"),
    "TotalIncome": ("pl", "total_income", "inr_crore"),
    "OperatingExpenses": ("pl", "operating_expenses", "inr_crore"),
    "OperatingProfitBeforeProvisionsAndContingencies": ("pl", "ppop", "inr_crore"),
    "OperatingProfitBeforeProvisionAndContingencies": ("pl", "ppop", "inr_crore"),
    "ProvisionsOtherThanTaxAndContingencies": ("pl", "provisions_and_contingencies", "inr_crore"),
    "ProfitLossFromOrdinaryActivitiesBeforeTax": ("pl", "pbt", "inr_crore"),
    "ProfitBeforeExtraordinaryItemsAndTax": ("pl", "pbt", "inr_crore"),
    "ProfitBeforeTax": ("pl", "pbt", "inr_crore"),
    "TaxExpense": ("pl", "tax_expense", "inr_crore"),
    "ProfitLossForThePeriod": ("pl", "pat", "inr_crore"),
    "ProfitLossForPeriod": ("pl", "pat", "inr_crore"),
    "ProfitLossFromOrdinaryActivitiesAfterTax": ("pl", "pat", "inr_crore"),
    "ProfitLossOfMinorityInterest": ("pl", "minority_pat", "inr_crore"),
    "NetProfitLossForPeriod": ("pl", "attributable_pat", "inr_crore"),
    "ProfitLossAfterTaxesMinorityInterestAndShareOfProfitLossOfAssociates": (
        "pl",
        "attributable_pat",
        "inr_crore",
    ),
    "ProfitOrLossAttributableToOwnersOfParent": ("pl", "attributable_pat", "inr_crore"),
    "BasicEarningsLossPerShareBeforeExtraordinaryItems": ("pl", "raw_basic_eps", "inr_per_share"),
    "BasicEarningsLossPerShareFromContinuingOperations": ("pl", "raw_basic_eps", "inr_per_share"),
    "DilutedEarningsLossPerShareBeforeExtraordinaryItems": (
        "pl",
        "raw_diluted_eps",
        "inr_per_share",
    ),
    "DilutedEarningsLossPerShareFromContinuingOperations": (
        "pl",
        "raw_diluted_eps",
        "inr_per_share",
    ),
    # Banking Balance Sheet & Statutory Asset-Quality KPIs
    "Capital": ("bs", "paid_up_equity_capital", "inr_crore"),
    "PaidUpValueOfEquityShareCapital": ("bs", "paid_up_equity_capital", "inr_crore"),
    "ReservesAndSurplus": ("bs", "reserves_and_surplus", "inr_crore"),
    "ReserveExcludingRevaluationReserves": ("bs", "reserves_and_surplus", "inr_crore"),
    "EquityAttributableToOwnersOfParent": ("bs", "attributable_net_worth", "inr_crore"),
    "CapitalAndLiabilities": ("bs", "total_equity_and_liabilities", "inr_crore"),
    "Deposits": ("bs", "deposits", "inr_crore"),
    "Borrowings": ("bs", "borrowings", "inr_crore"),
    "Advances": ("bs", "advances", "inr_crore"),
    "Investments": ("bs", "investments", "inr_crore"),
    "Assets": ("bs", "total_assets", "inr_crore"),
    "GrossNpa": ("bs", "gross_npa", "inr_crore"),
    "GrossNonPerformingAssets": ("bs", "gross_npa", "inr_crore"),
    "NetNpa": ("bs", "net_npa", "inr_crore"),
    "NonPerformingAssets": ("bs", "net_npa", "inr_crore"),
    "PercentageOfGrossNpa": ("kpi", "gnpa_pct", "pct"),
    "PercentageOfNetNpa": ("kpi", "nnpa_pct", "pct"),
    "PercentageOfNpa": ("kpi", "nnpa_pct", "pct"),
    "CapitalAdequacyRatio": ("kpi", "crar_pct", "pct"),
    "BaselIIICapitalAdequacyRatio": ("kpi", "crar_pct", "pct"),
    "CET1Ratio": ("kpi", "cet1_ratio_pct", "pct"),
    "AdditionalTier1Ratio": ("kpi", "at1_ratio_pct", "pct"),
    "ReturnOnAssets": ("kpi", "roa_pct", "pct"),
    "NetInterestMargin": ("kpi", "nim_pct", "pct"),
    "CashFlowsFromUsedInOperatingActivities": ("cf", "cfo", "inr_crore"),
    "PurchaseOfTangibleAssetsClassifiedAsInvestingActivities": ("cf", "capex_ppe", "inr_crore"),
    "PurchaseOfIntangibleAssetsClassifiedAsInvestingActivities": (
        "cf",
        "capex_intangibles",
        "inr_crore",
    ),
}

_INSURER_IRDAI_MAP: dict[str, tuple[StatementType, str, UnitType]] = {
    # Policyholders' Technical Account (Form A-RA & 2026 SEBI IFInsurance)
    "NetPremiumEarned": ("policyholder_pl", "net_premium_earned", "inr_crore"),
    "NetPremiumIncome": ("policyholder_pl", "net_premium_earned", "inr_crore"),
    "GrossPremiumWritten": ("policyholder_pl", "gross_premium_written", "inr_crore"),
    "GrossPremiumIncome": ("policyholder_pl", "gross_premium_written", "inr_crore"),
    "IncomeFromInvestmentsPolicyholders": (
        "policyholder_pl",
        "policyholder_investment_income",
        "inr_crore",
    ),
    "CommissionExpenses": ("policyholder_pl", "commission_expenses", "inr_crore"),
    "OperatingExpensesRelatedToInsuranceBusiness": (
        "policyholder_pl",
        "insurance_opex",
        "inr_crore",
    ),
    "BenefitsPaidNet": ("policyholder_pl", "benefits_paid_net", "inr_crore"),
    "ChangeInValuationOfLiabilityInRespectOfLifePolicies": (
        "policyholder_pl",
        "change_in_policy_liability",
        "inr_crore",
    ),
    "SurplusDeficitInPolicyholdersAccount": (
        "policyholder_pl",
        "policyholder_surplus",
        "inr_crore",
    ),
    # General Insurance (IRDAI `IFGI` / `in-capmkt` Form B-RA / B-PL)
    "GrossPremiumsWritten": ("policyholder_pl", "gross_premium_written", "inr_crore"),
    "NetPremiumWritten": ("policyholder_pl", "net_premium_written", "inr_crore"),
    "PremiumEarned": ("policyholder_pl", "net_premium_earned", "inr_crore"),
    "IncurredClaims": ("policyholder_pl", "incurred_claims", "inr_crore"),
    "UnderwritingProfitOrLoss": ("policyholder_pl", "underwriting_profit", "inr_crore"),
    "OperatingProfitOrLoss": ("policyholder_pl", "insurance_operating_profit", "inr_crore"),
    "CombinedRatio": ("kpi", "combined_ratio_pct", "pct"),
    "IncurredClaimRatio": ("kpi", "incurred_claim_ratio_pct", "pct"),
    "NetRetentionRatio": ("kpi", "net_retention_ratio_pct", "pct"),
    # Shareholders' P&L Account (Form A-PL / B-PL)
    "TransferFromPolicyholdersAccount": (
        "shareholder_pl",
        "transfer_from_policyholders",
        "inr_crore",
    ),
    "IncomeFromInvestmentsShareholders": (
        "shareholder_pl",
        "shareholder_investment_income",
        "inr_crore",
    ),
    "OtherExpensesShareholders": ("shareholder_pl", "shareholder_expenses", "inr_crore"),
    "ProfitBeforeTax": ("shareholder_pl", "pbt", "inr_crore"),
    "ProfitLossBeforeTax": ("shareholder_pl", "pbt", "inr_crore"),
    "ProfitOrLossBeforeTax": ("shareholder_pl", "pbt", "inr_crore"),
    "TaxExpense": ("shareholder_pl", "tax_expense", "inr_crore"),
    # In SEBI `IFLI` filings, `ProvisionsForTaxes` is Shareholders' Account tax
    # (whereas `ProvisionForTax` belongs to the Policyholders' Technical Account).
    "ProvisionsForTaxes": ("shareholder_pl", "tax_expense", "inr_crore"),
    "ProfitLossForPeriod": ("shareholder_pl", "attributable_pat", "inr_crore"),
    "ProfitLossAfterTax": ("shareholder_pl", "attributable_pat", "inr_crore"),
    "ProfitLossAfterTaxAndExtraordinaryItems": ("shareholder_pl", "attributable_pat", "inr_crore"),
    "ProfitLossAfterTaxBeforeExtraordinaryItems": (
        "shareholder_pl",
        "attributable_pat",
        "inr_crore",
    ),
    "BasicEarningsLossPerShareFromContinuingOperations": (
        "shareholder_pl",
        "raw_basic_eps",
        "inr_per_share",
    ),
    "DilutedEarningsLossPerShareFromContinuingOperations": (
        "shareholder_pl",
        "raw_diluted_eps",
        "inr_per_share",
    ),
    "BasicAndDilutedEPSBeforeExtraordinaryItemsNetOfTaxExpenseForThePeriodNotToBeAnnualized": (
        "shareholder_pl",
        "raw_diluted_eps",
        "inr_per_share",
    ),
    # Balance Sheet, Cash Flow & IRDAI Statutory KPIs
    "EquityAttributableToOwnersOfParent": ("bs", "attributable_net_worth", "inr_crore"),
    "ShareholdersFunds": ("bs", "attributable_net_worth", "inr_crore"),
    "Equity": ("bs", "attributable_net_worth", "inr_crore"),
    "PaidUpEquityCapital": ("bs", "paid_up_equity_capital", "inr_crore"),
    "ReservesAndSurplus": ("bs", "reserves_and_surplus", "inr_crore"),
    "PolicyholdersFunds": ("bs", "policyholders_funds", "inr_crore"),
    "Assets": ("bs", "total_assets", "inr_crore"),
    "CashFlowsFromUsedInOperatingActivities": ("cf", "cfo", "inr_crore"),
    "SolvencyRatio": ("kpi", "solvency_ratio", "ratio"),
    "EmbeddedValue": ("kpi", "embedded_value", "inr_crore"),
    "ValueOfNewBusinessMargin": ("kpi", "vnb_margin_pct", "pct"),
    "PurchaseOfPropertyPlantAndEquipmentClassifiedAsInvestingActivities": (
        "cf",
        "capex_ppe",
        "inr_crore",
    ),
    "PaymentsOfLeaseLiabilitiesClassifiedAsFinancingActivities": (
        "cf",
        "lease_payments",
        "inr_crore",
    ),
}

TAXONOMY_TAG_MAPS: dict[TaxonomyType, dict[str, tuple[StatementType, str, UnitType]]] = {
    "c_and_i_indas": {**_COMMON_INDAS_BS_CF, **_C_AND_I_PL},
    "nbfc_indas": {**_COMMON_INDAS_BS_CF, **_C_AND_I_PL, **_NBFC_INDAS_EXTRA},
    "bank_igaap": _BANK_IGAAP_MAP,
    "insurer_irdai_indas117": _INSURER_IRDAI_MAP,
}

# Segment dimensional tags (`SegmentAxis` / `ReportableSegmentsAxis` / `SegmentRevenueAxis`)
_SEGMENT_TAGS: dict[str, str] = {
    "SegmentRevenue": "revenue_inr_crore",
    "SegmentRevenueFromOperations": "revenue_inr_crore",
    "RevenueFromOperations": "revenue_inr_crore",
    "NetPremium": "revenue_inr_crore",
    "SegmentResult": "ebit_inr_crore",
    "SegmentProfitLossBeforeTaxAndFinanceCosts": "ebit_inr_crore",
    "SegmentProfitBeforeTax": "ebit_inr_crore",
    "SegmentAssets": "assets_inr_crore",
    "NetSegmentAssets": "assets_inr_crore",
    "SegmentLiabilities": "liabilities_inr_crore",
    "NetSegmentLiabilities": "liabilities_inr_crore",
}


# =====================================================================
# 4. TAXONOMY-SPECIFIC RECONCILIATION VALIDATOR (FinMR-STYLE CHECKS)
# =====================================================================


def reconcile_reg33_bundle(
    taxonomy_type: TaxonomyType,
    financials: list[FinancialRecord],
    *,
    unit_quantum_crore: Decimal = Decimal("0.01"),
) -> ReconciliationReport:
    """
    Run tolerance-banded accounting identity checks tailored to each of the 4 Indian
    reporting taxonomies.

    Tolerance band: `±max(2 * unit_quantum_crore, 0.05% * max(|anchor|, 1))` (with a
    minimum floor of ₹0.50 Cr to absorb Schedule III rounding across sub-line items).

    Example:
        >>> report = reconcile_reg33_bundle("c_and_i_indas", financials)
        >>> report.passed
        True
    """
    by_period: dict[str, dict[str, Decimal]] = defaultdict(dict)
    stmts_by_period: dict[str, set[str]] = defaultdict(set)
    for rec in financials:
        by_period[rec.period][rec.line_item] = rec.value_inr_crore
        stmts_by_period[rec.period].add(rec.statement)

    checks: list[ReconciliationCheck] = []
    quarantined: list[str] = []

    if not financials:
        quarantined.append("empty_financials_no_mapped_facts: zero canonical rows extracted from XBRL")
        return ReconciliationReport(
            taxonomy_type=taxonomy_type,
            passed=False,
            checks=checks,
            quarantined_reasons=quarantined,
        )

    def _add_check(
        name: str, period: str, expected: Decimal, actual: Decimal, anchor: Decimal
    ) -> None:
        diff = abs(expected - actual)
        tol = max(Decimal("0.50"), Decimal(2) * unit_quantum_crore, abs(anchor) * Decimal("0.0005"))
        ok = diff <= tol
        checks.append(
            ReconciliationCheck(
                check_name=name,
                period=period,
                expected=expected.quantize(Decimal("0.0001")),
                actual=actual.quantize(Decimal("0.0001")),
                diff=diff.quantize(Decimal("0.0001")),
                tolerance=tol.quantize(Decimal("0.0001")),
                passed=ok,
            )
        )
        if not ok:
            quarantined.append(
                f"{period} {name} failed: expected={expected:.2f} Cr vs actual={actual:.2f} Cr "
                f"(diff={diff:.2f} > tol={tol:.2f})"
            )

    for period, vals in sorted(by_period.items()):
        period_checks_before = len(checks)
        period_stmts = stmts_by_period[period]
        if taxonomy_type in ("c_and_i_indas", "nbfc_indas"):
            # P&L Identity: In SEBI `IFIndAs V2.1`, Share of Associates/JVs is reported AFTER tax
            # (`Revenue + Other Income - Total Expenses + Exceptionals == PBT`), whereas older
            # filings occasionally include Associates before PBT. Accept whichever matches closer!
            if "revenue_from_ops" in vals and "total_expenses" in vals and "pbt" in vals:
                rev = vals["revenue_from_ops"]
                other_inc = vals.get("other_income", Decimal(0))
                exp = vals["total_expenses"]
                assoc = vals.get("share_of_associates_jv", Decimal(0))
                exc = vals.get("exceptional_items", Decimal(0))
                pbt_ex_assoc = rev + other_inc - exp + exc
                pbt_incl_assoc = pbt_ex_assoc + assoc
                computed_pbt = (
                    pbt_ex_assoc
                    if abs(pbt_ex_assoc - vals["pbt"]) <= abs(pbt_incl_assoc - vals["pbt"])
                    else pbt_incl_assoc
                )
                _add_check(
                    "indas_pl_to_pbt",
                    period,
                    expected=computed_pbt,
                    actual=vals["pbt"],
                    anchor=max(abs(rev), abs(vals["pbt"]), Decimal(1)),
                )

            # BS Identity (ONLY when Balance Sheet items are present — never fail Q1/Q3 P&L-only!)
            if "total_assets" in vals and "total_equity_and_liabilities" in vals:
                _add_check(
                    "indas_bs_balance",
                    period,
                    expected=vals["total_assets"],
                    actual=vals["total_equity_and_liabilities"],
                    anchor=max(abs(vals["total_assets"]), Decimal(1)),
                )
            elif "total_assets" in vals and "total_equity" in vals and "total_liabilities" in vals:
                _add_check(
                    "indas_bs_assets_eq_liab_equity",
                    period,
                    expected=vals["total_assets"],
                    actual=vals["total_equity"] + vals["total_liabilities"],
                    anchor=max(abs(vals["total_assets"]), Decimal(1)),
                )

            # CF Identity (ONLY when all 3 CF pillars + ΔCash are reported)
            if {"cfo", "cfi", "cff", "net_change_in_cash"}.issubset(vals):
                _add_check(
                    "indas_cf_bridge",
                    period,
                    expected=vals["cfo"] + vals["cfi"] + vals["cff"],
                    actual=vals["net_change_in_cash"],
                    anchor=max(abs(vals["cfo"]), abs(vals["net_change_in_cash"]), Decimal(1)),
                )

        elif taxonomy_type == "bank_igaap":
            # Banking Form A/B Identity 1: NII + Other Income - Operating Expenses ≈ PPOP
            if {"interest_earned", "interest_expended", "operating_expenses", "ppop"}.issubset(
                vals
            ):
                nii = vals["interest_earned"] - vals["interest_expended"]
                other_inc = vals.get("other_income", Decimal(0))
                computed_ppop = nii + other_inc - vals["operating_expenses"]
                _add_check(
                    "bank_nii_to_ppop",
                    period,
                    expected=computed_ppop,
                    actual=vals["ppop"],
                    anchor=max(abs(vals["interest_earned"]), abs(vals["ppop"]), Decimal(1)),
                )

            # Banking Form A/B Identity 2:
            # - When `pbt` is present, verify `PBT - Tax ≈ Total PAT` (using pre-MI `pat` when
            #   reported on consolidated filings so Minority Interest does not cause false failures,
            #   falling back to `attributable_pat` on standalone filings).
            # - Fallback when `pbt` is absent: verify `PPOP - Provisions - Tax ≈ Total PAT`.
            bank_pat_check = vals.get("pat", vals.get("attributable_pat"))
            if "pbt" in vals and "tax_expense" in vals and bank_pat_check is not None:
                _add_check(
                    "bank_pbt_to_pat",
                    period,
                    expected=vals["pbt"] - vals["tax_expense"],
                    actual=bank_pat_check,
                    anchor=max(abs(vals["pbt"]), abs(bank_pat_check), Decimal(1)),
                )
            elif (
                {"ppop", "provisions_and_contingencies", "tax_expense"}.issubset(vals)
                and bank_pat_check is not None
            ):
                computed_pat = (
                    vals["ppop"] - vals["provisions_and_contingencies"] - vals["tax_expense"]
                )
                _add_check(
                    "bank_ppop_to_pat",
                    period,
                    expected=computed_pat,
                    actual=bank_pat_check,
                    anchor=max(abs(vals["ppop"]), abs(bank_pat_check), Decimal(1)),
                )

        elif taxonomy_type == "insurer_irdai_indas117" and {
            "pbt",
            "tax_expense",
            "attributable_pat",
        }.issubset(vals):
            # Insurer Shareholders' P&L check: PBT - Tax ≈ Attributable PAT
            _add_check(
                "insurer_pbt_to_pat",
                period,
                expected=vals["pbt"] - vals["tax_expense"],
                actual=vals["attributable_pat"],
                anchor=max(abs(vals["pbt"]), abs(vals["attributable_pat"]), Decimal(1)),
            )

        # Fail-closed guard: whenever a period emits P&L statement rows (`pl` / `shareholder_pl`),
        # at least one taxonomy identity check MUST have executed for that period.
        has_pl_statement = bool(period_stmts & {"pl", "shareholder_pl"})
        if has_pl_statement and len(checks) == period_checks_before:
            quarantined.append(
                f"{period} missing_mandatory_identity_inputs: P&L rows extracted for "
                f"`{taxonomy_type}` but required reconciliation inputs were unmapped."
            )

    return ReconciliationReport(
        taxonomy_type=taxonomy_type,
        passed=len(quarantined) == 0,
        checks=checks,
        quarantined_reasons=quarantined,
    )


# =====================================================================
# 5. REG-33 FINANCIALS & SEGMENTS PARSER
# =====================================================================


def detect_accounting_standard(
    xml_bytes: bytes,
    taxonomy_type: TaxonomyType,
    *,
    _root: etree._Element | None = None,
) -> AccountingStandardType:
    """
    Determine the actual filing-level accounting framework directly from XBRL namespaces/tags.

    Critical for FY 2026–27 Indian insurers: IRDAI brought Ind-AS 117 into effect April 1, 2026
    with a 12-month forbearance window through March 31, 2027 (only 11 early-adopter insurers
    switched in FY27 while peers such as HDFCLIFE and SBILIFE continued filing under Schedule II
    `IntegratedFinance_LI` / `IFLI`). Inspecting the XML prevents silently comparing Schedule II
    and Ind-AS 117 earnings across peers.

    Example:
        >>> detect_accounting_standard(b"<xbrli:xbrl/>", "bank_igaap")
        'bank_igaap'
    """
    if taxonomy_type == "bank_igaap":
        return "bank_igaap"
    if taxonomy_type in ("c_and_i_indas", "nbfc_indas"):
        return "ind_as"

    # Insurer filing: inspect root namespaces and local tags for Ind-AS 117 vs Schedule II
    root = _root if _root is not None else _parse_xml_bytes(xml_bytes)
    ns_blob = " ".join(str(v).lower() for v in root.nsmap.values() if v)
    header_snippet = xml_bytes[:1024].decode("utf-8", errors="ignore").lower()
    if any(
        marker in ns_blob or marker in header_snippet
        for marker in ("indas", "ind_as", "ind-as", "117")
    ):
        return "irdai_ind_as_117"
    local_tags = {_local_name(el.tag).lower() for el in root.iter()}
    if any(
        tag in local_tags
        for tag in (
            "insurancecontractrevenue",
            "contractualservicemargin",
            "insuranceserviceresult",
        )
    ):
        return "irdai_ind_as_117"
    return "irdai_schedule_ii"


def parse_reg33_xbrl(
    xml_bytes: bytes,
    *,
    company_id: str,
    taxonomy_type: TaxonomyType,
    basis: BasisType,
    available_from: date,
    source_url: str | None = None,
    fy_end_month: int = 3,
    _root: etree._Element | None = None,
) -> Reg33Bundle:
    """
    Parse an NSE/BSE SEBI Reg-33 XBRL XML filing (Consolidated or Standalone) across
    any of the 4 Indian accounting taxonomies, stage raw facts, derive normalized
    financials & segments in ₹ Crores, and run taxonomy-specific reconciliation.

    Example:
        >>> bundle = parse_reg33_xbrl(
        ...     xml_bytes,
        ...     company_id="INFY",
        ...     taxonomy_type="c_and_i_indas",
        ...     basis="consolidated",
        ...     available_from=date(2026, 1, 16),
        ... )
        >>> bundle.reconciliation.passed
        True
    """
    root = _root if _root is not None else _parse_xml_bytes(xml_bytes)
    contexts = _parse_contexts(root)
    units = _parse_units(root)
    acct_std = detect_accounting_standard(xml_bytes, taxonomy_type, _root=root)

    content_hash = hashlib.sha256(xml_bytes).hexdigest()[:24]

    # Map non-dimensional flow contexts to Indian fiscal period tuples so instant (BS)
    # contexts can attach to the matching period ending on the same date.
    flow_by_end: dict[
        date, list[tuple[str, Literal["annual", "quarterly", "half_yearly"], int]]
    ] = defaultdict(list)
    ctx_period: dict[str, tuple[str, Literal["annual", "quarterly", "half_yearly"], int]] = {}
    for cid, ctx in contexts.items():
        if ctx.is_instant:
            continue
        labeled = label_indian_fiscal_period(
            ctx.period_start, ctx.period_end, fy_end_month=fy_end_month
        )
        if labeled is not None:
            ctx_period[cid] = labeled
            if not ctx.dimensions:
                flow_by_end[ctx.period_end].append(labeled)

    # For instant contexts (Balance Sheet), prefer annual > half_yearly > quarterly ending on same date
    prio = {"annual": 0, "half_yearly": 1, "quarterly": 2}
    for cid, ctx in contexts.items():
        if not ctx.is_instant:
            continue
        candidates = flow_by_end.get(ctx.period_end)
        if candidates:
            ctx_period[cid] = min(candidates, key=lambda x: prio[x[1]])
        else:
            # Standalone instant context with no matching flow -> infer FY or H1 from end date
            if fy_end_month == 3 and ctx.period_end.month == 3:
                ctx_period[cid] = (f"FY{ctx.period_end.year % 100:02d}", "annual", 12)
            elif fy_end_month == 3 and ctx.period_end.month == 9:
                ctx_period[cid] = (f"H1FY{(ctx.period_end.year + 1) % 100:02d}", "half_yearly", 6)

    # Pick latest primary period chronologically by `(period_end, period_months)` rather than
    # lexicographical string sort (where 'Q4FY25' > 'Q1FY27').
    if ctx_period:
        best_cid = max(
            ctx_period.keys(),
            key=lambda cid_k: (
                contexts[cid_k].period_end,
                ctx_period[cid_k][2],
                0 if contexts[cid_k].dimensions else 1,
            ),
        )
        latest_period = ctx_period[best_cid][0]
    else:
        latest_period = f"FY{available_from.year % 100:02d}"
    doc_id = f"xbrl:reg33:{company_id}:{basis}:{latest_period}:{content_hash[:8]}"
    doc = DocumentRecord(
        doc_id=doc_id,
        company_id=company_id,
        source_name="nse",
        doc_type="xbrl_reg33",
        title=f"{company_id} Reg-33 {basis.title()} {latest_period} ({taxonomy_type})",
        period=latest_period,
        url=source_url,
        published_on=available_from,
        hash=content_hash,
    )

    tag_map = TAXONOMY_TAG_MAPS[taxonomy_type]

    # Pre-scan percentage tags at the filing level so sub-1% ratios (e.g. 0.41% NNPA)
    # are never multiplied by 100x when the filing already reports 0..100 percentages.
    # Also pre-scan human-readable dimensional descriptions for Segments and Ind-AS 116
    # Balance Sheet breakdown axes (`Other*FinancialLiabilitiesAxis`, `OtherNoncurrentAssetsAxis`),
    # and detect SEBI General Insurance (`IFGI`) vs Life Insurance (`IFLI`) filings.
    pct_probe_values: list[Decimal] = []
    seg_desc_by_ctx: dict[str, str] = {}
    seg_desc_by_member: dict[str, str] = {}
    dim_desc_by_ctx: dict[str, str] = {}
    audit_events: list[AuditEventRecord] = []
    seen_audit_titles: set[str] = set()
    non_dim_tag_names: set[str] = set()

    for el in root.iter():
        ctx_ref = el.get("contextRef")
        if not ctx_ref or ctx_ref not in contexts:
            continue
        ctx = contexts[ctx_ref]
        tname = _local_name(el.tag)
        tlow = tname.lower()
        txt = (el.text or "").strip()

        if not ctx.dimensions:
            if txt:
                non_dim_tag_names.add(tname)
            mapped_probe = tag_map.get(tname)
            if mapped_probe and mapped_probe[2] == "pct":
                num_p = _parse_decimal(txt)
                if num_p is not None:
                    pct_probe_values.append(num_p)
            # Capture modified/qualified statutory audit opinions (SEBI Reg-33(3)(d) / SA 705)
            if (
                tname == "DeclarationOfUnmodifiedOpinionOrStatementOnImpactOfAuditQualification"
                and txt
            ):
                low_decl = txt.lower()
                if "unmodified" not in low_decl and any(
                    kw in low_decl
                    for kw in ("modified", "qualified", "qualification", "adverse", "disclaimer")
                ):
                    ev_title = f"Modified / Qualified Statutory Audit Opinion ({latest_period}, {basis})"
                    if ev_title not in seen_audit_titles:
                        seen_audit_titles.add(ev_title)
                        audit_events.append(
                            AuditEventRecord(
                                company_id=company_id,
                                event_date=available_from,
                                category="forensic_audit",
                                title=ev_title,
                                url=source_url,
                                summary=f"SEBI Reg-33 filing reported: {txt[:300]}",
                            )
                        )
            continue

        # Dimensional descriptions for reportable segments and Schedule III breakdown lines
        if txt and tname in ("DescriptionOfReportableSegment", "DescriptionOfReportableSegments"):
            seg_desc_by_ctx[ctx_ref] = txt
            for dk, dv in ctx.dimensions.items():
                if "segment" in dk.lower():
                    seg_desc_by_member[dv] = txt
        elif txt and tlow.startswith("descriptionofother"):
            dim_desc_by_ctx[ctx_ref] = txt

    pct_scale_mode = _infer_pct_scale_mode(pct_probe_values)

    # General Insurance (`IFGI`, e.g., ICICIGI) reports Shareholders' tax under `ProvisionForTax`
    # (never `ProvisionsForTaxes`) and stores net worth in `PaidUpEquityCapital + ReservesAndSurplus`
    # rather than `ShareholdersFunds`. Life Insurance (`IFLI`) keeps `ProvisionsForTaxes` strictly.
    if (
        taxonomy_type == "insurer_irdai_indas117"
        and "ProvisionsForTaxes" not in non_dim_tag_names
        and bool(
            non_dim_tag_names
            & {"ProfitOrLossBeforeTax", "GrossPremiumsWritten", "CombinedRatio", "UnderwritingProfitOrLoss"}
        )
    ):
        tag_map = dict(tag_map)
        tag_map["ProvisionForTax"] = ("shareholder_pl", "tax_expense", "inr_crore")
        tag_map.pop("ShareholdersFunds", None)

    raw_facts: list[RawXbrlFact] = []
    # Deduplicate by (period, period_type, statement, line_item) with explicit tag priority
    # so post-Minority-Interest attributable PAT always overrides earlier pre-MI tags.
    _HIGH_PRIORITY_TAGS = {
        "ProfitLossAfterTaxesMinorityInterestAndShareOfProfitLossOfAssociates",
        "ProfitOrLossAttributableToOwnersOfParent",
        "ProfitLossForPeriodAttributableToOwnersOfParent",
        "EquityAttributableToOwnersOfParent",
    }
    fin_map: dict[tuple[str, str, str, str], FinancialRecord] = {}
    fin_tag_prio: dict[tuple[str, str, str, str], int] = {}
    seg_acc: dict[tuple[str, str, str], dict[str, Decimal]] = defaultdict(dict)
    # Dimensional Schedule III Ind-AS 116 lease/ROU accumulators keyed by (period_label, period_type, period_end, period_months)
    dim_lease_nc: dict[tuple[str, Literal["annual", "quarterly", "half_yearly"], date, int], Decimal] = defaultdict(Decimal)
    dim_lease_cur: dict[tuple[str, Literal["annual", "quarterly", "half_yearly"], date, int], Decimal] = defaultdict(Decimal)
    dim_rou_assets: dict[tuple[str, Literal["annual", "quarterly", "half_yearly"], date, int], Decimal] = defaultdict(Decimal)
    # Embedded SEBI Integrated Filing RPT buckets (`RelatedPartyTransactionAxis`)
    rpt_buckets: dict[str, dict[str, str | Decimal | date]] = defaultdict(dict)
    rpt_latest_end: date | None = None

    for el in root.iter():
        ctx_ref = el.get("contextRef")
        if not ctx_ref or ctx_ref not in contexts:
            continue
        raw_val = (el.text or "").strip()
        if not raw_val:
            continue

        ctx = contexts[ctx_ref]
        tag_name = _local_name(el.tag)
        unit_ref = el.get("unitRef")
        unit_measure = units.get(unit_ref, unit_ref) if unit_ref else None
        scale_attr = el.get("scale")
        decimals = el.get("decimals")

        # Stage EVERY fact into `raw_xbrl_facts` for immutable raw lineage
        raw_facts.append(
            RawXbrlFact(
                doc_id=doc_id,
                taxonomy_type=taxonomy_type,
                tag_name=tag_name,
                context_ref=ctx_ref,
                period_start=ctx.period_start,
                period_end=ctx.period_end,
                value_raw=raw_val,
                unit_ref=unit_measure,
                raw_scale=scale_attr,
                decimals=decimals,
            )
        )

        # Branch 0: Embedded SEBI Integrated Filing Reg-23(9) RPT rows (`RelatedPartyTransactionAxis`)
        rpt_dim_keys = [k for k in ctx.dimensions if "relatedparty" in k.lower()]
        if rpt_dim_keys:
            row_key = ctx.dimensions[rpt_dim_keys[0]]
            tlow_rpt = tag_name.lower()
            if ctx.period_end and (rpt_latest_end is None or ctx.period_end > rpt_latest_end):
                rpt_latest_end = ctx.period_end
            if (
                "nameofcounterparty" in tlow_rpt
                or "nameofthecounterparty" in tlow_rpt
                or "counterpartyname" in tlow_rpt
            ):
                rpt_buckets[row_key]["counterparty_name"] = raw_val
            elif "relationshipofthecounterparty" in tlow_rpt or "relationshipofcounterparty" in tlow_rpt or "relationshiptype" in tlow_rpt:
                rpt_buckets[row_key]["relationship_raw"] = raw_val
            elif "typeofrelatedpartytransaction" in tlow_rpt or "transactiontype" in tlow_rpt or "natureoftransaction" in tlow_rpt:
                prev_tx = str(rpt_buckets[row_key].get("tx_raw", ""))
                rpt_buckets[row_key]["tx_raw"] = f"{raw_val} {prev_tx}".strip()
            elif "detailsofotherrelatedpartytransaction" in tlow_rpt:
                prev_tx = str(rpt_buckets[row_key].get("tx_raw", ""))
                rpt_buckets[row_key]["tx_raw"] = f"{prev_tx} {raw_val}".strip()
            elif (
                "amountofrelatedpartytransactionduringthereportingperiod" in tlow_rpt
                or "valueoftransactionduringthereportingperiod" in tlow_rpt
                or "valueofrpt" in tlow_rpt
                or "transactionvalue" in tlow_rpt
            ):
                num_rpt = _parse_decimal(raw_val)
                if num_rpt is not None:
                    rpt_buckets[row_key]["value_cr"] = normalize_monetary_to_crore(
                        num_rpt, unit_ref=unit_measure, scale_attr=scale_attr
                    )
            elif "closingbalance" in tlow_rpt or (
                tlow_rpt == "amountofrelatedpartytransaction" and ctx.is_instant
            ):
                num_rpt = _parse_decimal(raw_val)
                if num_rpt is not None:
                    prev_dt = rpt_buckets[row_key].get("closing_dt")
                    if not isinstance(prev_dt, date) or ctx.period_end >= prev_dt:
                        rpt_buckets[row_key]["closing_dt"] = ctx.period_end
                        rpt_buckets[row_key]["closing_cr"] = normalize_monetary_to_crore(
                            num_rpt, unit_ref=unit_measure, scale_attr=scale_attr
                        )
            continue

        period_info = ctx_period.get(ctx_ref)
        if period_info is None:
            continue
        period_label, period_type, period_months = period_info

        num = _parse_decimal(raw_val)
        if num is None:
            continue

        # Branch A: Dimensional Segment context (`SegmentAxis` / `ReportableSegmentsAxis` / `SegmentRevenueAxis`)
        seg_dim_keys = [k for k in ctx.dimensions if "segment" in k.lower()]
        if seg_dim_keys and tag_name in _SEGMENT_TAGS and period_type in ("annual", "quarterly"):
            member_val = ctx.dimensions[seg_dim_keys[0]]
            seg_name = seg_desc_by_ctx.get(ctx_ref) or seg_desc_by_member.get(member_val) or member_val
            col = _SEGMENT_TAGS[tag_name]
            val_cr = normalize_monetary_to_crore(num, unit_ref=unit_measure, scale_attr=scale_attr)
            seg_acc[(period_label, period_type, seg_name)][col] = val_cr
            continue

        # Branch A2: Dimensional Schedule III Balance Sheet breakdown for Ind-AS 116 Lease Liabilities / ROU
        if ctx.dimensions and taxonomy_type in ("c_and_i_indas", "nbfc_indas"):
            desc = dim_desc_by_ctx.get(ctx_ref, "").lower()
            if desc:
                p_key = (period_label, period_type, ctx.period_end, period_months)
                if (
                    tag_name == "OtherNoncurrentFinancialLiabilities"
                    and "lease" in desc
                    and "liabil" in desc
                ):
                    dim_lease_nc[p_key] += normalize_monetary_to_crore(
                        num, unit_ref=unit_measure, scale_attr=scale_attr
                    )
                elif (
                    tag_name == "OtherCurrentFinancialLiabilities"
                    and "lease" in desc
                    and "liabil" in desc
                ):
                    dim_lease_cur[p_key] += normalize_monetary_to_crore(
                        num, unit_ref=unit_measure, scale_attr=scale_attr
                    )
                elif tag_name == "OtherNoncurrentAssets" and (
                    "right of use" in desc or "right-of-use" in desc or "rou" in desc
                ):
                    dim_rou_assets[p_key] += normalize_monetary_to_crore(
                        num, unit_ref=unit_measure, scale_attr=scale_attr
                    )
            continue

        # Branch B: Primary non-dimensional financial statement fact
        if ctx.dimensions:
            continue
        mapped = tag_map.get(tag_name)
        if mapped is None:
            continue
        stmt, line_item, unit = mapped

        if unit == "inr_crore":
            canonical_val = normalize_monetary_to_crore(
                num, unit_ref=unit_measure, scale_attr=scale_attr
            )
        elif unit == "shares_crore":
            canonical_val = normalize_shares_to_crore(num, unit_ref=unit_measure)
        elif unit == "pct":
            canonical_val = normalize_percentage(
                num, unit_ref=unit_measure, scale_mode=pct_scale_mode
            )
        else:
            canonical_val = num.quantize(Decimal("0.0001"))
            # IRDAI solvency ratio is legally >= 1.50x; some SEBI XBRL filings (`IFGI` & `SBILIFE`)
            # serialize it as a percentage-scaled decimal (`0.0267` for `2.67x`, `0.019` for `1.90x`).
            if line_item == "solvency_ratio" and Decimal(0) < canonical_val < Decimal("0.20"):
                canonical_val = (canonical_val * Decimal(100)).quantize(Decimal("0.0001"))

        share_basis_dt = ctx.period_end if unit == "inr_per_share" else None
        key = (period_label, period_type, stmt, line_item)
        tag_prio = 2 if tag_name in _HIGH_PRIORITY_TAGS else 1
        if key not in fin_map or tag_prio > fin_tag_prio.get(key, 0):
            fin_map[key] = FinancialRecord(
                company_id=company_id,
                period=period_label,
                period_type=period_type,
                period_end=ctx.period_end,
                period_months=period_months,
                basis=basis,
                statement=stmt,
                line_item=line_item,
                value_inr_crore=canonical_val,
                unit=unit,
                accounting_standard=acct_std,
                share_basis_date=share_basis_dt,
                source_doc_id=doc_id,
                available_from=available_from,
            )
            fin_tag_prio[key] = tag_prio

    # Promote dimensional Schedule III Ind-AS 116 Lease Liabilities / ROU assets when top-level tags absent
    for (p_lbl, p_type, p_end, p_months), val_cr in dim_lease_nc.items():
        k = (p_lbl, p_type, "bs", "lease_liabilities_noncurrent")
        if k not in fin_map:
            fin_map[k] = FinancialRecord(
                company_id=company_id,
                period=p_lbl,
                period_type=p_type,
                period_end=p_end,
                period_months=p_months,
                basis=basis,
                statement="bs",
                line_item="lease_liabilities_noncurrent",
                value_inr_crore=val_cr.quantize(Decimal("0.0001")),
                unit="inr_crore",
                accounting_standard=acct_std,
                source_doc_id=doc_id,
                available_from=available_from,
            )
    for (p_lbl, p_type, p_end, p_months), val_cr in dim_lease_cur.items():
        k = (p_lbl, p_type, "bs", "lease_liabilities_current")
        if k not in fin_map:
            fin_map[k] = FinancialRecord(
                company_id=company_id,
                period=p_lbl,
                period_type=p_type,
                period_end=p_end,
                period_months=p_months,
                basis=basis,
                statement="bs",
                line_item="lease_liabilities_current",
                value_inr_crore=val_cr.quantize(Decimal("0.0001")),
                unit="inr_crore",
                accounting_standard=acct_std,
                source_doc_id=doc_id,
                available_from=available_from,
            )
    for (p_lbl, p_type, p_end, p_months), val_cr in dim_rou_assets.items():
        k = (p_lbl, p_type, "bs", "rou_assets")
        if k not in fin_map:
            fin_map[k] = FinancialRecord(
                company_id=company_id,
                period=p_lbl,
                period_type=p_type,
                period_end=p_end,
                period_months=p_months,
                basis=basis,
                statement="bs",
                line_item="rou_assets",
                value_inr_crore=val_cr.quantize(Decimal("0.0001")),
                unit="inr_crore",
                accounting_standard=acct_std,
                source_doc_id=doc_id,
                available_from=available_from,
            )

    # Post-mapping derived canonical line items per period (deterministic & lossless):
    # - All taxonomies: `capex` consolidated from `capex_ppe + capex_intangibles` when absent
    # - `bank_igaap`: `nii`, `attributable_net_worth`, `tier1_crar_pct` (`cet1 + at1`)
    # - `nbfc_indas`: `nii` (`interest_income - finance_costs`), `total_borrowings`
    # - `c_and_i_indas`: `total_debt_incl_leases`, `lease_liabilities`, `reported_ebitda`,
    #   `operating_ebit`, `attributable_pat` fallback, and NCI-proportioned `adjusted_attributable_pat`.
    by_period_recs: dict[
        tuple[str, Literal["annual", "quarterly", "half_yearly"]], dict[str, FinancialRecord]
    ] = defaultdict(dict)
    for rec in fin_map.values():
        by_period_recs[(rec.period, rec.period_type)][rec.line_item] = rec

    # Detect whether this filing includes a Balance Sheet with zero minority interest (100%-owned group)
    filing_has_bs_nw = any(
        "attributable_net_worth" in m
        or ("paid_up_equity_capital" in m and "reserves_and_surplus" in m)
        for m in by_period_recs.values()
    )
    filing_has_nonzero_bs_mi = any(
        "minority_interest" in m and m["minority_interest"].value_inr_crore != Decimal(0)
        for m in by_period_recs.values()
    )
    filing_zero_bs_nci = filing_has_bs_nw and not filing_has_nonzero_bs_mi

    derived_records: list[FinancialRecord] = []
    for (p_lbl, p_type), p_map in by_period_recs.items():
        sample = next(iter(p_map.values()))

        def _make_derived(
            stmt: StatementType,
            item: str,
            val: Decimal,
            unit: UnitType = "inr_crore",
            _sample: FinancialRecord = sample,
            _p_lbl: str = p_lbl,
            _p_type: Literal["annual", "quarterly", "half_yearly"] = p_type,
        ) -> FinancialRecord:
            return FinancialRecord(
                company_id=company_id,
                period=_p_lbl,
                period_type=_p_type,
                period_end=_sample.period_end,
                period_months=_sample.period_months,
                basis=basis,
                statement=stmt,
                line_item=item,
                value_inr_crore=val.quantize(Decimal("0.0001")),
                unit=unit,
                accounting_standard=acct_std,
                source_doc_id=doc_id,
                available_from=available_from,
            )

        # Combine PPE + Intangibles CapEx from SEBI Integrated Filing investing cash flows
        if "capex" not in p_map and ("capex_ppe" in p_map or "capex_intangibles" in p_map):
            ppe_v = abs(p_map["capex_ppe"].value_inr_crore) if "capex_ppe" in p_map else Decimal(0)
            int_v = (
                abs(p_map["capex_intangibles"].value_inr_crore)
                if "capex_intangibles" in p_map
                else Decimal(0)
            )
            derived_records.append(_make_derived("cf", "capex", -(ppe_v + int_v)))

        if (
            taxonomy_type == "insurer_irdai_indas117"
            and "paid_up_equity_capital" in p_map
            and "reserves_and_surplus" in p_map
            and "attributable_net_worth" not in p_map
        ):
            nw = (
                p_map["paid_up_equity_capital"].value_inr_crore
                + p_map["reserves_and_surplus"].value_inr_crore
            )
            derived_records.append(_make_derived("bs", "attributable_net_worth", nw))

        if taxonomy_type == "bank_igaap":
            if "pat" in p_map and "attributable_pat" not in p_map:
                mi_rec = p_map.get("minority_pat") or p_map.get("minority_interest_pat")
                if basis == "standalone" or mi_rec is not None or filing_zero_bs_nci:
                    mi_pat = (
                        mi_rec.value_inr_crore
                        if mi_rec is not None and basis == "consolidated"
                        else Decimal(0)
                    )
                    derived_bank_pat = _make_derived(
                        "pl", "attributable_pat", p_map["pat"].value_inr_crore - mi_pat
                    )
                    derived_records.append(derived_bank_pat)
                    p_map["attributable_pat"] = derived_bank_pat
            if "interest_earned" in p_map and "interest_expended" in p_map and "nii" not in p_map:
                nii = (
                    p_map["interest_earned"].value_inr_crore
                    - p_map["interest_expended"].value_inr_crore
                )
                derived_records.append(_make_derived("pl", "nii", nii))
            if (
                "paid_up_equity_capital" in p_map
                and "reserves_and_surplus" in p_map
                and "attributable_net_worth" not in p_map
            ):
                nw = (
                    p_map["paid_up_equity_capital"].value_inr_crore
                    + p_map["reserves_and_surplus"].value_inr_crore
                )
                derived_records.append(_make_derived("bs", "attributable_net_worth", nw))
            if "cet1_ratio_pct" in p_map and "tier1_crar_pct" not in p_map:
                at1 = (
                    p_map["at1_ratio_pct"].value_inr_crore
                    if "at1_ratio_pct" in p_map
                    else Decimal(0)
                )
                derived_records.append(
                    _make_derived(
                        "kpi",
                        "tier1_crar_pct",
                        p_map["cet1_ratio_pct"].value_inr_crore + at1,
                        unit="pct",
                    )
                )

        if taxonomy_type == "nbfc_indas":
            if "interest_income" in p_map and "finance_costs" in p_map and "nii" not in p_map:
                derived_records.append(
                    _make_derived(
                        "pl",
                        "nii",
                        p_map["interest_income"].value_inr_crore
                        - p_map["finance_costs"].value_inr_crore,
                    )
                )
            if (
                "total_borrowings" not in p_map
                and any(
                    k in p_map
                    for k in ("debt_securities", "other_borrowings", "subordinated_liabilities")
                )
            ):
                tot_b = sum(
                    (
                        p_map[k].value_inr_crore
                        for k in ("debt_securities", "other_borrowings", "subordinated_liabilities")
                        if k in p_map
                    ),
                    Decimal(0),
                )
                derived_records.append(_make_derived("bs", "total_borrowings", tot_b))

        if taxonomy_type in ("c_and_i_indas", "nbfc_indas"):
            # Derive attributable_net_worth from Share Capital + Other Equity/Reserves when
            # `EquityAttributableToOwnersOfParent` is absent (common in FY22 C&I and FY22-24 NBFC XBRLs).
            if "attributable_net_worth" not in p_map:
                if "paid_up_equity_capital" in p_map and "reserves_and_surplus" in p_map:
                    nw = (
                        p_map["paid_up_equity_capital"].value_inr_crore
                        + p_map["reserves_and_surplus"].value_inr_crore
                    )
                    derived_records.append(_make_derived("bs", "attributable_net_worth", nw))
                elif "total_equity" in p_map:
                    mi_eq = (
                        p_map["minority_interest"].value_inr_crore
                        if "minority_interest" in p_map
                        else Decimal(0)
                    )
                    if basis == "standalone" or "minority_interest" in p_map:
                        derived_records.append(
                            _make_derived(
                                "bs",
                                "attributable_net_worth",
                                p_map["total_equity"].value_inr_crore - mi_eq,
                            )
                        )

            # Standalone filings report only `pat` (no NCI split) -> mirror to `attributable_pat`.
            # On consolidated filings, NEVER copy raw pre-NCI `pat` blindly; derive when:
            #  (a) `minority_pat` is present (`pat - minority_pat`),
            #  (b) `nci_total_ci == 0` (explicitly disclosed zero NCI in total comprehensive income), or
            #  (c) BS is present (`attributable_net_worth` in `p_map`) with zero/absent BS `minority_interest`
            #      and no non-zero `nci_total_ci` (100%-owned group such as JIOFIN IFNBFC).
            # Update `p_map["attributable_pat"]` so `adjusted_attributable_pat` sees it immediately.
            if "pat" in p_map and "attributable_pat" not in p_map:
                derived_attr_pat: FinancialRecord | None = None
                if basis == "standalone":
                    derived_attr_pat = _make_derived(
                        "pl", "attributable_pat", p_map["pat"].value_inr_crore
                    )
                elif "minority_pat" in p_map:
                    derived_attr_pat = _make_derived(
                        "pl",
                        "attributable_pat",
                        p_map["pat"].value_inr_crore - p_map["minority_pat"].value_inr_crore,
                    )
                elif (
                    "nci_total_ci" in p_map
                    and p_map["nci_total_ci"].value_inr_crore == Decimal(0)
                ) or (
                    "nci_total_ci" not in p_map
                    and filing_zero_bs_nci
                ):
                    derived_attr_pat = _make_derived(
                        "pl", "attributable_pat", p_map["pat"].value_inr_crore
                    )
                if derived_attr_pat is not None:
                    derived_records.append(derived_attr_pat)
                    p_map["attributable_pat"] = derived_attr_pat

            # Adjusted Attributable PAT (ex-tax-effected exceptional items, NCI-proportioned on consolidated)
            attr_pat_rec = (
                p_map.get("attributable_pat")
                if basis == "consolidated"
                else (p_map.get("attributable_pat") or p_map.get("pat"))
            )
            if attr_pat_rec is not None and "adjusted_attributable_pat" not in p_map:
                exc = (
                    p_map["exceptional_items"].value_inr_crore
                    if "exceptional_items" in p_map
                    else Decimal(0)
                )
                eff_tax = Decimal("0.2517")  # Indian Sec 115BAA baseline if PBT <= 0
                if "pbt" in p_map and "tax_expense" in p_map and p_map["pbt"].value_inr_crore > 0:
                    raw_etr = p_map["tax_expense"].value_inr_crore / p_map["pbt"].value_inr_crore
                    # Clamp extreme effective tax rates to [0%, 40%] so one-off tax credits
                    # or deferred-tax spikes do not distort tax-effected exceptionals.
                    eff_tax = min(max(raw_etr, Decimal(0)), Decimal("0.40"))
                # Non-deductible impairment guard ([MED-04]): when exceptional items are negative
                # (e.g. goodwill/asset impairments) and ETR > Sec 115BAA 25.17%, cap tax shield at 25.17%.
                exc_tax = min(eff_tax, Decimal("0.2517")) if exc < 0 else eff_tax
                owner_share = Decimal(1)
                if (
                    basis == "consolidated"
                    and "pat" in p_map
                    and "attributable_pat" in p_map
                    and p_map["pat"].value_inr_crore > 0
                    and p_map["attributable_pat"].value_inr_crore > 0
                ):
                    raw_share = (
                        p_map["attributable_pat"].value_inr_crore / p_map["pat"].value_inr_crore
                    )
                    owner_share = min(max(raw_share, Decimal(0)), Decimal(1))
                adj_pat = attr_pat_rec.value_inr_crore - (
                    exc * owner_share * (Decimal(1) - exc_tax)
                )
                derived_records.append(_make_derived("pl", "adjusted_attributable_pat", adj_pat))

        if taxonomy_type == "c_and_i_indas":
            # Operating EBIT (ex-Other Income!) & Reported EBITDA = Operating EBIT + D&A
            if {"revenue_from_ops", "total_expenses", "finance_costs", "depreciation"}.issubset(
                p_map
            ):
                op_exp = (
                    p_map["total_expenses"].value_inr_crore
                    - p_map["finance_costs"].value_inr_crore
                    - p_map["depreciation"].value_inr_crore
                )
                ebitda = p_map["revenue_from_ops"].value_inr_crore - op_exp
                ebit = ebitda - p_map["depreciation"].value_inr_crore
                if "reported_ebitda" not in p_map:
                    derived_records.append(_make_derived("pl", "reported_ebitda", ebitda))
                if "operating_ebit" not in p_map:
                    derived_records.append(_make_derived("pl", "operating_ebit", ebit))

            # Lease liabilities & Debt aggregates (for Ind-AS 116 pairing)
            has_leases = (
                "lease_liabilities_noncurrent" in p_map or "lease_liabilities_current" in p_map
            )
            ll_val = (
                p_map["lease_liabilities_noncurrent"].value_inr_crore
                if "lease_liabilities_noncurrent" in p_map
                else Decimal(0)
            ) + (
                p_map["lease_liabilities_current"].value_inr_crore
                if "lease_liabilities_current" in p_map
                else Decimal(0)
            )
            if has_leases:
                derived_records.append(_make_derived("bs", "lease_liabilities", ll_val))
            if "long_term_borrowings" in p_map or "short_term_borrowings" in p_map or has_leases:
                fin_debt = (
                    p_map["long_term_borrowings"].value_inr_crore
                    if "long_term_borrowings" in p_map
                    else Decimal(0)
                ) + (
                    p_map["short_term_borrowings"].value_inr_crore
                    if "short_term_borrowings" in p_map
                    else Decimal(0)
                )
                derived_records.append(_make_derived("bs", "financial_debt_ex_leases", fin_debt))
                derived_records.append(
                    _make_derived("bs", "total_debt_incl_leases", fin_debt + ll_val)
                )

    all_financials = list(fin_map.values()) + derived_records

    segments = [
        SegmentRecord(
            company_id=company_id,
            period=p_lbl,
            period_type=p_type,  # type: ignore[arg-type]
            basis=basis,
            segment_name=seg_name,
            revenue_inr_crore=vals.get("revenue_inr_crore"),
            ebit_inr_crore=vals.get("ebit_inr_crore"),
            assets_inr_crore=vals.get("assets_inr_crore"),
            liabilities_inr_crore=vals.get("liabilities_inr_crore"),
            source_doc_id=doc_id,
            available_from=available_from,
        )
        for (p_lbl, p_type, seg_name), vals in sorted(seg_acc.items())
    ]

    # Build embedded RPT records from SEBI Integrated Filing `RelatedPartyTransactionAxis`
    embedded_rpts: list[RptRecord] = []
    if rpt_buckets:
        hy_end = rpt_latest_end or available_from
        if fy_end_month == 3:
            hy_fy = hy_end.year + 1 if hy_end.month >= 4 else hy_end.year
            hy_num = 1 if hy_end.month in (8, 9, 10) else 2
        else:
            hy_fy = hy_end.year
            hy_num = 1 if hy_end.month <= 6 else 2
        hy_label = f"H{hy_num}FY{hy_fy % 100:02d}"
        for bucket in rpt_buckets.values():
            cp = bucket.get("counterparty_name")
            val_cr = bucket.get("value_cr")
            if not isinstance(cp, str) or not isinstance(val_cr, Decimal):
                continue
            rel = _classify_rpt_relationship(str(bucket.get("relationship_raw", "")))
            cat = _classify_rpt_category(str(bucket.get("tx_raw", "")))
            closing = bucket.get("closing_cr")
            embedded_rpts.append(
                RptRecord(
                    company_id=company_id,
                    half_year_period=hy_label,
                    counterparty_name=cp,
                    relationship_type=rel,
                    tx_category=cat,
                    value_inr_crore=val_cr,
                    closing_balance_crore=closing if isinstance(closing, Decimal) else None,
                    source_doc_id=doc_id,
                    available_from=available_from,
                )
            )

    recon = reconcile_reg33_bundle(taxonomy_type, all_financials)
    return Reg33Bundle(
        document=doc,
        raw_facts=raw_facts,
        financials=all_financials,
        segments=segments,
        rpts=embedded_rpts,
        audit_events=audit_events,
        reconciliation=recon,
    )


# =====================================================================
# 6. REG-23(9) HALF-YEARLY RPT XBRL PARSER
# =====================================================================


def _classify_rpt_relationship(
    raw: str,
) -> Literal["promoter", "subsidiary", "associate_jv", "kmp", "other_group"]:
    """Map free-text SEBI Reg-23(9) counterparty relationship descriptions to canonical buckets.

    Example:
        >>> _classify_rpt_relationship("Wholly Owned Subsidiary")
        'subsidiary'
    """
    low = raw.lower()
    if "promoter" in low or "holding" in low or "parent" in low:
        return "promoter"
    if "subsidiar" in low:
        return "subsidiary"
    if "associate" in low or "joint venture" in low or "jv" in low:
        return "associate_jv"
    if "kmp" in low or "key management" in low or "director" in low or "relative" in low:
        return "kmp"
    return "other_group"


def _classify_rpt_category(
    raw: str,
) -> Literal["loan_given", "guarantee_given", "royalty", "sale_purchase", "investment", "other"]:
    """Map free-text SEBI Reg-23(9) transaction nature strings to canonical RPT categories.

    Example:
        >>> _classify_rpt_category("Royalty and technical know-how fee")
        'royalty'
    """
    low = raw.lower()
    if "loan" in low or "inter-corporate deposit" in low or "icd" in low or "advance" in low:
        return "loan_given"
    if "guarantee" in low or "collateral" in low or "comfort letter" in low:
        return "guarantee_given"
    if "royalt" in low or "brand" in low or "technical know" in low or "trademark" in low:
        return "royalty"
    if "sale" in low or "purchase" in low or "service" in low or "goods" in low:
        return "sale_purchase"
    if "invest" in low or "equity" in low or "subscription" in low:
        return "investment"
    return "other"


def parse_reg23_9_rpt_xbrl(
    xml_bytes: bytes,
    *,
    company_id: str,
    available_from: date,
    half_year_period: str | None = None,
    source_url: str | None = None,
) -> Reg239Bundle:
    """
    Parse a SEBI Reg-23(9) Half-Yearly Related Party Transactions XBRL filing (`in-capmkt`).

    Groups facts sharing the same RPT row dimensional member (e.g. `DetailsOfRelatedPartyTransactionsAxis`
    member `RPT1`, `RPT2`, ...) into normalized `RptRecord` rows in ₹ Crores.

    Example:
        >>> bundle = parse_reg23_9_rpt_xbrl(
        ...     xml_bytes, company_id="HINDUNILVR", available_from=date(2025, 11, 14)
        ... )
        >>> len(bundle.transactions) >= 0
        True
    """
    root = _parse_xml_bytes(xml_bytes)
    contexts = _parse_contexts(root)
    units = _parse_units(root)
    content_hash = hashlib.sha256(xml_bytes).hexdigest()[:24]

    # Infer half-year label from context dates if not explicitly provided
    inferred_hy = half_year_period
    if not inferred_hy:
        for ctx in contexts.values():
            labeled = label_indian_fiscal_period(ctx.period_start, ctx.period_end)
            if labeled and labeled[1] == "half_yearly":
                inferred_hy = labeled[0]
                break
    inferred_hy = inferred_hy or f"H2FY{available_from.year % 100:02d}"

    doc_id = f"xbrl:reg23_9:{company_id}:{inferred_hy}:{content_hash[:8]}"
    doc = DocumentRecord(
        doc_id=doc_id,
        company_id=company_id,
        source_name="nse",
        doc_type="xbrl_reg23_9",
        title=f"{company_id} SEBI Reg 23(9) RPT ({inferred_hy})",
        period=inferred_hy,
        url=source_url,
        published_on=available_from,
        hash=content_hash,
    )

    raw_facts: list[RawXbrlFact] = []
    # Group row fields by dimensional member value (e.g. `RPT1Member`) or fallback context_ref
    row_buckets: dict[str, dict[str, str | Decimal]] = defaultdict(dict)

    for el in root.iter():
        ctx_ref = el.get("contextRef")
        if not ctx_ref or ctx_ref not in contexts:
            continue
        raw_val = (el.text or "").strip()
        if not raw_val:
            continue
        ctx = contexts[ctx_ref]
        tag_name = _local_name(el.tag)
        unit_ref = el.get("unitRef")
        unit_measure = units.get(unit_ref, unit_ref) if unit_ref else None
        scale_attr = el.get("scale")

        raw_facts.append(
            RawXbrlFact(
                doc_id=doc_id,
                taxonomy_type="reg23_9_rpt",
                tag_name=tag_name,
                context_ref=ctx_ref,
                period_start=ctx.period_start,
                period_end=ctx.period_end,
                value_raw=raw_val,
                unit_ref=unit_measure,
                raw_scale=scale_attr,
                decimals=el.get("decimals"),
            )
        )

        # Row key: prefer dimensional member (so duration + instant closing-balance facts merge!)
        row_key = next(iter(ctx.dimensions.values()), ctx_ref)
        tlow = tag_name.lower()

        if "nameofcounterparty" in tlow or "counterpartyname" in tlow:
            row_buckets[row_key]["counterparty_name"] = raw_val
        elif (
            "relationshipofthecounterparty" in tlow
            or "relationshipofcounterparty" in tlow
            or "relationshiptype" in tlow
        ):
            row_buckets[row_key]["relationship_raw"] = raw_val
        elif (
            "typeofrelatedpartytransaction" in tlow
            or "transactiontype" in tlow
            or "natureoftransaction" in tlow
        ):
            prev_tx = str(row_buckets[row_key].get("tx_raw", ""))
            row_buckets[row_key]["tx_raw"] = f"{raw_val} {prev_tx}".strip()
        elif "detailsofotherrelatedpartytransaction" in tlow:
            prev_tx = str(row_buckets[row_key].get("tx_raw", ""))
            row_buckets[row_key]["tx_raw"] = f"{prev_tx} {raw_val}".strip()
        elif (
            "amountofrelatedpartytransactionduringthereportingperiod" in tlow
            or "valueoftransactionduringthereportingperiod" in tlow
            or "valueofrpt" in tlow
            or "transactionvalue" in tlow
        ):
            num = _parse_decimal(raw_val)
            if num is not None:
                row_buckets[row_key]["value_cr"] = normalize_monetary_to_crore(
                    num, unit_ref=unit_measure, scale_attr=scale_attr
                )
        elif "closingbalance" in tlow or (
            tlow == "amountofrelatedpartytransaction" and ctx.is_instant
        ):
            num = _parse_decimal(raw_val)
            if num is not None:
                row_buckets[row_key]["closing_cr"] = normalize_monetary_to_crore(
                    num, unit_ref=unit_measure, scale_attr=scale_attr
                )

    txs: list[RptRecord] = []
    for bucket in row_buckets.values():
        cp = bucket.get("counterparty_name")
        val_cr = bucket.get("value_cr")
        if not isinstance(cp, str) or not isinstance(val_cr, Decimal):
            continue
        rel = _classify_rpt_relationship(str(bucket.get("relationship_raw", "")))
        cat = _classify_rpt_category(str(bucket.get("tx_raw", "")))
        closing = bucket.get("closing_cr")
        txs.append(
            RptRecord(
                company_id=company_id,
                half_year_period=inferred_hy,
                counterparty_name=cp,
                relationship_type=rel,
                tx_category=cat,
                value_inr_crore=val_cr,
                closing_balance_crore=closing if isinstance(closing, Decimal) else None,
                source_doc_id=doc_id,
                available_from=available_from,
            )
        )

    return Reg239Bundle(document=doc, raw_facts=raw_facts, transactions=txs)


# =====================================================================
# 7. REG-31 QUARTERLY SHAREHOLDING PATTERN (SHP) XBRL PARSER
# =====================================================================


def parse_reg31_shp_xbrl(
    xml_bytes: bytes,
    *,
    company_id: str,
    available_from: date,
    quarter: str | None = None,
    source_url: str | None = None,
    fy_end_month: int = 3,
) -> Reg31Bundle:
    """
    Parse a SEBI LODR Reg-31 Shareholding Pattern XBRL filing (`in-bse-shp` / `in-capmkt`).

    Extracts:
    - `ShareholdingRecord`: `promoter_pct`, `pledged_pct` (strictly **% of promoter holding
      encumbered**, matching SEBI Reg-31 Table I column XIII(b)), `fii_pct`, `dii_pct`, `public_pct`.
    - `SharesOutstandingRecord`: total issued equity shares in Crores (`shares_crore`) as of
      quarter end for dynamic point-in-time Market Cap computation.

    Example:
        >>> bundle = parse_reg31_shp_xbrl(
        ...     xml_bytes, company_id="INFY", available_from=date(2026, 1, 18)
        ... )
        >>> bundle.shares_outstanding.issued_shares_crore > 0
        True
    """
    root = _parse_xml_bytes(xml_bytes)
    contexts = _parse_contexts(root)
    units = _parse_units(root)
    content_hash = hashlib.sha256(xml_bytes).hexdigest()[:24]

    # Quarter-end date from latest instant context
    quarter_end = max((c.period_end for c in contexts.values()), default=available_from)
    inferred_q = quarter
    if not inferred_q:
        if fy_end_month == 3:
            fy_year = quarter_end.year + 1 if quarter_end.month >= 4 else quarter_end.year
            q_num = (
                1
                if quarter_end.month in (4, 5, 6)
                else (
                    2
                    if quarter_end.month in (7, 8, 9)
                    else (3 if quarter_end.month in (10, 11, 12) else 4)
                )
            )
        else:
            fy_year = quarter_end.year
            q_num = (
                1
                if quarter_end.month in (1, 2, 3)
                else (
                    2
                    if quarter_end.month in (4, 5, 6)
                    else (3 if quarter_end.month in (7, 8, 9) else 4)
                )
            )
        inferred_q = f"Q{q_num}FY{fy_year % 100:02d}"

    doc_id = f"xbrl:reg31:{company_id}:{inferred_q}:{content_hash[:8]}"
    doc = DocumentRecord(
        doc_id=doc_id,
        company_id=company_id,
        source_name="nse",
        doc_type="xbrl_reg31",
        title=f"{company_id} SEBI Reg 31 Shareholding ({inferred_q})",
        period=inferred_q,
        url=source_url,
        published_on=available_from,
        hash=content_hash,
    )

    raw_facts: list[RawXbrlFact] = []
    # Pre-scan SHP percentage tags at the filing level to detect 0..1 vs 0..100 scale
    shp_pct_probe: list[Decimal] = []
    for el in root.iter():
        if not el.get("contextRef"):
            continue
        tl = _local_name(el.tag).lower()
        if "percentage" in tl or "pct" in tl:
            np_val = _parse_decimal(el.text)
            if np_val is not None:
                shp_pct_probe.append(np_val)
    shp_pct_scale_mode = _infer_pct_scale_mode(shp_pct_probe)

    promoter_pct: Decimal | None = None
    pledged_pct: Decimal | None = None
    fii_pct: Decimal | None = None
    dii_pct: Decimal | None = None
    public_pct: Decimal | None = None
    total_shares_cr: Decimal | None = None
    promoter_shares_cr: Decimal | None = None
    pledged_shares_cr: Decimal | None = None

    for el in root.iter():
        ctx_ref = el.get("contextRef")
        if not ctx_ref or ctx_ref not in contexts:
            continue
        raw_val = (el.text or "").strip()
        if not raw_val:
            continue

        ctx = contexts[ctx_ref]
        tag_name = _local_name(el.tag)
        unit_ref = el.get("unitRef")
        unit_measure = units.get(unit_ref, unit_ref) if unit_ref else None

        raw_facts.append(
            RawXbrlFact(
                doc_id=doc_id,
                taxonomy_type="reg31_shp",
                tag_name=tag_name,
                context_ref=ctx_ref,
                period_start=ctx.period_start,
                period_end=ctx.period_end,
                value_raw=raw_val,
                unit_ref=unit_measure,
                raw_scale=el.get("scale"),
                decimals=el.get("decimals"),
            )
        )

        num = _parse_decimal(raw_val)
        if num is None:
            continue

        # Identify exact top-level Table I shareholder category members (matching both
        # `in-bse-shp` 2025/2026 SHP V1.2 and legacy SHP XMLs without double-counting
        # sub-categories such as MutualFunds inside InstitutionsDomestic).
        dims_lower = {v.lower() for v in ctx.dimensions.values()}
        tlow = tag_name.lower()

        is_total = bool(dims_lower & {"shareholdingpatternmember", "shareholdingpatterntotal"}) or (
            not ctx.dimensions and "total" in tlow and "numberofshares" in tlow
        )
        is_promoter = bool(
            dims_lower
            & {
                "shareholdingofpromoterandpromotergroupmember",
                "promoterandpromotergroup",
                "promoterandpromotergroupmember",
            }
        )
        is_public = bool(dims_lower & {"publicshareholdingmember", "publicshareholding"})
        is_fii = bool(
            dims_lower
            & {
                "institutionsforeignmember",
                "foreignportfolioinvestors",
                "foreignportfolioinvestorsmember",
                "foreigninstitutionalinvestors",
            }
        )
        is_dii = bool(
            dims_lower
            & {
                "institutionsdomesticmember",
                "domesticinstitutionalinvestors",
                "domesticinstitutionalinvestorsmember",
            }
        )

        # 1. Total issued shares (`shares_outstanding`)
        if (
            is_total
            and (tlow in {"numberofshares", "totalnumberofshares"} or "numberoffullypaidup" in tlow)
            and "pledged" not in tlow
            and "encumbered" not in tlow
        ):
            total_shares_cr = normalize_shares_to_crore(num, unit_ref=unit_measure)

        # 2. Promoter shares & pledged shares (fallback to compute exact % of promoter holding)
        if is_promoter and ("pledged" in tlow or "encumbered" in tlow):
            if "percentage" in tlow or "pct" in tlow:
                pledged_pct = normalize_percentage(
                    num, unit_ref=unit_measure, scale_mode=shp_pct_scale_mode
                )
            elif "numberofshares" in tlow or "shares" in tlow:
                pledged_shares_cr = normalize_shares_to_crore(num, unit_ref=unit_measure)
        elif is_promoter:
            if tlow == "shareholdingasapercentageoftotalnumberofshares":
                promoter_pct = normalize_percentage(
                    num, unit_ref=unit_measure, scale_mode=shp_pct_scale_mode
                )
            elif tlow == "numberofshares":
                promoter_shares_cr = normalize_shares_to_crore(num, unit_ref=unit_measure)
        elif is_fii and tlow == "shareholdingasapercentageoftotalnumberofshares":
            fii_pct = normalize_percentage(
                num, unit_ref=unit_measure, scale_mode=shp_pct_scale_mode
            )
        elif is_dii and tlow == "shareholdingasapercentageoftotalnumberofshares":
            dii_pct = normalize_percentage(
                num, unit_ref=unit_measure, scale_mode=shp_pct_scale_mode
            )
        elif is_public and tlow == "shareholdingasapercentageoftotalnumberofshares":
            public_pct = normalize_percentage(
                num, unit_ref=unit_measure, scale_mode=shp_pct_scale_mode
            )

    # For 100% institutionally owned / professionally managed companies (e.g. HDFCBANK, ITC, LT),
    # SEBI Reg-31 filings omit promoter rows when public shareholding is 100%; record explicit 0.0%.
    if promoter_pct is None and public_pct is not None and public_pct >= Decimal("99.99"):
        promoter_pct = Decimal("0.0000")
        if pledged_pct is None:
            pledged_pct = Decimal("0.0000")

    # Compute pledged % of promoter holding from share counts if not directly tagged
    if pledged_pct is None and promoter_shares_cr and promoter_shares_cr > 0:
        if pledged_shares_cr is not None:
            pledged_pct = ((pledged_shares_cr / promoter_shares_cr) * Decimal(100)).quantize(
                Decimal("0.0001")
            )
        else:
            # SEBI Reg-31 filings often omit encumbrance tags entirely when zero shares are pledged.
            pledged_pct = Decimal("0.0000")

    shp_rec = (
        ShareholdingRecord(
            company_id=company_id,
            quarter=inferred_q,
            promoter_pct=promoter_pct,
            pledged_pct=pledged_pct,
            fii_pct=fii_pct,
            dii_pct=dii_pct,
            public_pct=public_pct,
            source_doc_id=doc_id,
            available_from=available_from,
        )
        if any(v is not None for v in (promoter_pct, fii_pct, dii_pct, public_pct))
        else None
    )

    shares_rec = (
        SharesOutstandingRecord(
            company_id=company_id,
            as_of_date=quarter_end,
            issued_shares_crore=total_shares_cr,
            source_doc_id=doc_id,
            available_from=available_from,
        )
        if total_shares_cr is not None and total_shares_cr > 0
        else None
    )

    return Reg31Bundle(
        document=doc,
        raw_facts=raw_facts,
        shareholding=shp_rec,
        shares_outstanding=shares_rec,
    )


def detect_xbrl_filing_kind(
    xml_bytes: bytes,
    *,
    _root: etree._Element | None = None,
) -> Literal["xbrl_reg33", "xbrl_reg23_9", "xbrl_reg31"]:
    """Auto-detect whether an NSE/BSE XBRL XML file is Reg-33, Reg-23(9) RPT, or Reg-31 SHP.

    SEBI Integrated Filing (Financials) XMLs embed Reg-23(9) RPT tags alongside primary
    P&L/BS facts (`RevenueFromOperations`, `InterestEarned`, `NetPremiumEarned`); check
    for primary Reg-33 statement tags FIRST so integrated filings always route to
    `parse_reg33_xbrl` (which extracts financials, segments, AND embedded RPTs).

    Example:
        >>> detect_xbrl_filing_kind(b"<xbrli:xbrl><RevenueFromOperations/></xbrli:xbrl>")
        'xbrl_reg33'
    """
    root = _root if _root is not None else _parse_xml_bytes(xml_bytes)
    local_tags = {_local_name(el.tag).lower() for el in root.iter()}
    if any(
        t in local_tags
        for t in (
            "revenuefromoperations",
            "interestearned",
            "netpremiumearned",
            "netpremiumincome",
            "profitbeforetax",
            "profitlossbeforetax",
            "profitlossfromordinaryactivitiesbeforetax",
        )
    ):
        return "xbrl_reg33"
    if any(
        k in t
        for t in local_tags
        for k in ("nameofcounterparty", "relatedpartytransaction", "valueofrpt")
    ):
        return "xbrl_reg23_9"
    if any(
        k in t
        for t in local_tags
        for k in (
            "shareholdingasapercentage",
            "sharespledgedorotherwiseencumbered",
            "shareholdingpattern",
        )
    ):
        return "xbrl_reg31"
    return "xbrl_reg33"


def infer_basis_from_xbrl(
    xml_bytes: bytes,
    default_basis: BasisType = "consolidated",
    *,
    _root: etree._Element | None = None,
) -> BasisType:
    """Detect `consolidated` vs `standalone` from NSE XBRL `NatureOfReportStandaloneConsolidated`.

    Example:
        >>> raw = (
        ...     b"<xbrli:xbrl><NatureOfReportStandaloneConsolidated>"
        ...     b"Standalone</NatureOfReportStandaloneConsolidated></xbrli:xbrl>"
        ... )
        >>> infer_basis_from_xbrl(raw)
        'standalone'
    """
    root = _root if _root is not None else _parse_xml_bytes(xml_bytes)
    for el in root.iter():
        lname = _local_name(el.tag).lower()
        if "standaloneconsolidated" in lname or "natureofreport" in lname:
            txt = (el.text or "").strip().lower()
            if "standalone" in txt:
                return "standalone"
            if "consolidated" in txt:
                return "consolidated"
    return default_basis


def read_xbrl_file(file_path: Path) -> bytes:
    """Read an XBRL XML file as raw bytes for `lxml.etree.fromstring`."""
    return file_path.read_bytes()
