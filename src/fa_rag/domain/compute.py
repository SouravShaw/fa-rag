"""
Deterministic Python Compute Stage, Metric Registry Mapper, and S0 Abstention Gate (Phase 1).

Design invariants (v2.6):
- **LLM never computes arithmetic:** All ratios, Market Cap (`adj_close * adjusted_shares`),
  margins, P/E, P/B, and signed comparisons (`{{d:n}}`) are computed deterministically here.
- **Short turn-scoped aliases:** Emits `{{f:n}}` (SQL facts), `{{c:n}}` (computed values),
  and `{{d:n}}` (signed deltas with explicit `direction='up'|'down'|'flat'`).
- **Archetype & Accounting Guardrails:**
  - Blocks `reported_ebitda` / `ev_to_ebitda_*` / `beneish_m_score` / `ccc_days` on Banks,
    NBFCs, and Insurers (`status='blocked_by_archetype'`).
  - Hard-blocks consolidated `EV/EBITDA` whenever `has_nbfc_subsidiary == True` (e.g. L&T,
    M&M, Grasim, Bajaj Finserv) with an SOTP recovery hint.
  - Flags FY 2026–27 insurer `accounting_standard` mismatches (`irdai_schedule_ii` vs
    `irdai_ind_as_117`) when comparing peers.
- **S0 Abstention Gate:** Returns `grounding_state='S0'` whenever neither verified facts nor
  retrieved evidence exist so the Answer node NEVER fabricates from pretraining memory.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Sequence
from datetime import date
from decimal import ROUND_HALF_UP, Decimal
from statistics import median
from typing import Any, Literal

from fa_rag.domain.models import (
    CompanyInfo,
    ComputeFact,
    ComputeOutput,
    ConceptPassage,
    DeltaSpec,
    FindingSpec,
    ResolvedTurn,
)
from fa_rag.domain.skills import (
    evaluate_fact_status_tag,
    format_percentile_band,
    get_blocked_metrics_for_company,
)

# Canonical metric alias table (user phrases -> canonical metric/line_item slug)
METRIC_SYNONYMS: dict[str, str] = {
    "revenue": "revenue_from_ops",
    "sales": "revenue_from_ops",
    "top line": "revenue_from_ops",
    "topline": "revenue_from_ops",
    "revenue_from_ops": "revenue_from_ops",
    "total income": "total_income",
    "other income": "other_income",
    "ebitda": "reported_ebitda",
    "reported_ebitda": "reported_ebitda",
    "operating profit": "operating_ebit",
    "ebit": "operating_ebit",
    "operating_ebit": "operating_ebit",
    "ebitda margin": "ebitda_margin_pct",
    "ebitda_margin_pct": "ebitda_margin_pct",
    "pbt": "pbt",
    "profit before tax": "pbt",
    "pat": "attributable_pat",
    "net profit": "attributable_pat",
    "profit": "attributable_pat",
    "bottom line": "attributable_pat",
    "bottomline": "attributable_pat",
    "attributable_pat": "attributable_pat",
    "adjusted pat": "adjusted_attributable_pat",
    "adjusted_attributable_pat": "adjusted_attributable_pat",
    "pat margin": "pat_margin_pct",
    "net margin": "pat_margin_pct",
    "pat_margin_pct": "pat_margin_pct",
    "eps": "raw_diluted_eps",
    "diluted eps": "raw_diluted_eps",
    "raw_diluted_eps": "raw_diluted_eps",
    "basic eps": "raw_basic_eps",
    "raw_basic_eps": "raw_basic_eps",
    "net worth": "attributable_net_worth",
    "equity": "attributable_net_worth",
    "attributable_net_worth": "attributable_net_worth",
    "total assets": "total_assets",
    "assets": "total_assets",
    "debt": "total_debt_incl_leases",
    "total debt": "total_debt_incl_leases",
    "lease liabilities": "lease_liabilities",
    "free cash flow": "fcf",
    "fcf": "fcf",
    "capex": "capex",
    "cfo": "cfo",
    "operating cash flow": "cfo",
    "cash flow": "cfo",
    # Banking & NBFC KPIs
    "nii": "nii",
    "net interest income": "nii",
    "interest earned": "interest_earned",
    "ppop": "ppop",
    "deposits": "deposits",
    "advances": "advances",
    "gnpa": "gnpa_pct",
    "gnpa_pct": "gnpa_pct",
    "nnpa": "nnpa_pct",
    "nnpa_pct": "nnpa_pct",
    "crar": "crar_pct",
    "crar_pct": "crar_pct",
    "capital adequacy": "crar_pct",
    "roa": "roa_pct",
    "roa_pct": "roa_pct",
    "nim": "nim_pct",
    "nim_pct": "nim_pct",
    # Insurer KPIs
    "net premium": "net_premium_earned",
    "net_premium_earned": "net_premium_earned",
    "gross premium": "gross_premium_written",
    "gross_premium_written": "gross_premium_written",
    "solvency": "solvency_ratio",
    "solvency ratio": "solvency_ratio",
    "solvency_ratio": "solvency_ratio",
    # Market & Valuation Multiples
    "price": "adj_close",
    "share price": "adj_close",
    "stock price": "adj_close",
    "adj_close": "adj_close",
    "market cap": "market_cap",
    "mcap": "market_cap",
    "market_cap": "market_cap",
    "p/e": "pe_ttm",
    "pe": "pe_ttm",
    "pe ratio": "pe_ttm",
    "pe_ttm": "pe_ttm",
    "adjusted p/e": "adjusted_pe_ttm",
    "adjusted pe": "adjusted_pe_ttm",
    "adjusted_pe_ttm": "adjusted_pe_ttm",
    "p/b": "pb_ratio",
    "pb": "pb_ratio",
    "pb ratio": "pb_ratio",
    "pb_ratio": "pb_ratio",
    "ev/ebitda": "ev_to_ebitda_reported",
    "ev_to_ebitda": "ev_to_ebitda_reported",
    "ev_to_ebitda_reported": "ev_to_ebitda_reported",
    "pre ind as 116 ev/ebitda": "ev_to_ebitda_pre_ind_as_116",
    "pre-ind-as 116 ev/ebitda": "ev_to_ebitda_pre_ind_as_116",
    "ev_to_ebitda_pre_ind_as_116": "ev_to_ebitda_pre_ind_as_116",
    # Profitability, Return on Capital, Solvency & Forensics
    "roce": "roce_ebit",
    "roce_ebit": "roce_ebit",
    "return on capital employed": "roce_ebit",
    "roic": "roic_ex_goodwill",
    "roic_ex_goodwill": "roic_ex_goodwill",
    "roic_incl_goodwill": "roic_incl_goodwill",
    "return on invested capital": "roic_ex_goodwill",
    "roe": "roe",
    "return on equity": "roe",
    "interest coverage": "interest_coverage",
    "interest_coverage": "interest_coverage",
    "debt to equity": "d_e_ex_leases",
    "debt-to-equity": "d_e_ex_leases",
    "d/e": "d_e_ex_leases",
    "d_e_ex_leases": "d_e_ex_leases",
    "effective tax rate": "effective_tax_rate_pct",
    "effective_tax_rate_pct": "effective_tax_rate_pct",
    "capex to depreciation": "capex_to_depreciation",
    "capex_to_depreciation": "capex_to_depreciation",
    "cfo/ebitda": "cfo_to_ebitda",
    "cfo_to_ebitda": "cfo_to_ebitda",
    "cfo/pat": "cfo_to_pat_5y",
    "cfo_to_pat_5y": "cfo_to_pat_5y",
    "cd ratio": "cd_ratio_pct",
    "credit deposit ratio": "cd_ratio_pct",
    "cd_ratio_pct": "cd_ratio_pct",
    "cost to income": "cost_to_income_pct",
    "cost_to_income_pct": "cost_to_income_pct",
    # Shareholding (Reg 31)
    "promoter holding": "promoter_pct",
    "promoter shareholding": "promoter_pct",
    "promoter_pct": "promoter_pct",
    "pledge": "pledged_pct",
    "promoter pledge": "pledged_pct",
    "pledged_pct": "pledged_pct",
    "fii": "fii_pct",
    "fii holding": "fii_pct",
    "fii_pct": "fii_pct",
    "dii": "dii_pct",
    "dii holding": "dii_pct",
    "dii_pct": "dii_pct",
    # Related Party Transactions (SEBI Reg 23(9) & Schedule XII)
    "rpt": "financial_rpt_pct_networth",
    "related party": "financial_rpt_pct_networth",
    "related party transactions": "financial_rpt_pct_networth",
    "financial_rpt_pct_networth": "financial_rpt_pct_networth",
    "royalty": "mnc_royalty_pct_pbt",
    "mnc royalty": "mnc_royalty_pct_pbt",
    "mnc_royalty_pct_pbt": "mnc_royalty_pct_pbt",
    # Institutional Valuation, Forensics & Risk/Microstructure
    "sotp": "sotp",
    "sum of parts": "sotp",
    "sum of the parts": "sotp",
    "holdco valuation": "sotp",
    "bank core p/abv": "bank_core_p_abv",
    "core p/abv": "bank_core_p_abv",
    "p/abv": "bank_core_p_abv",
    "bank_core_p_abv": "bank_core_p_abv",
    "reverse dcf": "reverse_dcf_fcf",
    "implied growth": "reverse_dcf_fcf",
    "reverse_dcf_fcf": "reverse_dcf_fcf",
    "wacc": "wacc_inr_pct",
    "wacc_inr_pct": "wacc_inr_pct",
    "cost of capital": "wacc_inr_pct",
    "cost of equity": "cost_of_equity_pct",
    "cost_of_equity_pct": "cost_of_equity_pct",
    "roic_vs_wacc_spread_pct": "roic_vs_wacc_spread_pct",
    "reverse_dcf_implied_fcf_cagr_pct": "reverse_dcf_implied_fcf_cagr_pct",
    "beneish": "beneish_m_score",
    "beneish m-score": "beneish_m_score",
    "m-score": "beneish_m_score",
    "beneish_m_score": "beneish_m_score",
    "ccc": "ccc_days",
    "cash conversion cycle": "ccc_days",
    "ccc_days": "ccc_days",
    "working capital": "ccc_days",
    "other income pct": "other_income_pct_pbt",
    "other income % pbt": "other_income_pct_pbt",
    "other_income_pct_pbt": "other_income_pct_pbt",
    "cet1": "cet1_ratio_pct",
    "cet1_ratio_pct": "cet1_ratio_pct",
    "tier 1": "tier1_crar_pct",
    "tier1_crar_pct": "tier1_crar_pct",
    "rnoa": "rnoa",
    "roiic": "roiic_3y",
    "roiic_3y": "roiic_3y",
    "roiic_5y": "roiic_5y",
    "free float": "free_float_pct",
    "free_float_pct": "free_float_pct",
    "pledged_pct_3y_delta": "pledged_pct_3y_delta",
    "cfo_5y_cum": "cfo_5y_cum",
    "capex_5y_cum": "capex_5y_cum",
    "fcf_5y_cum": "fcf_5y_cum",
    "capex_share_of_cfo_5y_pct": "capex_share_of_cfo_5y_pct",
    "share_count_cagr_5y_pct": "share_count_cagr_5y_pct",
    "lease_share_of_debt_pct": "lease_share_of_debt_pct",
    "sotp_listed_subs_pct_of_mcap": "sotp_listed_subs_pct_of_mcap",
    "mid cycle ebitda": "mid_cycle_ebitda_norm",
    "mid_cycle_ebitda_norm": "mid_cycle_ebitda_norm",
    "ev_to_mid_cycle_ebitda": "ev_to_mid_cycle_ebitda",
    "through_cycle_roe_avg_pct": "through_cycle_roe_avg_pct",
    "dividend yield": "dividend_yield_pct",
    "dividend_yield_pct": "dividend_yield_pct",
    "dividend_yield_vs_gsec_spread_pct": "dividend_yield_vs_gsec_spread_pct",
    "roe_vs_coe_spread_pct": "roe_vs_coe_spread_pct",
    "justified_pb_excess_return": "justified_pb_excess_return",
    "cash yield": "cash_yield_pct",
    "cash_yield_pct": "cash_yield_pct",
    "cwip_to_net_ppe_pct": "cwip_to_net_ppe_pct",
    "peer_median_pe_ttm": "peer_median_pe_ttm",
    "peer_median_pb_ratio": "peer_median_pb_ratio",
    "peer_median_roe": "peer_median_roe",
    "peer_median_ev_to_ebitda": "peer_median_ev_to_ebitda",
    "sector_aggregate_pe_ttm": "sector_aggregate_pe_ttm",
    "volatility": "annualized_volatility_pct",
    "annualized_volatility_pct": "annualized_volatility_pct",
    "drawdown": "max_drawdown_pct",
    "max drawdown": "max_drawdown_pct",
    "max_drawdown_pct": "max_drawdown_pct",
    "drawdown_from_52w_high_pct": "drawdown_from_52w_high_pct",
    "sharpe": "sharpe_ratio",
    "sharpe_ratio": "sharpe_ratio",
    "sortino": "sortino_ratio",
    "sortino_ratio": "sortino_ratio",
    "liquidity": "adtv_20d_inr_crore",
    "adtv": "adtv_20d_inr_crore",
    "adtv_20d_inr_crore": "adtv_20d_inr_crore",
    "delivery": "delivery_pct_20d",
    "delivery pct": "delivery_pct_20d",
    "delivery_pct_20d": "delivery_pct_20d",
    "days to liquidate": "days_to_liquidate_100cr",
    "days_to_liquidate_100cr": "days_to_liquidate_100cr",
    "amihud": "amihud_illiquidity_1e6",
    "amihud_illiquidity_1e6": "amihud_illiquidity_1e6",
    "beta": "empirical_beta_1y",
    "empirical beta": "empirical_beta_1y",
    "empirical_beta_1y": "empirical_beta_1y",
    "downside capture": "downside_capture_pct",
    "downside_capture_pct": "downside_capture_pct",
    "p/iev": "p_to_iev",
    "p_to_iev": "p_to_iev",
    "iev": "iev_inr_crore",
    "iev_inr_crore": "iev_inr_crore",
    "vnb margin": "vnb_margin_pct",
    "vnb_margin_pct": "vnb_margin_pct",
    "guidance hit rate": "guidance_hit_rate_pct",
    "guidance_hit_rate_pct": "guidance_hit_rate_pct",
    "forward pe": "forward_pe_consensus",
    "forward p/e": "forward_pe_consensus",
    "forward_pe_consensus": "forward_pe_consensus",
    "consensus eps revision": "consensus_eps_rev_3m_pct",
    "consensus_eps_rev_3m_pct": "consensus_eps_rev_3m_pct",
}
_CANONICAL_METRIC_SLUGS: frozenset[str] = frozenset(METRIC_SYNONYMS.values())

_PERIOD_RE = re.compile(r"\b(Q[1-4]FY\d{2}|H[12]FY\d{2}|FY\d{2})\b", re.IGNORECASE)
_QTR_PARSE_RE = re.compile(r"^Q([1-4])FY(\d{2,4})$", re.IGNORECASE)
_SCREEN_OP_RE = re.compile(
    r"(>=|<=|>|<|\babove\b|\bover\b|\bgreater\s+than\b|\bmore\s+than\b|\bat\s+least\b|"
    r"\bbelow\b|\bunder\b|\bless\s+than\b|\bat\s+most\b)"
    r"\s*(?:₹|rs\.?|inr)?\s*([-+]?\d[\d,]*(?:\.\d+)?)",
    re.IGNORECASE,
)


def format_indian_number(value: float | Decimal, decimals: int = 2) -> str:
    """Format a number using Indian digit grouping (`3,32,861.00`) with `ROUND_HALF_UP`.

    Uses `Decimal` instead of binary float formatting to avoid IEEE-754 rounding drift on
    large INR Crore totals. Groups the rightmost 3 integer digits first and remaining
    digits in pairs (lakhs, crores).

    Example:
        >>> format_indian_number(332861.0)
        '3,32,861.00'
        >>> format_indian_number(-1234567.895, decimals=2)
        '-12,34,567.90'
    """
    dec = value if isinstance(value, Decimal) else Decimal(str(value))
    sign = "-" if dec < 0 else ""
    abs_dec = abs(dec)
    quant = Decimal(1) if decimals <= 0 else Decimal("1." + "0" * decimals)
    fixed = str(abs_dec.quantize(quant, rounding=ROUND_HALF_UP))
    int_part, _, frac_part = fixed.partition(".")
    if len(int_part) <= 3:
        grouped = int_part
    else:
        last3 = int_part[-3:]
        rest = int_part[:-3]
        chunks: list[str] = []
        while len(rest) > 2:
            chunks.append(rest[-2:])
            rest = rest[:-2]
        if rest:
            chunks.append(rest)
        grouped = ",".join(reversed(chunks)) + "," + last3
    return f"{sign}{grouped}.{frac_part}" if decimals > 0 else f"{sign}{grouped}"


def format_metric_value(value: float | None, unit: str) -> str:
    """Render a numeric value with its exact canonical Indian financial unit.

    Returns ``"N/M"`` when ``value`` is ``None`` (e.g., negative-denominator multiples).

    Example:
        >>> format_metric_value(12500.5, "inr_crore")
        '₹12,500.50 Cr'
        >>> format_metric_value(18.45, "pct")
        '18.45%'
        >>> format_metric_value(None, "ratio")
        'N/M'
    """
    if value is None:
        return "N/M"
    if unit == "inr_crore":
        sign = "-" if value < 0 else ""
        return f"{sign}₹{format_indian_number(abs(value), 2)} Cr"
    if unit == "inr_per_share":
        sign = "-" if value < 0 else ""
        return f"{sign}₹{format_indian_number(abs(value), 2)}"
    if unit == "shares_crore":
        return f"{format_indian_number(value, 2)} Cr shares"
    if unit == "pct":
        return f"{value:.2f}%"
    if unit == "ratio":
        return f"{value:.2f}x"
    if unit == "days":
        return f"{value:.1f} days"
    if unit == "bps":
        return f"{value:.1f} bps"
    if unit == "usd_per_bbl":
        return f"${value:.2f}/bbl"
    if unit == "inr_per_usd":
        return f"₹{value:.2f}/USD"
    return f"{value:.2f}"


_SORTED_METRIC_SYNONYMS: tuple[str, ...] = tuple(
    sorted(METRIC_SYNONYMS, key=len, reverse=True)
)
_NORM_SYNONYM_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(s) for s in _SORTED_METRIC_SYNONYMS if len(s) >= 3) + r")\b"
)
_EXTRACT_SYNONYM_RE = re.compile(
    r"(?<![a-z0-9])(?:" + "|".join(re.escape(s) for s in _SORTED_METRIC_SYNONYMS) + r")(?![a-z0-9])"
)


def normalize_metric_name(raw: str) -> str | None:
    """Normalize a user/LLM metric string to its canonical registry/SQL slug.

    Checks exact match in ``METRIC_SYNONYMS`` first, then falls back to word-boundary
    matching sorted longest-synonym-first so compound phrases take precedence.

    Example:
        >>> normalize_metric_name("Net Profit")
        'attributable_pat'
        >>> normalize_metric_name("Pre-Ind-AS 116 EV/EBITDA")
        'ev_to_ebitda_pre_ind_as_116'
    """
    clean = re.sub(r"\s+", " ", raw.strip().lower())
    if clean in _CANONICAL_METRIC_SLUGS:
        return clean
    if clean in METRIC_SYNONYMS:
        return METRIC_SYNONYMS[clean]
    # Substring fallback matching longest synonym first using precompiled alternation
    best_syn: str | None = None
    for m in _NORM_SYNONYM_RE.finditer(clean):
        syn = m.group(0)
        if best_syn is None or len(syn) > len(best_syn):
            best_syn = syn
    return METRIC_SYNONYMS[best_syn] if best_syn is not None else None


def extract_metrics_from_text(text: str) -> list[str]:
    """Deterministically extract canonical metric slugs from a free-text query.

    Example:
        >>> extract_metrics_from_text("Compare EBITDA margin and free cash flow")
        ['ebitda_margin_pct', 'fcf']
    """
    low = text.lower()
    found: list[str] = []
    seen: set[str] = set()
    for m in _EXTRACT_SYNONYM_RE.finditer(low):
        canon = METRIC_SYNONYMS[m.group(0)]
        if canon not in seen:
            seen.add(canon)
            found.append(canon)
    return found


def extract_periods_from_text(text: str) -> list[str]:
    """Extract explicit Indian fiscal period tags (`Q2FY27`, `H1FY27`, `FY26`) from text.

    Example:
        >>> extract_periods_from_text("Compare Q2FY27 vs Q2FY26 and FY26")
        ['Q2FY27', 'Q2FY26', 'FY26']
    """
    seen: set[str] = set()
    out: list[str] = []
    for m in _PERIOD_RE.finditer(text):
        p = m.group(1).upper()
        if p not in seen:
            seen.add(p)
            out.append(p)
    return out


def parse_screen_filter(text: str, metrics: list[str]) -> dict[str, Any] | None:
    """Parse a numeric screen filter (e.g., `PAT >= 5000 Cr`) for the SQL screener.

    Maps natural-language comparators (``above``, ``at least``, ``under``) to SQL
    operators and infers ``period_type`` (``annual`` vs ``quarterly``) from keywords.

    Example:
        >>> parse_screen_filter("PAT >= 5000 Cr annual", ["attributable_pat"])
        {'line_item': 'attributable_pat', 'op': '>=', 'threshold': 5000.0, 'period_type': 'annual'}
    """
    m = _SCREEN_OP_RE.search(text)
    if not m or not metrics:
        return None
    raw_op = re.sub(r"\s+", " ", m.group(1).strip().lower())
    op_map: dict[str, Literal[">", ">=", "<", "<="]] = {
        ">": ">",
        "above": ">",
        "over": ">",
        "greater than": ">",
        "more than": ">",
        ">=": ">=",
        "at least": ">=",
        "<": "<",
        "below": "<",
        "under": "<",
        "less than": "<",
        "<=": "<=",
        "at most": "<=",
    }
    period_type: Literal["quarterly", "half_yearly", "annual"] = (
        "annual" if re.search(r"\b(annual|fy\d{2}|yearly|full[- ]year)\b", text, re.IGNORECASE) else "quarterly"
    )
    return {
        "line_item": metrics[0],
        "op": op_map.get(raw_op, ">"),
        "threshold": float(m.group(2).replace(",", "")),
        "period_type": period_type,
    }


def expand_sql_line_items_for_metrics(
    metrics: list[str],
    companies: dict[str, CompanyInfo],
    *,
    lane: str = "lookup",
) -> list[str]:
    """
    Expand requested canonical metrics (plus full archetype report pillars when
    `lane in ("report", "research")`) into the underlying PostgreSQL `financials.line_item`
    slugs needed by the deterministic Compute Stage.
    """
    effective_metrics = list(metrics)
    if lane in ("report", "research"):
        for co in companies.values():
            if co.company_type == "bank":
                effective_metrics.extend(
                    [
                        "interest_earned",
                        "interest_expended",
                        "nii",
                        "other_income",
                        "operating_expenses",
                        "ppop",
                        "provisions_and_contingencies",
                        "pbt",
                        "tax_expense",
                        "attributable_pat",
                        "attributable_net_worth",
                        "advances",
                        "deposits",
                        "gross_npa",
                        "net_npa",
                        "gnpa_pct",
                        "nnpa_pct",
                        "crar_pct",
                        "cet1_ratio_pct",
                        "tier1_crar_pct",
                        "roa_pct",
                        "nim_pct",
                        "cd_ratio_pct",
                        "cost_to_income_pct",
                        "roe",
                        "pb_ratio",
                        "pe_ttm",
                        "bank_core_p_abv",
                    ]
                )
            elif co.company_type == "nbfc":
                effective_metrics.extend(
                    [
                        "revenue_from_ops",
                        "interest_income",
                        "nii",
                        "finance_costs",
                        "impairment_provisions",
                        "pbt",
                        "tax_expense",
                        "attributable_pat",
                        "attributable_net_worth",
                        "loans_and_advances",
                        "total_borrowings",
                        "gnpa_pct",
                        "nnpa_pct",
                        "crar_pct",
                        "roa_pct",
                        "nim_pct",
                        "roe",
                        "pb_ratio",
                        "pe_ttm",
                    ]
                )
            elif co.company_type == "insurer":
                effective_metrics.extend(
                    [
                        "net_premium_earned",
                        "gross_premium_written",
                        "transfer_from_policyholders",
                        "pbt",
                        "tax_expense",
                        "attributable_pat",
                        "attributable_net_worth",
                        "policyholders_funds",
                        "solvency_ratio",
                        "roe",
                        "pb_ratio",
                        "pe_ttm",
                    ]
                )
            else:
                effective_metrics.extend(
                    [
                        "revenue_from_ops",
                        "other_income",
                        "reported_ebitda",
                        "operating_ebit",
                        "ebitda_margin_pct",
                        "pat_margin_pct",
                        "pbt",
                        "tax_expense",
                        "attributable_pat",
                        "adjusted_attributable_pat",
                        "roce_ebit",
                        "rnoa",
                        "roic_incl_goodwill",
                        "roic_ex_goodwill",
                        "roiic_3y",
                        "roiic_5y",
                        "roe",
                        "interest_coverage",
                        "d_e_ex_leases",
                        "effective_tax_rate_pct",
                        "fcf",
                        "capex_to_depreciation",
                        "cfo_to_ebitda",
                        "cfo_to_pat_5y",
                        "other_income_pct_pbt",
                        "ccc_days",
                        "beneish_m_score",
                        "cash_yield_pct",
                        "cwip_to_net_ppe_pct",
                        "pe_ttm",
                        "adjusted_pe_ttm",
                        "pb_ratio",
                        "ev_to_ebitda_reported",
                        "ev_to_ebitda_pre_ind_as_116",
                        "reverse_dcf_fcf",
                    ]
                )

    needed: set[str] = set()
    for m in effective_metrics:
        if m == "ebitda_margin_pct":
            needed.update({"reported_ebitda", "revenue_from_ops"})
        elif m == "pat_margin_pct":
            needed.update({"attributable_pat", "revenue_from_ops"})
        elif m == "fcf":
            needed.update({"cfo", "capex", "depreciation"})
        elif m == "capex_to_depreciation":
            needed.update({"capex", "depreciation"})
        elif m == "pb_ratio":
            needed.add("attributable_net_worth")
        elif m == "bank_core_p_abv":
            needed.update({"attributable_net_worth", "net_npa", "nnpa_pct", "advances"})
        elif m == "pe_ttm":
            needed.add("attributable_pat")
        elif m == "adjusted_pe_ttm":
            needed.add("adjusted_attributable_pat")
        elif m in ("financial_rpt_pct_networth", "mnc_royalty_pct_pbt"):
            needed.update({"revenue_from_ops", "attributable_net_worth", "pbt"})
        elif m in ("ev_to_ebitda_reported", "ev_to_ebitda_pre_ind_as_116", "reverse_dcf_fcf", "wacc_inr_pct"):
            needed.update(
                {
                    "reported_ebitda",
                    "operating_ebit",
                    "finance_costs",
                    "pbt",
                    "tax_expense",
                    "cfo",
                    "capex",
                    "total_debt_incl_leases",
                    "financial_debt_ex_leases",
                    "lease_liabilities",
                    "lease_payments",
                    "cash_and_cash_equivalents",
                    "current_investments",
                    "other_bank_balances",
                    "minority_interest",
                    "preference_capital",
                    "associates_investments",
                }
            )
        elif m == "roce_ebit":
            needed.update(
                {
                    "operating_ebit",
                    "attributable_net_worth",
                    "minority_interest",
                    "preference_capital",
                    "total_debt_incl_leases",
                }
            )
        elif m in ("roic_incl_goodwill", "roic_ex_goodwill", "rnoa", "roiic_3y", "roiic_5y"):
            needed.update(
                {
                    "operating_ebit",
                    "pbt",
                    "tax_expense",
                    "revenue_from_ops",
                    "attributable_net_worth",
                    "minority_interest",
                    "preference_capital",
                    "total_debt_incl_leases",
                    "cash_and_cash_equivalents",
                    "current_investments",
                    "other_bank_balances",
                    "goodwill",
                    "associates_investments",
                    "short_term_borrowings",
                    "lease_liabilities_current",
                    "total_assets",
                    "current_liabilities",
                }
            )
        elif m == "cash_yield_pct":
            needed.update(
                {
                    "other_income",
                    "cash_and_cash_equivalents",
                    "current_investments",
                    "other_bank_balances",
                }
            )
        elif m == "cwip_to_net_ppe_pct":
            needed.update({"cwip", "net_ppe"})
        elif m == "roe":
            needed.update({"attributable_pat", "attributable_net_worth"})
        elif m == "interest_coverage":
            needed.update({"operating_ebit", "finance_costs"})
        elif m == "d_e_ex_leases":
            needed.update({"financial_debt_ex_leases", "attributable_net_worth"})
        elif m == "effective_tax_rate_pct":
            needed.update({"tax_expense", "pbt"})
        elif m == "other_income_pct_pbt":
            needed.update({"other_income", "pbt"})
        elif m == "cfo_to_ebitda":
            needed.update({"cfo", "reported_ebitda"})
        elif m == "cfo_to_pat_5y":
            needed.update({"cfo", "attributable_pat", "reported_ebitda"})
        elif m == "ccc_days":
            needed.update(
                {
                    "revenue_from_ops",
                    "trade_receivables",
                    "inventories",
                    "trade_payables",
                    "cost_of_materials",
                    "purchases_stock_in_trade",
                    "inventory_change",
                }
            )
        elif m == "beneish_m_score":
            needed.update(
                {
                    "revenue_from_ops",
                    "cost_of_materials",
                    "purchases_stock_in_trade",
                    "inventory_change",
                    "employee_benefit_expense",
                    "other_expenses",
                    "depreciation",
                    "pat",
                    "attributable_pat",
                    "cfo",
                    "trade_receivables",
                    "inventories",
                    "cash_and_cash_equivalents",
                    "current_investments",
                    "net_ppe",
                    "total_assets",
                    "current_liabilities",
                    "long_term_borrowings",
                    "total_debt_incl_leases",
                }
            )
        elif m == "cd_ratio_pct":
            needed.update({"advances", "deposits"})
        elif m == "cost_to_income_pct":
            needed.update({"operating_expenses", "nii", "other_income"})
        elif m not in {
            "adj_close",
            "market_cap",
            "promoter_pct",
            "pledged_pct",
            "fii_pct",
            "dii_pct",
            "sotp",
            "annualized_volatility_pct",
            "max_drawdown_pct",
            "sharpe_ratio",
            "sortino_ratio",
            "adtv_20d_inr_crore",
        }:
            needed.add(m)

    # For banks, revenue queries should also fetch NII & Interest Earned automatically
    has_bank = any(c.company_type == "bank" for c in companies.values())
    if has_bank and ("revenue_from_ops" in needed or not needed):
        needed.update(
            {"interest_earned", "nii", "ppop", "attributable_pat", "gnpa_pct", "cet1_ratio_pct", "tier1_crar_pct"}
        )

    # For insurers, revenue queries should also fetch Net Premium Earned & Solvency Ratio
    has_insurer = any(c.company_type == "insurer" for c in companies.values())
    if has_insurer and ("revenue_from_ops" in needed or not needed):
        needed.update({"net_premium_earned", "attributable_pat", "solvency_ratio"})

    if not needed:
        needed.update({"revenue_from_ops", "attributable_pat", "reported_ebitda"})

    return sorted(needed)


def _parse_quarter_tuple(period: str) -> tuple[int, int] | None:
    """Parse `Q2FY27` -> `(2, 2027)` (returns `None` for non-quarterly periods).

    Example:
        >>> _parse_quarter_tuple("Q2FY27")
        (2, 2027)
        >>> _parse_quarter_tuple("FY26") is None
        True
    """
    m = _QTR_PARSE_RE.match(period.strip())
    if not m:
        return None
    q_num = int(m.group(1))
    fy_raw = int(m.group(2))
    fy_full = 2000 + fy_raw if fy_raw < 100 else fy_raw
    return q_num, fy_full


def _are_four_consecutive_quarters(top4: list[ComputeFact]) -> bool:
    """
    Verify 4 newest-first quarterly facts form 4 contiguous quarters (zero missing/quarantined
    quarters) before summing them into a TTM denominator.

    Converts each ``(q, fy)`` to a monotonic index ``fy * 4 + (q - 1)`` so fiscal-year
    rollovers (e.g., ``Q1FY27`` -> ``Q4FY26``) are checked cleanly without gaps.

    Example:
        `[Q2FY27, Q1FY27, Q4FY26, Q3FY26]` -> indices `[8109, 8108, 8107, 8106]` -> `True`.
        `[Q2FY27, Q4FY26, Q3FY26, Q2FY26]` -> missing `Q1FY27` -> `False`.
    """
    if len(top4) < 4:
        return False
    parsed = [_parse_quarter_tuple(f.period) for f in top4[:4]]
    if any(p is None for p in parsed):
        return False
    # Convert `(q, fy)` to monotonic quarter index `fy * 4 + (q - 1)`
    indices = [p[1] * 4 + (p[0] - 1) for p in parsed if p is not None]
    return indices == [indices[0], indices[0] - 1, indices[0] - 2, indices[0] - 3]


def _select_prior_quarter(
    series: list[ComputeFact],
) -> tuple[ComputeFact | None, Literal["same_quarter_yoy", "sequential_qoq_fallback", "unavailable"]]:
    """
    Prefer Same-Quarter YoY (`QkFYy` vs `QkFYy-1`) to eliminate seasonality distortion;
    fall back to sequential QoQ (`series[1]`) only when the prior-year quarter is absent.

    Indian corporates exhibit strong festival, monsoon, and Q4-capex seasonality, so
    comparing ``Q2FY27`` against ``Q2FY26`` is preferred over ``Q1FY27``.
    """
    if len(series) < 2:
        return None, "unavailable"
    latest_q = _parse_quarter_tuple(series[0].period)
    if latest_q is not None:
        q_num, fy = latest_q
        for cand in series[1:]:
            cand_q = _parse_quarter_tuple(cand.period)
            if cand_q is not None and cand_q == (q_num, fy - 1):
                return cand, "same_quarter_yoy"
    return series[1], "sequential_qoq_fallback"


def _format_delta(abs_delta: float, pct_delta: float | None, unit: str) -> str:
    """Format a signed delta with optional relative percentage change in parentheses.

    Percentage-unit deltas are rendered in percentage points (``pp``) so a margin move
    from 15.00% to 16.50% reads ``+1.50 pp (+10.00%)`` rather than ``+1.50%``.

    Example:
        >>> _format_delta(120.5, 10.25, "inr_crore")
        '+₹120.50 Cr (+10.25%)'
        >>> _format_delta(-1.5, None, "pct")
        '-1.50 pp'
    """
    sign = "+" if abs_delta > 0 else ""
    if unit == "inr_crore":
        base = f"{sign}{format_metric_value(abs_delta, unit)}"
    elif unit == "pct":
        base = f"{sign}{abs_delta:.2f} pp"
    else:
        base = f"{sign}{format_metric_value(abs_delta, unit)}"
    if pct_delta is not None:
        psign = "+" if pct_delta > 0 else ""
        return f"{base} ({psign}{pct_delta:.2f}%)"
    return base


def calculate_schedule_xii_rpt_threshold(consolidated_turnover_cr: Decimal) -> Decimal:
    """
    Deterministic SEBI LODR Fifth Amendment (effective 19 Dec 2025) Schedule XII
    material Related Party Transaction (RPT) threshold calculator (in ₹ Crores).

    Tiered consolidated-turnover bands:
      - <= ₹20,000 Cr           -> 10% of consolidated turnover
      - ₹20,000 Cr – ₹40,000 Cr -> ₹2,000 Cr + 5% of excess over ₹20,000 Cr
      - > ₹40,000 Cr            -> ₹3,000 Cr + 2.5% of excess over ₹40,000 Cr,
                                   capped at ₹5,000 Cr (cap binds at ₹1,20,000 Cr).

    Example:
        >>> calculate_schedule_xii_rpt_threshold(Decimal("30000"))
        Decimal('2500.00')
        >>> calculate_schedule_xii_rpt_threshold(Decimal("150000"))
        Decimal('5000.00')
    """
    turnover = max(Decimal(0), consolidated_turnover_cr)
    if turnover <= Decimal(20000):
        threshold = turnover * Decimal("0.10")
    elif turnover <= Decimal(40000):
        threshold = Decimal(2000) + (turnover - Decimal(20000)) * Decimal("0.05")
    else:
        threshold = Decimal(3000) + (turnover - Decimal(40000)) * Decimal("0.025")
        threshold = min(threshold, Decimal(5000))
    return threshold.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def check_schedule_xii_material_rpt(
    *,
    consolidated_turnover_cr: Decimal,
    rpt_value_cr: Decimal,
    subsidiary_standalone_turnover_cr: Decimal | None = None,
) -> dict[str, Any]:
    """
    Evaluate whether an RPT value breaches the binding Dec 2025 SEBI LODR Reg 23 /
    Schedule XII materiality threshold (and optional subsidiary audit-committee trigger
    for subsidiary RPTs > ₹1 Cr exceeding min(10% of sub turnover, Schedule XII cap)).

    Example:
        >>> res = check_schedule_xii_material_rpt(
        ...     consolidated_turnover_cr=Decimal("30000"),
        ...     rpt_value_cr=Decimal("2600"),
        ... )
        >>> res["is_material"], res["threshold_inr_crore"]
        (True, Decimal('2500.00'))
    """
    parent_cap = calculate_schedule_xii_rpt_threshold(consolidated_turnover_cr)
    is_material = abs(rpt_value_cr) > parent_cap

    sub_audit_trigger = False
    sub_cap: Decimal | None = None
    if subsidiary_standalone_turnover_cr is not None and abs(rpt_value_cr) > Decimal(1):
        sub_cap = min(
            (max(Decimal(0), subsidiary_standalone_turnover_cr) * Decimal("0.10")).quantize(
                Decimal("0.01"), rounding=ROUND_HALF_UP
            ),
            parent_cap,
        )
        sub_audit_trigger = abs(rpt_value_cr) > sub_cap

    return {
        "threshold_inr_crore": parent_cap,
        "rpt_value_inr_crore": abs(rpt_value_cr).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP),
        "is_material": is_material,
        "subsidiary_audit_threshold_inr_crore": sub_cap,
        "subsidiary_audit_committee_trigger": sub_audit_trigger,
    }


def solve_reverse_dcf_fcf_cagr(
    *,
    enterprise_value_cr: float,
    base_fcf_cr: float,
    wacc_pct: float,
    terminal_growth_pct: float = 5.0,
    horizon_years: int = 10,
) -> float | None:
    """
    Deterministically solve for the 10-year FCF CAGR (%) implied by current Enterprise Value
    under a standard 2-stage Gordon-Growth Reverse-DCF (`terminal_growth_pct < wacc_pct`).

    Returns `None` when `base_fcf_cr <= 0`, `enterprise_value_cr <= 0`, or `wacc_pct <= terminal_growth_pct`.
    """
    r = wacc_pct / 100.0
    g_term = terminal_growth_pct / 100.0
    if base_fcf_cr <= 0 or enterprise_value_cr <= 0 or r <= g_term + 0.005:
        return None

    def _pv(g: float) -> float:
        pv = 0.0
        fcf = base_fcf_cr
        for yr in range(1, horizon_years + 1):
            fcf *= 1.0 + g
            pv += fcf / ((1.0 + r) ** yr)
        tv = (fcf * (1.0 + g_term)) / (r - g_term)
        pv += tv / ((1.0 + r) ** horizon_years)
        return pv

    lo, hi = -0.35, 0.80
    if _pv(lo) > enterprise_value_cr or _pv(hi) < enterprise_value_cr:
        return None
    for _ in range(50):
        mid = (lo + hi) / 2.0
        if _pv(mid) < enterprise_value_cr:
            lo = mid
        else:
            hi = mid
    return round(((lo + hi) / 2.0) * 100.0, 2)


def compute_beneish_m_score_for_pair(
    curr: dict[str, float],
    prev: dict[str, float],
) -> float | None:
    """
    Compute the 8-variable Beneish M-Score from two consecutive annual Ind-AS periods
    (`curr` = FY_t, `prev` = FY_{t-1}). Uses `employee_benefit_expense + other_expenses`
    as the documented Schedule III SG&A proxy (`metric_registry.yaml`).
    """
    rev_t, rev_p = curr.get("revenue_from_ops"), prev.get("revenue_from_ops")
    ta_t, ta_p = curr.get("total_assets"), prev.get("total_assets")
    if not rev_t or not rev_p or rev_t <= 0 or rev_p <= 0 or not ta_t or not ta_p or ta_t <= 0 or ta_p <= 0:
        return None

    def _cogs(d: dict[str, float]) -> float:
        c = (
            d.get("cost_of_materials", 0.0)
            + d.get("purchases_stock_in_trade", 0.0)
            + d.get("inventory_change", 0.0)
        )
        return c if c > 0 else max(0.0, d.get("revenue_from_ops", 0.0) - d.get("reported_ebitda", 0.0))

    # 1. DSRI (Days Sales in Receivables Index)
    rec_t, rec_p = curr.get("trade_receivables"), prev.get("trade_receivables")
    if rec_t is None or rec_p is None or rec_p <= 0:
        return None
    dsri = (rec_t / rev_t) / (rec_p / rev_p)

    # 2. GMI (Gross Margin Index)
    gm_t = (rev_t - _cogs(curr)) / rev_t
    gm_p = (rev_p - _cogs(prev)) / rev_p
    gmi = (gm_p / gm_t) if gm_t > 1e-6 else 1.0

    # 3. AQI (Asset Quality Index)
    ppe_t, ppe_p = curr.get("net_ppe", 0.0), prev.get("net_ppe", 0.0)
    ca_t = (
        curr.get("cash_and_cash_equivalents", 0.0)
        + curr.get("current_investments", 0.0)
        + curr.get("trade_receivables", 0.0)
        + curr.get("inventories", 0.0)
    )
    ca_p = (
        prev.get("cash_and_cash_equivalents", 0.0)
        + prev.get("current_investments", 0.0)
        + prev.get("trade_receivables", 0.0)
        + prev.get("inventories", 0.0)
    )
    aq_t = max(0.0, 1.0 - (ca_t + ppe_t) / ta_t)
    aq_p = max(0.0, 1.0 - (ca_p + ppe_p) / ta_p)
    aqi = (aq_t / aq_p) if aq_p > 1e-6 else 1.0

    # 4. SGI (Sales Growth Index)
    sgi = rev_t / rev_p

    # 5. DEPI (Depreciation Index)
    dep_t, dep_p = curr.get("depreciation", 0.0), prev.get("depreciation", 0.0)
    dr_t = dep_t / (dep_t + ppe_t) if (dep_t + ppe_t) > 0 else 0.0
    dr_p = dep_p / (dep_p + ppe_p) if (dep_p + ppe_p) > 0 else 0.0
    depi = (dr_p / dr_t) if dr_t > 1e-6 else 1.0

    # 6. SGAI (Schedule III proxy: Employee + Other Expenses / Revenue)
    sga_t = curr.get("employee_benefit_expense", 0.0) + curr.get("other_expenses", 0.0)
    sga_p = prev.get("employee_benefit_expense", 0.0) + prev.get("other_expenses", 0.0)
    sgai = ((sga_t / rev_t) / (sga_p / rev_p)) if sga_p > 0 else 1.0

    # 7. TATA (Total Accruals to Total Assets)
    pat_t = curr.get("pat", curr.get("attributable_pat"))
    cfo_t = curr.get("cfo")
    if pat_t is None or cfo_t is None:
        return None
    tata = (pat_t - cfo_t) / ta_t

    # 8. LVGI (Leverage Index)
    lev_t = (curr.get("current_liabilities", 0.0) + curr.get("long_term_borrowings", curr.get("total_debt_incl_leases", 0.0))) / ta_t
    lev_p = (prev.get("current_liabilities", 0.0) + prev.get("long_term_borrowings", prev.get("total_debt_incl_leases", 0.0))) / ta_p
    lvgi = (lev_t / lev_p) if lev_p > 1e-6 else 1.0

    m_score = (
        -4.84
        + 0.920 * dsri
        + 0.528 * gmi
        + 0.404 * aqi
        + 0.892 * sgi
        + 0.115 * depi
        - 0.172 * sgai
        + 4.679 * tata
        - 0.327 * lvgi
    )
    return round(m_score, 2)


def _dec(v: float | Decimal) -> Decimal:
    """Convert float or Decimal cleanly to `Decimal` without binary float drift."""
    return v if isinstance(v, Decimal) else Decimal(str(v))


def _extract_demerger_dates(
    company_id: str,
    events: list[dict[str, Any]] | None,
    as_of: date,
) -> list[date]:
    """Extract PIT-valid demerger `structural_break` event dates for `company_id` <= `as_of`."""
    dates: list[date] = []
    for ev in events or []:
        if str(ev.get("company_id") or "") != company_id:
            continue
        if str(ev.get("category") or "") != "structural_break":
            continue
        title_low = f"{ev.get('title') or ''} {ev.get('summary') or ''}".lower()
        if not any(k in title_low for k in ("demerger", "spin-off", "spinoff", "spun off")):
            continue
        ev_dt = ev.get("event_date")
        if isinstance(ev_dt, str):
            try:
                ev_dt = date.fromisoformat(ev_dt[:10])
            except ValueError:
                ev_dt = None
        if isinstance(ev_dt, date) and ev_dt <= as_of:
            dates.append(ev_dt)
    return dates


def _period_ends_straddle_demerger(
    period_ends: list[date],
    demerger_dates: list[date],
    mcap_dt: date,
) -> date | None:
    """Return the demerger date if `earliest_end < demerger_date <= mcap_dt`, else None."""
    if not demerger_dates or not period_ends:
        return None
    earliest_end = min(period_ends)
    for d_dt in demerger_dates:
        if earliest_end < d_dt <= mcap_dt:
            return d_dt
    return None


def _compute_peer_comparison_block(
    *,
    primary_cid: str,
    primary_co: CompanyInfo | None,
    primary_basis: Literal["consolidated", "standalone"],
    primary_blocked: set[str],
    peer_companies: list[CompanyInfo],
    peer_financial_rows: list[dict[str, Any]] | None,
    peer_market_data: dict[str, dict[str, Any]] | None,
    events: list[dict[str, Any]] | None,
    as_of: date,
    facts_by_co_metric: dict[tuple[str, str], list[ComputeFact]],
    add_fact_fn: Any,
    methodology_warnings: list[str],
    markdown_tables: list[str],
) -> None:
    """
    Deterministic Peer Comparison Medians, Aggregate Sector P/E, and Markdown table.

    Enforces identical 4Q TTM PAT / 2-point average Net Worth ROE / single-period pinned EV
    and demerger structural-break guards on peers so demerged peers (e.g., TMPV) never distort
    `peer_median_pe_ttm` or `sector_aggregate_pe_ttm`.
    """
    p_rows_by_cid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for pr in peer_financial_rows or []:
        p_rows_by_cid[str(pr["company_id"])].append(pr)
    p_mkt_all = peer_market_data or {}

    peer_pe_vals: list[float] = []
    peer_pb_vals: list[float] = []
    peer_roe_vals: list[float] = []
    peer_ev_eb_vals: list[float] = []
    agg_mcap_sum = Decimal(0)
    agg_pat_sum = Decimal(0)
    agg_count = 0

    # Include primary company in Aggregate Sector P/E only when not blocked by a demerger seam
    prim_mcap_f = next((f for f in facts_by_co_metric[(primary_cid, "market_cap")] if f.value is not None), None)
    prim_demergers = _extract_demerger_dates(primary_cid, events, as_of)
    prim_pat_q = [f for f in facts_by_co_metric[(primary_cid, "attributable_pat")] if f.period.upper().startswith("Q") and f.value is not None]
    prim_pat_fy = [f for f in facts_by_co_metric[(primary_cid, "attributable_pat")] if f.period.upper().startswith("FY") and f.value is not None]
    prim_pat_12m: Decimal | None = None
    prim_ends: list[date] = []
    if len(prim_pat_q) >= 4 and _are_four_consecutive_quarters(prim_pat_q[:4]):
        prim_pat_12m = sum((_dec(f.value or 0) for f in prim_pat_q[:4]), Decimal(0))
        prim_ends = [f.period_end for f in prim_pat_q[:4] if isinstance(f.period_end, date)]
    elif prim_pat_fy:
        raw_pp = _dec(prim_pat_fy[0].value or 0)
        pm_p = prim_pat_fy[0].period_months or 12
        prim_pat_12m = (raw_pp * Decimal(12) / Decimal(pm_p)) if pm_p != 12 else raw_pp
        if isinstance(prim_pat_fy[0].period_end, date):
            prim_ends = [prim_pat_fy[0].period_end]
    if (
        prim_mcap_f
        and prim_mcap_f.value
        and prim_pat_12m is not None
        and _period_ends_straddle_demerger(prim_ends, prim_demergers, as_of) is None
    ):
        agg_mcap_sum += _dec(prim_mcap_f.value)
        agg_pat_sum += prim_pat_12m
        agg_count += 1

    peer_table_lines = [
        "| Company | Archetype | Basis | Market Cap | P/E | P/B | ROE | EV/EBITDA |",
        "|---|---|---|---|---|---|---|---|",
    ]
    p_pe_s = next((f.formatted for f in facts_by_co_metric[(primary_cid, "pe_ttm")]), "—")
    p_pb_s = next((f.formatted for f in facts_by_co_metric[(primary_cid, "pb_ratio")]), "—")
    p_roe_s = next((f.formatted for f in facts_by_co_metric[(primary_cid, "roe")]), "—")
    p_ev_s = (
        "Blocked"
        if "ev_to_ebitda_reported" in primary_blocked
        else next((f.formatted for f in facts_by_co_metric[(primary_cid, "ev_to_ebitda_reported")]), "—")
    )
    peer_table_lines.append(
        f"| **{primary_cid}** *(Target)* | `{primary_co.analysis_archetype if primary_co else 'n/a'}` | "
        f"{primary_basis} | {prim_mcap_f.formatted if prim_mcap_f else '—'} | {p_pe_s} | {p_pb_s} | {p_roe_s} | {p_ev_s} |"
    )

    for p_co in peer_companies:
        pcid = p_co.company_id
        p_blocked = get_blocked_metrics_for_company(p_co, p_co.default_basis)
        pmd = p_mkt_all.get(pcid)
        p_demergers = _extract_demerger_dates(pcid, events, as_of)
        p_mcap_dt = (
            pmd["trade_date"]
            if isinstance(pmd, dict) and isinstance(pmd.get("trade_date"), date)
            else as_of
        )
        prows = sorted(
            p_rows_by_cid.get(pcid, []),
            key=lambda r: -(r["period_end"].toordinal() if isinstance(r.get("period_end"), date) else 0),
        )
        p_mcap: Decimal | None = None
        if pmd and pmd.get("adj_close") is not None and pmd.get("adjusted_shares_crore") is not None:
            p_mcap = _dec(pmd["adj_close"]) * _dec(pmd["adjusted_shares_crore"])

        p_q_pats = [r for r in prows if r["line_item"] == "attributable_pat" and str(r["period"]).upper().startswith("Q")]
        p_fy_pat = next((r for r in prows if r["line_item"] == "attributable_pat" and str(r["period"]).upper().startswith("FY")), None)
        p_nw_fy_rows = [r for r in prows if r["line_item"] == "attributable_net_worth" and str(r["period"]).upper().startswith("FY")]
        p_nw_fy = next((r for r in p_nw_fy_rows if p_fy_pat is None or str(r["period"]) == str(p_fy_pat["period"])), None)
        p_nw_fy_prev = (
            next((r for r in p_nw_fy_rows if p_nw_fy is None or str(r["period"]) != str(p_nw_fy["period"])), None)
            if len(p_nw_fy_rows) >= 2
            else None
        )
        p_nw = next((r for r in prows if r["line_item"] == "attributable_net_worth"), None)
        p_q_ebs = [r for r in prows if r["line_item"] == "reported_ebitda" and str(r["period"]).upper().startswith("Q")]
        p_fy_eb = next((r for r in prows if r["line_item"] == "reported_ebitda" and str(r["period"]).upper().startswith("FY")), None)

        # Pin Peer EV balance-sheet rows to the peer's single latest BS period
        p_bs_anchor = next(
            (r for r in prows if r["line_item"] in ("total_debt_incl_leases", "cash_and_cash_equivalents", "attributable_net_worth")),
            None,
        )
        p_bs_period = str(p_bs_anchor["period"]) if p_bs_anchor is not None else None
        p_bs_rows = [r for r in prows if p_bs_period is None or str(r["period"]) == p_bs_period]
        p_debt = next((r for r in p_bs_rows if r["line_item"] == "total_debt_incl_leases"), None)
        p_mi = next((r for r in p_bs_rows if r["line_item"] == "minority_interest"), None)
        p_pref = next((r for r in p_bs_rows if r["line_item"] == "preference_capital"), None)
        p_cash = next((r for r in p_bs_rows if r["line_item"] == "cash_and_cash_equivalents"), None)
        p_cinv = next((r for r in p_bs_rows if r["line_item"] == "current_investments"), None)
        p_obank = next((r for r in p_bs_rows if r["line_item"] == "other_bank_balances"), None)
        p_assoc = next((r for r in p_bs_rows if r["line_item"] == "associates_investments"), None)

        pe_lbl, pb_lbl, roe_lbl, ev_lbl = "—", "—", "—", "—"
        p_pat_dec: Decimal | None = None
        p_pat_ends: list[date] = []
        p_pat_end_dt: date | None = None
        if len(p_q_pats) >= 4:
            p_q_ends = [r.get("period_end") for r in p_q_pats[:4] if isinstance(r.get("period_end"), date)]
            if len(p_q_ends) == 4 and 250 <= (max(p_q_ends) - min(p_q_ends)).days <= 300:
                p_pat_dec = sum((_dec(r["value"]) for r in p_q_pats[:4]), Decimal(0))
                p_pat_ends = p_q_ends
                p_pat_end_dt = max(p_q_ends)
        if p_pat_dec is None and p_fy_pat is not None:
            raw_pat_p = _dec(p_fy_pat["value"])
            pm_peer = int(p_fy_pat.get("period_months") or 12)
            p_pat_dec = (raw_pat_p * Decimal(12) / Decimal(pm_peer)) if pm_peer != 12 else raw_pat_p
            if isinstance(p_fy_pat.get("period_end"), date):
                p_pat_end_dt = p_fy_pat["period_end"]
                p_pat_ends = [p_pat_end_dt]

        peer_pat_demerger = _period_ends_straddle_demerger(p_pat_ends, p_demergers, p_mcap_dt)
        is_peer_pat_fresh = p_pat_end_dt is None or (as_of - p_pat_end_dt).days <= 400
        if peer_pat_demerger is not None:
            pe_lbl = "N/M (Demerger)"
            methodology_warnings.append(
                f"Peer Demerger Valuation Seam ({pcid}): excluded peer P/E from sector median/aggregate "
                f"because earnings straddle the {peer_pat_demerger.isoformat()} demerger."
            )
        elif p_pat_dec is not None and is_peer_pat_fresh and p_mcap is not None:
            agg_mcap_sum += p_mcap
            agg_pat_sum += p_pat_dec
            agg_count += 1
            if p_pat_dec > 0:
                pe_v = float((p_mcap / p_pat_dec).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
                peer_pe_vals.append(pe_v)
                pe_lbl = format_metric_value(pe_v, "ratio")
            else:
                pe_lbl = "N/M"

        if p_nw is not None and _dec(p_nw["value"]) > 0:
            nw_dec_p = _dec(p_nw["value"])
            if p_mcap is not None:
                pb_v = float((p_mcap / nw_dec_p).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
                peer_pb_vals.append(pb_v)
                pb_lbl = format_metric_value(pb_v, "ratio")
            roe_nw_row = p_nw_fy if (p_nw_fy is not None and len(p_q_pats) < 4) else p_nw
            if p_pat_dec is not None and roe_nw_row is not None and _dec(roe_nw_row["value"]) > 0:
                roe_nw_denom = _dec(roe_nw_row["value"])
                if roe_nw_row is p_nw_fy and p_nw_fy_prev is not None and _dec(p_nw_fy_prev["value"]) > 0:
                    roe_nw_denom = (roe_nw_denom + _dec(p_nw_fy_prev["value"])) / Decimal(2)
                roe_v = float(((p_pat_dec / roe_nw_denom) * Decimal(100)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
                peer_roe_vals.append(roe_v)
                roe_lbl = format_metric_value(roe_v, "pct")

        p_eb_dec: Decimal | None = None
        p_eb_ends: list[date] = []
        if len(p_q_ebs) >= 4:
            q_eb_ends = [r.get("period_end") for r in p_q_ebs[:4] if isinstance(r.get("period_end"), date)]
            if len(q_eb_ends) == 4 and 250 <= (max(q_eb_ends) - min(q_eb_ends)).days <= 300:
                p_eb_dec = sum((_dec(r["value"]) for r in p_q_ebs[:4]), Decimal(0))
                p_eb_ends = q_eb_ends
        if p_eb_dec is None and p_fy_eb is not None:
            raw_eb_p = _dec(p_fy_eb["value"])
            pm_eb_peer = int(p_fy_eb.get("period_months") or 12)
            p_eb_dec = (raw_eb_p * Decimal(12) / Decimal(pm_eb_peer)) if pm_eb_peer != 12 else raw_eb_p
            if isinstance(p_fy_eb.get("period_end"), date):
                p_eb_ends = [p_fy_eb["period_end"]]

        peer_eb_demerger = _period_ends_straddle_demerger(p_eb_ends, p_demergers, p_mcap_dt)
        if "ev_to_ebitda_reported" in p_blocked or "ev_to_ebitda_reported" in primary_blocked:
            ev_lbl = "Blocked"
        elif peer_eb_demerger is not None:
            ev_lbl = "N/M (Demerger)"
        elif p_mcap is not None and p_eb_dec is not None and p_eb_dec > 0:
            p_ev = (
                p_mcap
                + (_dec(p_debt["value"]) if p_debt else Decimal(0))
                + (_dec(p_mi["value"]) if p_mi else Decimal(0))
                + (_dec(p_pref["value"]) if p_pref else Decimal(0))
                - (_dec(p_cash["value"]) if p_cash else Decimal(0))
                - (_dec(p_cinv["value"]) if p_cinv else Decimal(0))
                - (_dec(p_obank["value"]) if p_obank else Decimal(0))
                - (_dec(p_assoc["value"]) if p_assoc else Decimal(0))
            )
            ev_v = float((p_ev / p_eb_dec).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
            peer_ev_eb_vals.append(ev_v)
            ev_lbl = format_metric_value(ev_v, "ratio")

        mcap_lbl = format_metric_value(float(p_mcap), "inr_crore") if p_mcap is not None else "—"
        peer_table_lines.append(
            f"| {pcid} | `{p_co.analysis_archetype}` | {p_co.default_basis} | {mcap_lbl} | {pe_lbl} | {pb_lbl} | {roe_lbl} | {ev_lbl} |"
        )

    peer_period_tag = f"PEERS({as_of.isoformat()})"
    peer_ids_in = [f"peer:{p.company_id}" for p in peer_companies]
    if peer_pe_vals:
        add_fact_fn(
            source="calc", company_id=primary_cid, metric="peer_median_pe_ttm",
            period=peer_period_tag, basis=primary_basis,
            value=round(float(median(peer_pe_vals)), 2), unit="ratio",
            status="computed", inputs=peer_ids_in,
        )
    if peer_pb_vals:
        add_fact_fn(
            source="calc", company_id=primary_cid, metric="peer_median_pb_ratio",
            period=peer_period_tag, basis=primary_basis,
            value=round(float(median(peer_pb_vals)), 2), unit="ratio",
            status="computed", inputs=peer_ids_in,
        )
    if peer_roe_vals:
        add_fact_fn(
            source="calc", company_id=primary_cid, metric="peer_median_roe",
            period=peer_period_tag, basis=primary_basis,
            value=round(float(median(peer_roe_vals)), 2), unit="pct",
            status="computed", inputs=peer_ids_in,
        )
    if peer_ev_eb_vals and "ev_to_ebitda_reported" not in primary_blocked:
        add_fact_fn(
            source="calc", company_id=primary_cid, metric="peer_median_ev_to_ebitda",
            period=peer_period_tag, basis=primary_basis,
            value=round(float(median(peer_ev_eb_vals)), 2), unit="ratio",
            status="computed", inputs=peer_ids_in,
        )
    if agg_count >= 2:
        if agg_pat_sum > 0:
            agg_pe = float((agg_mcap_sum / agg_pat_sum).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))
            add_fact_fn(
                source="calc", company_id=primary_cid, metric="sector_aggregate_pe_ttm",
                period=peer_period_tag, basis=primary_basis,
                value=agg_pe, unit="ratio", status="computed", inputs=peer_ids_in,
            )
        else:
            add_fact_fn(
                source="calc", company_id=primary_cid, metric="sector_aggregate_pe_ttm",
                period=peer_period_tag, basis=primary_basis,
                value=None, unit="ratio", status="nm_negative_denom", inputs=peer_ids_in,
                note="Aggregate sector PAT <= 0 (`N/M` negative-PAT rule).",
            )
    if len(peer_table_lines) > 3:
        markdown_tables.append("\n".join(peer_table_lines))


def _build_dcf_three_scenario_table(
    *,
    company_id: str,
    base_fcff: float,
    implied_g_pct: float,
    wacc_pct: float,
    spot_ev: float,
) -> str | None:
    """Build deterministic Bear / Base / Bull 3-Scenario DCF Implied EV Range table (band-only, no Target Price)."""
    if base_fcff <= 0 or spot_ev <= 0:
        return None

    def _dcf_ev(fcff0: float, g_pct: float, w_pct: float, tg_pct: float = 5.0) -> float | None:
        r_d, g_d, tg_d = w_pct / 100.0, g_pct / 100.0, tg_pct / 100.0
        if r_d <= tg_d + 0.005 or fcff0 <= 0:
            return None
        pv_tot = 0.0
        cf_yr = fcff0
        for yr_i in range(1, 11):
            cf_yr *= 1.0 + g_d
            pv_tot += cf_yr / ((1.0 + r_d) ** yr_i)
        tv_val = (cf_yr * (1.0 + tg_d)) / (r_d - tg_d)
        return pv_tot + tv_val / ((1.0 + r_d) ** 10)

    sc_specs = (
        ("Bear", max(-5.0, implied_g_pct - 3.0), wacc_pct + 0.50, 4.5),
        ("Base (Market-Implied)", implied_g_pct, wacc_pct, 5.0),
        ("Bull", min(35.0, implied_g_pct + 3.0), max(6.5, wacc_pct - 0.50), 5.5),
    )
    sc_rows = [
        f"| {company_id} Operating Scenario (Band Only — No Target Price) | 10Y FCFF CAGR | WACC | Terminal g | Implied EV | vs. Spot EV |",
        "|---|---|---|---|---|---|",
    ]
    for sc_lbl, sc_g, sc_w, sc_tg in sc_specs:
        sc_ev = _dcf_ev(base_fcff, sc_g, sc_w, sc_tg)
        if sc_ev is not None:
            diff_pct = ((sc_ev / spot_ev) - 1.0) * 100.0
            sc_rows.append(
                f"| **{sc_lbl}** | {sc_g:.2f}% | {sc_w:.2f}% | {sc_tg:.1f}% | "
                f"{format_metric_value(sc_ev, 'inr_crore')} | {diff_pct:+.1f}% |"
            )
    return "\n".join(sc_rows) if len(sc_rows) >= 5 else None


def run_compute_stage(
    *,
    lane: str,
    resolved: ResolvedTurn,
    as_of: date,
    data_version: str,
    turn_no: int,
    financial_rows: list[dict[str, Any]],
    market_data: dict[str, dict[str, Any]],
    shareholding_data: dict[str, dict[str, Any]],
    concept_passages: list[ConceptPassage],
    screen_rows: list[dict[str, Any]] | None = None,
    methodology_seams: list[dict[str, Any]] | None = None,
    rpt_rows: list[dict[str, Any]] | None = None,
    entity_holdings: list[dict[str, Any]] | None = None,
    subsidiary_market_data: dict[str, dict[str, Any]] | None = None,
    macro_anchor: dict[str, Any] | None = None,
    segments: list[dict[str, Any]] | None = None,
    events: list[dict[str, Any]] | None = None,
    risk_metrics: dict[str, dict[str, Any]] | None = None,
    universe_percentiles: dict[tuple[str, str, str], float] | None = None,
    shareholding_history: dict[str, list[dict[str, Any]]] | None = None,
    shares_history: dict[str, list[dict[str, Any]]] | None = None,
    trailing_dividends_dps: dict[str, float] | None = None,
    peer_companies: list[CompanyInfo] | None = None,
    peer_financial_rows: list[dict[str, Any]] | None = None,
    peer_market_data: dict[str, dict[str, Any]] | None = None,
    calculator_facts: list[dict[str, Any]] | None = None,
    operational_kpis: list[dict[str, Any]] | None = None,
    guidance_ledger: list[dict[str, Any]] | None = None,
    consensus_estimates: list[dict[str, Any]] | None = None,
) -> ComputeOutput:
    """
    Deterministic Phase 1 Compute Stage:
    - Enforces archetype & holdco metric blocks
    - Emits `{{f:n}}`, `{{c:n}}`, and signed `{{d:n}}` aliases
    - Detects FY27 insurer `accounting_standard` mismatches
    - Builds verified code-rendered Markdown tables
    - Enforces the S0 abstention gate when grounding evidence is empty.

    All arithmetic uses ``Decimal`` with ``ROUND_HALF_UP`` so the Answer node only
    references opaque aliases (``{{f:1}}``, ``{{c:1}}``, ``{{d:1}}``) and never
    performs LLM-side math.

    Example:
        >>> out = run_compute_stage(
        ...     lane="lookup",
        ...     resolved=resolved_turn,
        ...     as_of=date(2026, 11, 15),
        ...     data_version="v2.6",
        ...     turn_no=1,
        ...     financial_rows=rows,
        ...     market_data={},
        ...     shareholding_data={},
        ...     concept_passages=[],
        ... )
        >>> out.grounding_state
        'grounded'
    """
    facts: list[ComputeFact] = []
    deltas: list[DeltaSpec] = []
    alias_map: dict[str, str] = {}
    blocked_notices: list[str] = []
    methodology_warnings: list[str] = []
    findings: dict[str, FindingSpec] = {}
    reverse_dcf_sensitivity_tables: list[str] = []

    f_idx = 0
    c_idx = 0
    d_idx = 0
    facts_by_co_metric: dict[tuple[str, str], list[ComputeFact]] = defaultdict(list)

    def _add_fact(
        *,
        source: Literal["sql", "calc"],
        company_id: str,
        metric: str,
        period: str,
        basis: Literal["consolidated", "standalone"],
        value: float | None,
        unit: str,
        accounting_standard: str | None = None,
        source_doc_id: str | None = None,
        available_from: date | None = None,
        period_end: date | None = None,
        period_months: int | None = None,
        status: Literal["computed", "reported", "nm_negative_denom", "blocked_by_archetype"] = "reported",
        inputs: list[str] | None = None,
        note: str | None = None,
        context_metrics: dict[str, float] | None = None,
    ) -> ComputeFact:
        nonlocal f_idx, c_idx
        # Assign sequential turn-scoped alias (`{{f:n}}` for SQL, `{{c:n}}` for computed)
        if source == "sql":
            f_idx += 1
            alias = f"{{{{f:{f_idx}}}}}"
        else:
            c_idx += 1
            alias = f"{{{{c:{c_idx}}}}}"
        key = f"{company_id}:{metric}:{period}:{basis}"
        # Negative-denominator multiples render as "N/M" and skip qualitative status tags
        formatted = format_metric_value(value, unit) if status != "nm_negative_denom" else "N/M"
        co_obj = resolved.companies.get(company_id)
        s_tag = (
            evaluate_fact_status_tag(metric, value, company=co_obj, context_metrics=context_metrics)
            if status != "nm_negative_denom"
            else None
        )
        pct_rank = (universe_percentiles or {}).get((company_id, metric, period))
        pct_band = format_percentile_band(pct_rank)
        fact = ComputeFact(
            alias=alias,
            canonical_key=key,
            source=source,
            company_id=company_id,
            metric=metric,
            period=period,
            basis=basis,
            value=value,
            unit=unit,
            formatted=formatted,
            accounting_standard=accounting_standard,
            source_doc_id=source_doc_id,
            available_from=available_from,
            period_end=period_end,
            period_months=period_months,
            status=status,
            status_tag=s_tag,
            peer_percentile_band=pct_band,
            note=note,
        )
        facts.append(fact)
        facts_by_co_metric[(company_id, metric)].append(fact)
        alias_map[alias] = formatted
        findings[key] = FindingSpec(
            key=key,
            source=source,
            metric_or_op=metric,
            inputs=inputs or [],
            data_version=data_version,
            turn_no=turn_no,
        )
        return fact

    # 1. Check archetype / holdco blocked metrics from `config/archetype_skills.yaml`
    req_metrics = set(resolved.normalized_metrics)
    blocked_by_company: dict[str, set[str]] = {}
    for cid in resolved.company_ids:
        co = resolved.companies.get(cid)
        if not co:
            continue
        basis = resolved.basis_by_company.get(cid, co.default_basis)
        blocked_set = get_blocked_metrics_for_company(co, basis)
        blocked_by_company[cid] = blocked_set
        for m in sorted(req_metrics & blocked_set):
            if co.company_type == "bank":
                blocked_notices.append(
                    f"`{m}` is blocked for {co.name} ({cid}, `bank_igaap`): banks treat interest "
                    "as operating income/cost, so EBITDA/EV-EBITDA/industrial D/E are invalid. "
                    "Use Standalone NII, PPOP, GNPA/NNPA, CRAR, CD Ratio, and Core P/ABV instead."
                )
            elif co.company_type in ("nbfc", "insurer"):
                blocked_notices.append(
                    f"`{m}` is blocked for {co.name} ({cid}, `{co.taxonomy_type}`). "
                    "Use P/B, ROE/ROA, NIM/GNPA (NBFCs) or Net Premium/Solvency/P/B (Insurers)."
                )
            elif co.has_nbfc_subsidiary and basis == "consolidated":
                blocked_notices.append(
                    f"Consolidated `{m}` is hard-blocked for {co.name} ({cid}) because it "
                    "consolidates a lending/NBFC subsidiary (`has_nbfc_subsidiary=TRUE`), mixing "
                    "industrial debt with lending liabilities. Use SOTP valuation instead."
                )

    # 2. Emit SQL facts from `financials` (and track insurer `accounting_standard` for peer checks)
    insurer_standards: dict[str, set[str]] = defaultdict(set)
    facts_by_co_period: dict[tuple[str, str, str], dict[str, ComputeFact]] = defaultdict(dict)

    # Sort deterministically by company, newest period_end first, line_item
    sorted_rows = sorted(
        financial_rows,
        key=lambda r: (
            str(r["company_id"]),
            -(r["period_end"].toordinal() if isinstance(r.get("period_end"), date) else 0),
            str(r["line_item"]),
        ),
    )
    for row in sorted_rows:
        cid = str(row["company_id"])
        co = resolved.companies.get(cid)
        li = str(row["line_item"])
        # Never emit blocked metrics even if present in DB
        if li in blocked_by_company.get(cid, set()):
            continue
        basis_val: Literal["consolidated", "standalone"] = row["basis"]
        period = str(row["period"])
        std = row.get("accounting_standard")
        if co and co.company_type == "insurer" and std:
            insurer_standards[cid].add(str(std))

        fact = _add_fact(
            source="sql",
            company_id=cid,
            metric=li,
            period=period,
            basis=basis_val,
            value=float(row["value"]),
            unit=str(row["unit"]),
            accounting_standard=str(std) if std else None,
            source_doc_id=str(row["source_doc_id"]) if row.get("source_doc_id") else None,
            available_from=row.get("available_from"),
            period_end=row.get("period_end") if isinstance(row.get("period_end"), date) else None,
            period_months=int(row["period_months"]) if row.get("period_months") is not None else None,
        )
        facts_by_co_period[(cid, period, basis_val)][li] = fact

    # Check FY27 insurer cross-standard mismatch (irdai_schedule_ii vs irdai_ind_as_117)
    all_ins_stds = {s for stds in insurer_standards.values() for s in stds}
    if len(all_ins_stds) > 1:
        methodology_warnings.append(
            "Insurer Accounting Standard Seam (FY27 IRDAI Forbearance): The queried insurers report "
            f"under different frameworks ({', '.join(sorted(all_ins_stds))}); headline earnings are "
            "not directly comparable without basis adjustment."
        )
    elif (
        lane in ("report", "research")
        and as_of >= date(2026, 4, 1)
        and any(co.company_type == "insurer" for co in resolved.companies.values())
    ):
        std_desc = ", ".join(sorted(all_ins_stds)) if all_ins_stds else "irdai_schedule_ii / irdai_ind_as_117"
        methodology_warnings.append(
            f"IRDAI April 2026 Ind-AS 117 Parallel-Reporting Transition: Active insurer filings use "
            f"`{std_desc}`; flag the April 2026 accounting regime break across multi-period trends."
        )

    # Surface applicable historical/regulatory methodology seams from `methodology_seams`
    has_insurer_co = any(co.company_type == "insurer" for co in resolved.companies.values())
    has_lease_heavy_co = any(co.analysis_archetype == "lease_heavy" for co in resolved.companies.values())
    for seam in methodology_seams or []:
        rule = str(seam.get("guardrail_rule") or "").strip()
        title = str(seam.get("title") or seam.get("seam_id") or "").strip()
        seam_blob = f"{seam.get('seam_id', '')} {title} {rule}".lower()
        # Never spam IRDAI Ind-AS 117 insurer seams onto non-insurer companies
        if resolved.companies and not has_insurer_co and ("irdai" in seam_blob or "ind-as 117" in seam_blob or "ind_as_117" in seam_blob):
            continue
        # Defer Ind-AS 116 lease seam unless company is lease_heavy (checked dynamically after lease_share > 20% too)
        if resolved.companies and not has_lease_heavy_co and ("ind-as 116" in seam_blob or "ind_as_116" in seam_blob):
            continue
        if rule:
            entry = f"{title}: {rule}" if title else rule
            if entry not in methodology_warnings:
                methodology_warnings.append(entry)

    # Surface PIT structural breaks, accounting regime breaks, and audit-qualification events
    for ev in events or []:
        ev_cat = str(ev.get("category") or "")
        if ev_cat in ("structural_break", "accounting_regime_break", "forensic_audit", "auditor_change", "regulatory_order", "pledge_invocation"):
            ev_dt = ev.get("event_date")
            ev_dt_s = ev_dt.isoformat() if isinstance(ev_dt, date) else str(ev_dt or "")
            entry = f"[{ev_cat}] {ev.get('company_id')} ({ev_dt_s}) — {ev.get('title')}: {ev.get('summary') or ''}".strip()
            if entry not in methodology_warnings:
                methodology_warnings.append(entry)

    # 3. Emit Screen SQL facts if this is a Screen query
    for srow in screen_rows or []:
        _add_fact(
            source="sql",
            company_id=str(srow["company_id"]),
            metric=str(srow["line_item"]),
            period=str(srow["period"]),
            basis=srow["basis"],
            value=float(srow["value"]),
            unit=str(srow["unit"]),
            accounting_standard=srow.get("accounting_standard"),
            source_doc_id=srow.get("source_doc_id"),
            available_from=srow.get("available_from"),
        )

    # 4. Emit Shareholding (Reg-31) facts when requested OR on deep report/research lanes
    shp_metrics = (
        {"promoter_pct", "pledged_pct", "fii_pct", "dii_pct"}
        if lane in ("report", "research")
        else (req_metrics & {"promoter_pct", "pledged_pct", "fii_pct", "dii_pct"})
    )
    if shp_metrics:
        for cid in resolved.company_ids:
            shp = shareholding_data.get(cid)
            if not shp:
                continue
            basis = resolved.basis_by_company.get(cid, "consolidated")
            for sm in sorted(shp_metrics):
                val = shp.get(sm)
                if val is not None:
                    _add_fact(
                        source="sql",
                        company_id=cid,
                        metric=sm,
                        period=str(shp["quarter"]),
                        basis=basis,
                        value=float(val),
                        unit="pct",
                        source_doc_id=shp.get("source_doc_id"),
                        available_from=shp.get("available_from"),
                    )
            if (lane in ("report", "research") or "free_float_pct" in req_metrics) and shp.get("promoter_pct") is not None:
                ff_val = max(0.0, round(100.0 - float(shp["promoter_pct"]), 2))
                _add_fact(
                    source="calc",
                    company_id=cid,
                    metric="free_float_pct",
                    period=str(shp["quarter"]),
                    basis=basis,
                    value=ff_val,
                    unit="pct",
                    status="computed",
                    inputs=[f"{cid}:promoter_pct:{shp['quarter']}:{basis}"],
                )
            shp_hist = (shareholding_history or {}).get(cid) or []
            if (lane in ("report", "research") or "pledged_pct_3y_delta" in req_metrics) and len(shp_hist) >= 2:
                p_new = shp_hist[0].get("pledged_pct")
                p_old = shp_hist[-1].get("pledged_pct")
                if p_new is not None and p_old is not None:
                    p_delta = round(float(p_new) - float(p_old), 2)
                    span_q = f"{shp_hist[-1].get('quarter')}..{shp_hist[0].get('quarter')}"
                    _add_fact(
                        source="calc",
                        company_id=cid,
                        metric="pledged_pct_3y_delta",
                        period=span_q,
                        basis=basis,
                        value=p_delta,
                        unit="pct",
                        status="computed",
                        inputs=[f"{cid}:pledged_pct:{span_q}:{basis}"],
                    )

    # 5. Deterministic Calculated Metrics (Market Cap, P/E, P/B, EV/EBITDA, Margins, FCF)
    for cid in resolved.company_ids:
        co = resolved.companies.get(cid)
        basis = resolved.basis_by_company.get(cid, co.default_basis if co else "consolidated")
        md = market_data.get(cid)
        mcap_fact: ComputeFact | None = None

        # Surface NSE Trade-for-Trade / Surveillance (`BE` / `BZ` / `ST`) alerts whenever present in market_data
        if md:
            md_series = str(md.get("series") or "EQ").upper()
            if md_series in ("BE", "BZ", "ST"):
                surv_msg = (
                    f"NSE Microstructure Surveillance Alert ({cid}): trading in `{md_series}` "
                    "Trade-for-Trade / surveillance segment (no intraday netting, tighter circuit bands)."
                )
                if surv_msg not in methodology_warnings:
                    methodology_warnings.append(surv_msg)

        # Compute Market Cap = adj_close (INR/share) * adjusted_shares_crore -> INR Crores
        if md and md.get("adj_close") is not None and (
            req_metrics
            & {
                "adj_close",
                "market_cap",
                "pe_ttm",
                "adjusted_pe_ttm",
                "pb_ratio",
                "bank_core_p_abv",
                "ev_to_ebitda_reported",
                "ev_to_ebitda_pre_ind_as_116",
                "sotp",
                "reverse_dcf_fcf",
                "wacc_inr_pct",
            }
            or lane in ("report", "research")
            or (lane == "lookup" and not req_metrics)
        ):
            trade_dt = md["trade_date"]
            price_period = trade_dt.isoformat() if isinstance(trade_dt, date) else as_of.isoformat()
            price_fact = _add_fact(
                source="sql",
                company_id=cid,
                metric="adj_close",
                period=price_period,
                basis=basis,
                value=float(md["adj_close"]),
                unit="inr_per_share",
                available_from=trade_dt if isinstance(trade_dt, date) else as_of,
            )
            if md.get("adjusted_shares_crore") is not None:
                shares_fact = _add_fact(
                    source="sql",
                    company_id=cid,
                    metric="adjusted_shares_outstanding",
                    period=price_period,
                    basis=basis,
                    value=float(md["adjusted_shares_crore"]),
                    unit="shares_crore",
                    source_doc_id=md.get("shares_source_doc_id"),
                    available_from=md.get("shares_available_from"),
                )
                mcap_dec = _dec(md["adj_close"]) * _dec(md["adjusted_shares_crore"])
                mcap_fact = _add_fact(
                    source="calc",
                    company_id=cid,
                    metric="market_cap",
                    period=price_period,
                    basis=basis,
                    value=float(mcap_dec.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)),
                    unit="inr_crore",
                    status="computed",
                    inputs=[price_fact.canonical_key, shares_fact.canonical_key],
                )

        # Helper to guard against dividing current spot Market Cap by stale explicit historical FY periods
        def _is_stale_explicit_period(
            f_obj: ComputeFact, _md: dict[str, Any] | None = md
        ) -> bool:
            if not resolved.resolved_periods or not _md or not isinstance(_md.get("trade_date"), date):
                return False
            if f_obj.period_end is None:
                return False
            # Allow current/recent FYs within ~15 months of spot trade_date; block > 540 days old explicit periods
            return (_md["trade_date"] - f_obj.period_end).days > 540

        # Detect active demerger structural breaks within the trailing 12M window so post-demerger
        # stub Market Cap is never silently divided by pre-demerger combined-entity earnings ([HIGH-06]).
        co_demerger_dates = _extract_demerger_dates(cid, events, as_of)

        def _straddles_demerger(
            period_facts: list[ComputeFact],
            _demergers: list[date] = co_demerger_dates,
            _md: dict[str, Any] | None = md,
        ) -> date | None:
            p_ends = [f.period_end for f in period_facts if isinstance(f.period_end, date)]
            mcap_dt = (
                _md["trade_date"]
                if isinstance(_md, dict) and isinstance(_md.get("trade_date"), date)
                else as_of
            )
            return _period_ends_straddle_demerger(p_ends, _demergers, mcap_dt)

        # Compute P/E (contiguous 4Q TTM, or annual FY fallback with 15M annualization)
        if mcap_fact is not None and ("pe_ttm" in req_metrics or lane in ("report", "research")):
            pat_q = [
                f
                for f in facts
                if f.company_id == cid
                and f.metric == "attributable_pat"
                and f.period.upper().startswith("Q")
                and f.value is not None
            ]
            pat_fy = [
                f
                for f in facts
                if f.company_id == cid
                and f.metric == "attributable_pat"
                and f.period.upper().startswith("FY")
                and f.value is not None
            ]
            pe_denom: Decimal | None = None
            pe_period = ""
            pe_inputs: list[str] = [mcap_fact.canonical_key]
            if len(pat_q) >= 4 and _are_four_consecutive_quarters(pat_q[:4]):
                top4 = pat_q[:4]
                demerg_dt = _straddles_demerger(top4)
                if demerg_dt is not None:
                    methodology_warnings.append(
                        f"Demerger Valuation Seam ({cid}): skipped trailing 4Q TTM P/E because "
                        f"quarters straddle the {demerg_dt.isoformat()} demerger structural break "
                        "(post-demerger stub Market Cap cannot be divided by pre-demerger combined earnings)."
                    )
                else:
                    pe_denom = sum((_dec(f.value or 0) for f in top4), Decimal(0))
                    pe_period = f"TTM({top4[0].period})"
                    pe_inputs.extend(f.canonical_key for f in top4)
            elif pat_fy:
                if _is_stale_explicit_period(pat_fy[0]):
                    methodology_warnings.append(
                        f"Valuation Alignment Guard ({cid}): skipped computing spot P/E by dividing "
                        f"{mcap_fact.period} Market Cap by historical {pat_fy[0].period} PAT; pass "
                        "`--as-of` matching the historical period end for historical P/E."
                    )
                elif (demerg_dt := _straddles_demerger([pat_fy[0]])) is not None:
                    methodology_warnings.append(
                        f"Demerger Valuation Seam ({cid}): skipped spot P/E against pre-demerger "
                        f"{pat_fy[0].period} combined PAT (demerger effective {demerg_dt.isoformat()}); "
                        "await post-demerger continuing-operations results."
                    )
                else:
                    if len(pat_q) >= 4:
                        methodology_warnings.append(
                            f"{cid} quarterly PAT series had non-contiguous gaps; fell back to {pat_fy[0].period} for P/E."
                        )
                    fy_f = pat_fy[0]
                    raw_fy_pat = _dec(fy_f.value or 0)
                    # Non-12M transitional FYs (e.g., 15M) are annualized to 12M equivalent.
                    if fy_f.period_months and fy_f.period_months != 12:
                        pe_denom = raw_fy_pat * Decimal(12) / Decimal(fy_f.period_months)
                        methodology_warnings.append(
                            f"Annualized {cid} {fy_f.period} ({fy_f.period_months}M transitional FY) to 12M equivalent for P/E."
                        )
                    else:
                        pe_denom = raw_fy_pat
                    pe_period = fy_f.period
                    pe_inputs.append(fy_f.canonical_key)

            if pe_denom is not None:
                if pe_denom > 0:
                    pe_val = (_dec(mcap_fact.value or 0) / pe_denom).quantize(
                        Decimal("0.01"), rounding=ROUND_HALF_UP
                    )
                    _add_fact(
                        source="calc",
                        company_id=cid,
                        metric="pe_ttm",
                        period=pe_period,
                        basis=basis,
                        value=float(pe_val),
                        unit="ratio",
                        status="computed",
                        inputs=pe_inputs,
                    )
                else:
                    _add_fact(
                        source="calc",
                        company_id=cid,
                        metric="pe_ttm",
                        period=pe_period,
                        basis=basis,
                        value=None,
                        unit="ratio",
                        status="nm_negative_denom",
                        inputs=pe_inputs,
                    )

        # Compute Adjusted P/E (ex-tax-effected exceptional items) if requested
        if mcap_fact is not None and "adjusted_pe_ttm" in req_metrics:
            adj_q = [
                f
                for f in facts
                if f.company_id == cid
                and f.metric == "adjusted_attributable_pat"
                and f.period.upper().startswith("Q")
                and f.value is not None
            ]
            adj_fy = [
                f
                for f in facts
                if f.company_id == cid
                and f.metric == "adjusted_attributable_pat"
                and f.period.upper().startswith("FY")
                and f.value is not None
            ]
            adj_denom: Decimal | None = None
            adj_period = ""
            adj_inputs: list[str] = [mcap_fact.canonical_key]
            if len(adj_q) >= 4 and _are_four_consecutive_quarters(adj_q[:4]):
                top4_adj = adj_q[:4]
                adj_denom = sum((_dec(f.value or 0) for f in top4_adj), Decimal(0))
                adj_period = f"TTM({top4_adj[0].period})"
                adj_inputs.extend(f.canonical_key for f in top4_adj)
            elif adj_fy:
                if _is_stale_explicit_period(adj_fy[0]):
                    methodology_warnings.append(
                        f"Valuation Alignment Guard ({cid}): skipped computing spot Adjusted P/E by dividing "
                        f"{mcap_fact.period} Market Cap by historical {adj_fy[0].period} Adjusted PAT."
                    )
                else:
                    fy_a = adj_fy[0]
                    raw_adj = _dec(fy_a.value or 0)
                    if fy_a.period_months and fy_a.period_months != 12:
                        adj_denom = raw_adj * Decimal(12) / Decimal(fy_a.period_months)
                    else:
                        adj_denom = raw_adj
                    adj_period = fy_a.period
                    adj_inputs.append(fy_a.canonical_key)

            if adj_denom is not None:
                if adj_denom > 0:
                    adj_pe = (_dec(mcap_fact.value or 0) / adj_denom).quantize(
                        Decimal("0.01"), rounding=ROUND_HALF_UP
                    )
                    _add_fact(
                        source="calc",
                        company_id=cid,
                        metric="adjusted_pe_ttm",
                        period=adj_period,
                        basis=basis,
                        value=float(adj_pe),
                        unit="ratio",
                        status="computed",
                        inputs=adj_inputs,
                    )
                else:
                    _add_fact(
                        source="calc",
                        company_id=cid,
                        metric="adjusted_pe_ttm",
                        period=adj_period,
                        basis=basis,
                        value=None,
                        unit="ratio",
                        status="nm_negative_denom",
                        inputs=adj_inputs,
                    )

        # Compute P/B if requested or on report/research lanes
        if mcap_fact is not None and ("pb_ratio" in req_metrics or lane in ("report", "research")):
            nw_candidates = [
                f for f in facts if f.company_id == cid and f.metric == "attributable_net_worth"
            ]
            if nw_candidates:
                nw_f = nw_candidates[0]
                if _is_stale_explicit_period(nw_f):
                    methodology_warnings.append(
                        f"Valuation Alignment Guard ({cid}): skipped computing spot P/B against historical "
                        f"{nw_f.period} net worth; pass `--as-of` matching the historical period."
                    )
                elif nw_f.value is not None and nw_f.value > 0:
                    pb_val = (_dec(mcap_fact.value or 0) / _dec(nw_f.value)).quantize(
                        Decimal("0.01"), rounding=ROUND_HALF_UP
                    )
                    _add_fact(
                        source="calc",
                        company_id=cid,
                        metric="pb_ratio",
                        period=nw_f.period,
                        basis=basis,
                        value=float(pb_val),
                        unit="ratio",
                        status="computed",
                        inputs=[mcap_fact.canonical_key, nw_f.canonical_key],
                    )
                else:
                    _add_fact(
                        source="calc",
                        company_id=cid,
                        metric="pb_ratio",
                        period=nw_f.period,
                        basis=basis,
                        value=None,
                        unit="ratio",
                        status="nm_negative_denom",
                        inputs=[mcap_fact.canonical_key, nw_f.canonical_key],
                    )

        # Compute Paired Ind-AS 116 EV/EBITDA for non-BFSI companies without NBFC subsidiary.
        # Consolidated EV/EBITDA is hard-blocked when has_nbfc_subsidiary=True because
        # lending liabilities cannot be netted/added like industrial debt (route to SOTP).
        ev_allowed = (
            co is None
            or (
                co.company_type == "non_financial"
                and not (co.has_nbfc_subsidiary and basis == "consolidated")
            )
        )
        want_ev = bool(
            req_metrics & {"ev_to_ebitda_reported", "ev_to_ebitda_pre_ind_as_116", "reverse_dcf_fcf"}
            or lane in ("report", "research")
        )
        computed_ev_val: Decimal | None = None
        if mcap_fact is not None and want_ev and ev_allowed:
            eb_q = [
                f
                for f in facts
                if f.company_id == cid
                and f.metric == "reported_ebitda"
                and f.period.upper().startswith("Q")
                and f.value is not None
            ]
            eb_fy = [
                f
                for f in facts
                if f.company_id == cid
                and f.metric == "reported_ebitda"
                and f.period.upper().startswith("FY")
                and f.value is not None
            ]
            eb_denom: Decimal | None = None
            eb_period = ""
            ev_inputs: list[str] = [mcap_fact.canonical_key]
            if len(eb_q) >= 4 and _are_four_consecutive_quarters(eb_q[:4]):
                top4_eb = eb_q[:4]
                demerg_eb_dt = _straddles_demerger(top4_eb)
                if demerg_eb_dt is not None:
                    methodology_warnings.append(
                        f"Demerger Valuation Seam ({cid}): skipped trailing 4Q TTM EV/EBITDA because "
                        f"quarters straddle the {demerg_eb_dt.isoformat()} demerger structural break."
                    )
                else:
                    eb_denom = sum((_dec(f.value or 0) for f in top4_eb), Decimal(0))
                    eb_period = f"TTM({top4_eb[0].period})"
                    ev_inputs.extend(f.canonical_key for f in top4_eb)
            elif eb_fy:
                if _is_stale_explicit_period(eb_fy[0]):
                    methodology_warnings.append(
                        f"Valuation Alignment Guard ({cid}): skipped computing spot EV/EBITDA against historical "
                        f"{eb_fy[0].period} EBITDA; pass `--as-of` matching the historical period."
                    )
                elif (demerg_eb_dt := _straddles_demerger([eb_fy[0]])) is not None:
                    methodology_warnings.append(
                        f"Demerger Valuation Seam ({cid}): skipped spot EV/EBITDA against pre-demerger "
                        f"{eb_fy[0].period} combined EBITDA (demerger effective {demerg_eb_dt.isoformat()})."
                    )
                else:
                    if len(eb_q) >= 4:
                        methodology_warnings.append(
                            f"{cid} quarterly EBITDA series had non-contiguous gaps; fell back to {eb_fy[0].period} for EV/EBITDA."
                        )
                    raw_eb = _dec(eb_fy[0].value or 0)
                    if eb_fy[0].period_months and eb_fy[0].period_months != 12:
                        eb_denom = raw_eb * Decimal(12) / Decimal(eb_fy[0].period_months)
                        methodology_warnings.append(
                            f"Annualized {cid} {eb_fy[0].period} ({eb_fy[0].period_months}M transitional FY) to 12M equivalent for EV/EBITDA."
                        )
                    else:
                        eb_denom = raw_eb
                    eb_period = eb_fy[0].period
                    ev_inputs.append(eb_fy[0].canonical_key)

            # Pin ALL EV balance-sheet line items to a single coherent balance-sheet `period_end`
            # (`ev_bs_fmap`) so interim H1 debt never mixes with prior FY cash/investments/leases ([HIGH-01]).
            _EV_BS_ANCHOR_ITEMS = (
                "total_debt_incl_leases",
                "financial_debt_ex_leases",
                "cash_and_cash_equivalents",
                "attributable_net_worth",
            )
            ev_bs_candidates: list[tuple[date, int, str, dict[str, ComputeFact]]] = []
            for (fcid_b, fper_b, fbas_b), fm_b in facts_by_co_period.items():
                if fcid_b != cid or fbas_b != basis:
                    continue
                if any(k in fm_b and fm_b[k].value is not None for k in _EV_BS_ANCHOR_ITEMS):
                    sample_b = next(
                        (fm_b[k] for k in _EV_BS_ANCHOR_ITEMS if k in fm_b and fm_b[k].value is not None),
                        next(iter(fm_b.values())),
                    )
                    ev_bs_candidates.append(
                        (
                            sample_b.period_end or date.min,
                            1 if fper_b.upper().startswith("FY") else 0,
                            fper_b,
                            fm_b,
                        )
                    )
            ev_bs_candidates.sort(key=lambda t: (t[0], t[1]), reverse=True)
            ev_bs_fmap: dict[str, ComputeFact] = ev_bs_candidates[0][3] if ev_bs_candidates else {}

            def _latest_bs_val(
                metric_name: str,
                company_id: str = cid,
                _pinned_cid: str = cid,
                _pinned_fmap: dict[str, ComputeFact] = ev_bs_fmap,
            ) -> tuple[Decimal, str | None]:
                if company_id == _pinned_cid and _pinned_fmap:
                    f_pinned = _pinned_fmap.get(metric_name)
                    if f_pinned is not None and f_pinned.value is not None:
                        return _dec(f_pinned.value or 0), f_pinned.canonical_key
                    return Decimal(0), None
                for f in facts_by_co_metric.get((company_id, metric_name), ()):
                    if f.value is not None:
                        return _dec(f.value or 0), f.canonical_key
                return Decimal(0), None

            if eb_denom is not None:
                debt_v, debt_k = _latest_bs_val("total_debt_incl_leases")
                fin_debt_v, fin_debt_k = _latest_bs_val("financial_debt_ex_leases")
                lease_liab_v, _ = _latest_bs_val("lease_liabilities")
                book_mi_v, mi_k = _latest_bs_val("minority_interest")
                mi_v = book_mi_v
                # Use live market value of listed subsidiaries' NCI when consolidated listed subs exist,
                # while preserving unlisted subsidiaries' book NCI (`max(book_mi, mkt_nci)` or residual
                # unlisted book NCI when `book_nci_inr_crore` is provided) so unlisted NCI is never zeroed ([HIGH-01]).
                co_cons_listed_subs = [
                    h
                    for h in (entity_holdings or [])
                    if str(h.get("parent_company_id")) == cid
                    and bool(h.get("is_consolidated", True))
                    and h.get("subsidiary_company_id")
                ]
                mkt_nci_total = Decimal(0)
                listed_book_nci_total = Decimal(0)
                has_listed_book_nci = False
                sub_mkt_map = subsidiary_market_data or {}
                for h_sub in co_cons_listed_subs:
                    scid = str(h_sub["subsidiary_company_id"])
                    smd = sub_mkt_map.get(scid)
                    stake = _dec(h_sub.get("stake_pct") or h_sub.get("ownership_pct") or 0)
                    if (
                        smd
                        and smd.get("adj_close") is not None
                        and smd.get("adjusted_shares_crore") is not None
                        and Decimal(0) < stake < Decimal(100)
                    ):
                        sub_mcap = _dec(smd["adj_close"]) * _dec(smd["adjusted_shares_crore"])
                        mkt_nci_total += sub_mcap * (Decimal(100) - stake) / Decimal(100)
                        if h_sub.get("book_nci_inr_crore") is not None:
                            has_listed_book_nci = True
                            listed_book_nci_total += _dec(h_sub["book_nci_inr_crore"])
                if mkt_nci_total > 0:
                    if has_listed_book_nci:
                        residual_unlisted_nci = max(Decimal(0), book_mi_v - listed_book_nci_total)
                        mi_v = (mkt_nci_total + residual_unlisted_nci).quantize(
                            Decimal("0.01"), rounding=ROUND_HALF_UP
                        )
                    else:
                        mi_v = max(book_mi_v, mkt_nci_total).quantize(
                            Decimal("0.01"), rounding=ROUND_HALF_UP
                        )
                    methodology_warnings.append(
                        f"Enterprise Value NCI Valuation ({cid}): valued consolidated listed subsidiaries' "
                        "minority interest at live market capitalization (preserving floor/residual book NCI for unlisted subsidiaries)."
                    )
                pref_v, pref_k = _latest_bs_val("preference_capital")
                cash_v, cash_k = _latest_bs_val("cash_and_cash_equivalents")
                cinv_v, cinv_k = _latest_bs_val("current_investments")
                obank_v, obank_k = _latest_bs_val("other_bank_balances")
                assoc_v, assoc_k = _latest_bs_val("associates_investments")
                for k in (debt_k, mi_k, pref_k, cash_k, cinv_k, obank_k, assoc_k):
                    if k:
                        ev_inputs.append(k)
                # EV = MCap + Total Debt + Minority Interest + Pref Capital
                #      - (Cash + Current Investments + Other Bank Balances + Associates)
                ev_val = (
                    _dec(mcap_fact.value or 0)
                    + debt_v
                    + mi_v
                    + pref_v
                    - cash_v
                    - cinv_v
                    - obank_v
                    - assoc_v
                )
                computed_ev_val = ev_val
                if eb_denom > 0:
                    ev_eb_ratio = (ev_val / eb_denom).quantize(
                        Decimal("0.01"), rounding=ROUND_HALF_UP
                    )
                    _add_fact(
                        source="calc",
                        company_id=cid,
                        metric="ev_to_ebitda_reported",
                        period=eb_period,
                        basis=basis,
                        value=float(ev_eb_ratio),
                        unit="ratio",
                        status="computed",
                        inputs=ev_inputs,
                    )
                else:
                    _add_fact(
                        source="calc",
                        company_id=cid,
                        metric="ev_to_ebitda_reported",
                        period=eb_period,
                        basis=basis,
                        value=None,
                        unit="ratio",
                        status="nm_negative_denom",
                        inputs=ev_inputs,
                    )

                # Paired Pre-Ind-AS 116 EV/EBITDA when leases are material (>20% of debt) or requested
                if (
                    debt_v > 0
                    and lease_liab_v > 0
                    and (
                        lane in ("report", "research")
                        or (co and co.analysis_archetype == "lease_heavy")
                        or "lease_share_of_debt_pct" in req_metrics
                    )
                ):
                    l_share = ((lease_liab_v / debt_v) * Decimal(100)).quantize(
                        Decimal("0.01"), rounding=ROUND_HALF_UP
                    )
                    _add_fact(
                        source="calc",
                        company_id=cid,
                        metric="lease_share_of_debt_pct",
                        period=eb_period,
                        basis=basis,
                        value=float(l_share),
                        unit="pct",
                        status="computed",
                        inputs=ev_inputs,
                    )
                lease_material = debt_v > 0 and (lease_liab_v / debt_v) > Decimal("0.20")
                if (
                    lease_material
                    or (co and co.analysis_archetype == "lease_heavy")
                    or "ev_to_ebitda_pre_ind_as_116" in req_metrics
                ):
                    if lease_material:
                        methodology_warnings.append(
                            f"Ind-AS 116 Lease Materiality ({cid}): lease liabilities exceed 20% of total debt; "
                            "pair EV_incl_leases/Reported_EBITDA with EV_ex_leases/Pre-Ind-AS-116 Cash EBITDA."
                        )
                    # Duration-matched Pre-Ind-AS 116 Cash EBITDA: strictly prefer 12M annual
                    # `lease_payments` against 12M EBITDA; if only a 6M H1 cash-flow figure exists,
                    # annualize (`* 12 / period_months`) with a warning rather than subtracting 6M from 12M!
                    lp_cands = [
                        f
                        for f in facts
                        if f.company_id == cid and f.metric == "lease_payments" and f.value is not None
                    ]
                    lp_annual = [f for f in lp_cands if f.period.upper().startswith("FY")]
                    lp_chosen = lp_annual[0] if lp_annual else (lp_cands[0] if lp_cands else None)
                    if lp_chosen is not None and lp_chosen.value is not None:
                        lp_abs = abs(_dec(lp_chosen.value))
                        lp_months = lp_chosen.period_months or (
                            6 if lp_chosen.period.upper().startswith("H") else 12
                        )
                        if lp_months != 12:
                            lp_abs = (lp_abs * Decimal(12)) / Decimal(lp_months)
                            methodology_warnings.append(
                                f"Annualized {cid} {lp_chosen.period} ({lp_months}M) lease cash outflows to 12M "
                                "equivalent before computing Pre-Ind-AS 116 Cash EBITDA."
                            )
                        pre_116_eb = eb_denom - lp_abs
                        ex_lease_debt = fin_debt_v if fin_debt_k else max(Decimal(0), debt_v - lease_liab_v)
                        ev_ex_val = (
                            _dec(mcap_fact.value or 0)
                            + ex_lease_debt
                            + mi_v
                            + pref_v
                            - cash_v
                            - cinv_v
                            - obank_v
                            - assoc_v
                        )
                        if pre_116_eb > 0:
                            pre_ratio = (ev_ex_val / pre_116_eb).quantize(
                                Decimal("0.01"), rounding=ROUND_HALF_UP
                            )
                            _add_fact(
                                source="calc",
                                company_id=cid,
                                metric="ev_to_ebitda_pre_ind_as_116",
                                period=eb_period,
                                basis=basis,
                                value=float(pre_ratio),
                                unit="ratio",
                                status="computed",
                                inputs=ev_inputs + [lp_chosen.canonical_key],
                            )

        # Build ordered annual map per company so ROE / ROCE / ROIC use 2-point average
        # capital whenever prior-year (`t-1`) BS exists, and Beneish M-Score has `(FY_t, FY_{t-1})`.
        co_annual_keys: list[tuple[date, str, str, dict[str, ComputeFact]]] = []
        for (fcid, period, fbasis), fmap in facts_by_co_period.items():
            if fcid == cid and fbasis == basis and period.upper().startswith("FY"):
                sample_f = next(iter(fmap.values()))
                co_annual_keys.append(
                    (sample_f.period_end or date.min, period, fbasis, fmap)
                )
        co_annual_keys.sort(key=lambda t: t[0])
        prior_annual_fmap: dict[str, dict[str, ComputeFact]] = {}
        for idx in range(1, len(co_annual_keys)):
            prior_annual_fmap[co_annual_keys[idx][1]] = co_annual_keys[idx - 1][3]

        # Compute EBITDA Margin, PAT Margin, FCF, ROCE, ROIC, ROE, CCC, Other Income % PBT
        latest_roic_ex_gw: float | None = None
        latest_fy_fcf: ComputeFact | None = None
        for (fcid, period, fbasis), fmap in facts_by_co_period.items():
            if fcid != cid:
                continue
            rev_f = fmap.get("revenue_from_ops")
            if ("ebitda_margin_pct" in req_metrics or lane in ("report", "research")) and rev_f and "reported_ebitda" in fmap:
                eb_f = fmap["reported_ebitda"]
                if rev_f.value and rev_f.value > 0 and eb_f.value is not None:
                    margin = ((_dec(eb_f.value) / _dec(rev_f.value)) * Decimal(100)).quantize(
                        Decimal("0.01"), rounding=ROUND_HALF_UP
                    )
                    _add_fact(
                        source="calc",
                        company_id=cid,
                        metric="ebitda_margin_pct",
                        period=period,
                        basis=fbasis,  # type: ignore[arg-type]
                        value=float(margin),
                        unit="pct",
                        status="computed",
                        inputs=[eb_f.canonical_key, rev_f.canonical_key],
                    )
            if ("pat_margin_pct" in req_metrics or lane in ("report", "research")) and rev_f and "attributable_pat" in fmap:
                pat_f = fmap["attributable_pat"]
                if rev_f.value and rev_f.value > 0 and pat_f.value is not None:
                    margin = ((_dec(pat_f.value) / _dec(rev_f.value)) * Decimal(100)).quantize(
                        Decimal("0.01"), rounding=ROUND_HALF_UP
                    )
                    _add_fact(
                        source="calc",
                        company_id=cid,
                        metric="pat_margin_pct",
                        period=period,
                        basis=fbasis,  # type: ignore[arg-type]
                        value=float(margin),
                        unit="pct",
                        status="computed",
                        inputs=[pat_f.canonical_key, rev_f.canonical_key],
                    )
            capex_dep_val: float | None = None
            if "capex" in fmap and "depreciation" in fmap:
                capex_f, dep_f = fmap["capex"], fmap["depreciation"]
                if capex_f.value is not None and dep_f.value and dep_f.value > 0:
                    cd_dec = (abs(_dec(capex_f.value)) / _dec(dep_f.value)).quantize(
                        Decimal("0.01"), rounding=ROUND_HALF_UP
                    )
                    capex_dep_val = float(cd_dec)
                    if "capex_to_depreciation" in req_metrics or lane in ("report", "research"):
                        _add_fact(
                            source="calc",
                            company_id=cid,
                            metric="capex_to_depreciation",
                            period=period,
                            basis=fbasis,  # type: ignore[arg-type]
                            value=capex_dep_val,
                            unit="ratio",
                            status="computed",
                            inputs=[capex_f.canonical_key, dep_f.canonical_key],
                        )
            if ("fcf" in req_metrics or lane in ("report", "research") or "reverse_dcf_fcf" in req_metrics) and "cfo" in fmap and "capex" in fmap:
                cfo_f = fmap["cfo"]
                capex_f = fmap["capex"]
                if cfo_f.value is not None and capex_f.value is not None:
                    fcf_dec = (_dec(cfo_f.value) - abs(_dec(capex_f.value))).quantize(
                        Decimal("0.01"), rounding=ROUND_HALF_UP
                    )
                    fcf_ctx = {"capex_to_depreciation": capex_dep_val} if capex_dep_val is not None else None
                    fcf_fact = _add_fact(
                        source="calc",
                        company_id=cid,
                        metric="fcf",
                        period=period,
                        basis=fbasis,  # type: ignore[arg-type]
                        value=float(fcf_dec),
                        unit="inr_crore",
                        status="computed",
                        inputs=[cfo_f.canonical_key, capex_f.canonical_key],
                        context_metrics=fcf_ctx,
                    )
                    if period.upper().startswith("FY") and latest_fy_fcf is None:
                        latest_fy_fcf = fcf_fact
            # P1 Institutional Ratios: ROCE (Operating EBIT), ROIC (ex-Other Income), ROE,
            # Interest Coverage, D/E ex-leases, Effective Tax Rate, CFO/EBITDA, Other Income % PBT,
            # Cash Conversion Cycle (CCC), Bank CD & Cost/Income
            co_blocked = blocked_by_company.get(cid, set())
            is_annual_period = period.upper().startswith("FY")
            prev_fmap = prior_annual_fmap.get(period) if is_annual_period else None

            if (
                is_annual_period
                and ("roce_ebit" in req_metrics or lane in ("report", "research"))
                and "roce_ebit" not in co_blocked
                and "operating_ebit" in fmap
                and "attributable_net_worth" in fmap
            ):
                ebit_f = fmap["operating_ebit"]
                nw_f = fmap["attributable_net_worth"]
                debt_f = fmap.get("total_debt_incl_leases")
                mi_f = fmap.get("minority_interest")
                pref_f = fmap.get("preference_capital")
                if ebit_f.value is not None and nw_f.value is not None:
                    ebit_num = _dec(ebit_f.value)
                    if ebit_f.period_months and ebit_f.period_months != 12:
                        ebit_num = ebit_num * Decimal(12) / Decimal(ebit_f.period_months)
                        methodology_warnings.append(
                            f"Annualized {cid} {period} ({ebit_f.period_months}M transitional FY) Operating EBIT for ROCE."
                        )
                    # Consolidated pre-NCI Operating EBIT belongs to Parent Equity + NCI + Pref + Debt
                    ce_end = (
                        _dec(nw_f.value)
                        + (_dec(mi_f.value) if mi_f and mi_f.value else Decimal(0))
                        + (_dec(pref_f.value) if pref_f and pref_f.value else Decimal(0))
                        + (_dec(debt_f.value) if debt_f and debt_f.value else Decimal(0))
                    )
                    cap_emp = ce_end
                    if prev_fmap and "attributable_net_worth" in prev_fmap and prev_fmap["attributable_net_worth"].value is not None:
                        ce_prev = (
                            _dec(prev_fmap["attributable_net_worth"].value)
                            + (_dec(prev_fmap["minority_interest"].value) if "minority_interest" in prev_fmap and prev_fmap["minority_interest"].value else Decimal(0))
                            + (_dec(prev_fmap["preference_capital"].value) if "preference_capital" in prev_fmap and prev_fmap["preference_capital"].value else Decimal(0))
                            + (_dec(prev_fmap["total_debt_incl_leases"].value) if "total_debt_incl_leases" in prev_fmap and prev_fmap["total_debt_incl_leases"].value else Decimal(0))
                        )
                        cap_emp = (ce_end + ce_prev) / Decimal(2)
                    if cap_emp > 0:
                        roce_val = ((ebit_num / cap_emp) * Decimal(100)).quantize(
                            Decimal("0.01"), rounding=ROUND_HALF_UP
                        )
                        _add_fact(
                            source="calc",
                            company_id=cid,
                            metric="roce_ebit",
                            period=period,
                            basis=fbasis,  # type: ignore[arg-type]
                            value=float(roce_val),
                            unit="pct",
                            status="computed",
                            inputs=[
                                k
                                for k in (
                                    ebit_f.canonical_key,
                                    nw_f.canonical_key,
                                    mi_f.canonical_key if mi_f else None,
                                    pref_f.canonical_key if pref_f else None,
                                    debt_f.canonical_key if debt_f else None,
                                )
                                if k
                            ],
                        )
            if (
                is_annual_period
                and (
                    req_metrics & {"roic_incl_goodwill", "roic_ex_goodwill", "reverse_dcf_fcf", "wacc_inr_pct"}
                    or lane in ("report", "research")
                )
                and (co is None or co.company_type == "non_financial")
                and "operating_ebit" in fmap
                and "attributable_net_worth" in fmap
            ):
                ebit_f = fmap["operating_ebit"]
                nw_f = fmap["attributable_net_worth"]
                if ebit_f.value is not None and nw_f.value is not None:
                    ebit_num = _dec(ebit_f.value)
                    if ebit_f.period_months and ebit_f.period_months != 12:
                        ebit_num = ebit_num * Decimal(12) / Decimal(ebit_f.period_months)
                    eff_tax = Decimal("0.2517")  # Sec 115BAA baseline when PBT <= 0 or missing
                    pbt_f, tax_f = fmap.get("pbt"), fmap.get("tax_expense")
                    if pbt_f and tax_f and pbt_f.value and pbt_f.value > 0 and tax_f.value is not None:
                        raw_etr = _dec(tax_f.value) / _dec(pbt_f.value)
                        eff_tax = min(max(raw_etr, Decimal(0)), Decimal("0.40"))
                    nopat = ebit_num * (Decimal(1) - eff_tax)

                    def _calc_ic(fm: dict[str, ComputeFact]) -> tuple[Decimal, Decimal]:
                        nw_v = _dec(fm["attributable_net_worth"].value or 0)
                        mi_v_l = _dec(fm["minority_interest"].value) if "minority_interest" in fm and fm["minority_interest"].value else Decimal(0)
                        pref_v_l = _dec(fm["preference_capital"].value) if "preference_capital" in fm and fm["preference_capital"].value else Decimal(0)
                        d_v = _dec(fm["total_debt_incl_leases"].value) if "total_debt_incl_leases" in fm and fm["total_debt_incl_leases"].value else Decimal(0)
                        c_tot = (
                            (_dec(fm["cash_and_cash_equivalents"].value) if "cash_and_cash_equivalents" in fm and fm["cash_and_cash_equivalents"].value else Decimal(0))
                            + (_dec(fm["current_investments"].value) if "current_investments" in fm and fm["current_investments"].value else Decimal(0))
                            + (_dec(fm["other_bank_balances"].value) if "other_bank_balances" in fm and fm["other_bank_balances"].value else Decimal(0))
                        )
                        assoc_v_l = _dec(fm["associates_investments"].value) if "associates_investments" in fm and fm["associates_investments"].value else Decimal(0)
                        rv = fm.get("revenue_from_ops")
                        op_c = (_dec(rv.value) * Decimal("0.02")) if rv and rv.value and rv.value > 0 else Decimal(0)
                        # Exclude excess cash AND equity-accounted associates (since NOPAT excludes associate share, [HIGH-03])
                        ic_in = nw_v + mi_v_l + pref_v_l + d_v - max(Decimal(0), c_tot - op_c) - assoc_v_l
                        gw_v = _dec(fm["goodwill"].value) if "goodwill" in fm and fm["goodwill"].value else Decimal(0)
                        return ic_in, ic_in - gw_v

                    ic_incl_end, ic_ex_end = _calc_ic(fmap)
                    if prev_fmap and "attributable_net_worth" in prev_fmap and prev_fmap["attributable_net_worth"].value is not None:
                        ic_incl_prev, ic_ex_prev = _calc_ic(prev_fmap)
                        ic_incl_gw = (ic_incl_end + ic_incl_prev) / Decimal(2)
                        ic_ex_gw = (ic_ex_end + ic_ex_prev) / Decimal(2)
                    else:
                        ic_incl_gw, ic_ex_gw = ic_incl_end, ic_ex_end

                    debt_f = fmap.get("total_debt_incl_leases")
                    mi_f = fmap.get("minority_interest")
                    pref_f = fmap.get("preference_capital")
                    cash_f = fmap.get("cash_and_cash_equivalents")
                    cinv_f = fmap.get("current_investments")
                    obank_f = fmap.get("other_bank_balances")
                    gw_f = fmap.get("goodwill")
                    roic_inputs = [
                        k
                        for k in (
                            ebit_f.canonical_key,
                            nw_f.canonical_key,
                            mi_f.canonical_key if mi_f else None,
                            pref_f.canonical_key if pref_f else None,
                            debt_f.canonical_key if debt_f else None,
                            cash_f.canonical_key if cash_f else None,
                            cinv_f.canonical_key if cinv_f else None,
                            obank_f.canonical_key if obank_f else None,
                        )
                        if k
                    ]
                    if "roic_incl_goodwill" in req_metrics or lane in ("report", "research"):
                        if ic_incl_gw > 0:
                            r_incl = ((nopat / ic_incl_gw) * Decimal(100)).quantize(
                                Decimal("0.01"), rounding=ROUND_HALF_UP
                            )
                            _add_fact(
                                source="calc",
                                company_id=cid,
                                metric="roic_incl_goodwill",
                                period=period,
                                basis=fbasis,  # type: ignore[arg-type]
                                value=float(r_incl),
                                unit="pct",
                                status="computed",
                                inputs=roic_inputs,
                            )
                        else:
                            _add_fact(
                                source="calc",
                                company_id=cid,
                                metric="roic_incl_goodwill",
                                period=period,
                                basis=fbasis,  # type: ignore[arg-type]
                                value=None,
                                unit="pct",
                                status="nm_negative_denom",
                                inputs=roic_inputs,
                            )
                    if "roic_ex_goodwill" in req_metrics or lane in ("report", "research") or "reverse_dcf_fcf" in req_metrics:
                        ex_inputs = roic_inputs + ([gw_f.canonical_key] if gw_f else [])
                        if ic_ex_gw > 0:
                            r_ex = ((nopat / ic_ex_gw) * Decimal(100)).quantize(
                                Decimal("0.01"), rounding=ROUND_HALF_UP
                            )
                            _add_fact(
                                source="calc",
                                company_id=cid,
                                metric="roic_ex_goodwill",
                                period=period,
                                basis=fbasis,  # type: ignore[arg-type]
                                value=float(r_ex),
                                unit="pct",
                                status="computed",
                                inputs=ex_inputs,
                            )
                            if latest_roic_ex_gw is None:
                                latest_roic_ex_gw = float(r_ex)
                        else:
                            _add_fact(
                                source="calc",
                                company_id=cid,
                                metric="roic_ex_goodwill",
                                period=period,
                                basis=fbasis,  # type: ignore[arg-type]
                                value=None,
                                unit="pct",
                                status="nm_negative_denom",
                                inputs=ex_inputs,
                            )
                    # RNOA (Return on Net Operating Assets) with negative-NOA guard (Spec §6.4.2 & §9.1)
                    if (
                        ("rnoa" in req_metrics or lane in ("report", "research"))
                        and "total_assets" in fmap
                        and "current_liabilities" in fmap
                    ):
                        def _calc_noa(fm: dict[str, ComputeFact]) -> Decimal:
                            # Nissim-Penman NOA reformulation ([HIGH-03]):
                            # Retain 2% of revenue as operating cash, exclude equity-accounted associates,
                            # and NEVER subtract short-term borrowings or current lease liabilities as
                            # operating liabilities (use financing-identity NIBOL on balanced Schedule III BS).
                            ta_v = _dec(fm["total_assets"].value or 0)
                            c_sum = (
                                (_dec(fm["cash_and_cash_equivalents"].value) if "cash_and_cash_equivalents" in fm and fm["cash_and_cash_equivalents"].value else Decimal(0))
                                + (_dec(fm["current_investments"].value) if "current_investments" in fm and fm["current_investments"].value else Decimal(0))
                                + (_dec(fm["other_bank_balances"].value) if "other_bank_balances" in fm and fm["other_bank_balances"].value else Decimal(0))
                            )
                            rv_n = fm.get("revenue_from_ops")
                            op_c_n = (_dec(rv_n.value) * Decimal("0.02")) if rv_n and rv_n.value and rv_n.value > 0 else Decimal(0)
                            excess_cash = max(Decimal(0), c_sum - op_c_n)
                            assoc_n = _dec(fm["associates_investments"].value) if "associates_investments" in fm and fm["associates_investments"].value else Decimal(0)
                            op_assets = ta_v - excess_cash - assoc_n
                            nw_n = _dec(fm["attributable_net_worth"].value) if "attributable_net_worth" in fm and fm["attributable_net_worth"].value is not None else None
                            mi_n = _dec(fm["minority_interest"].value) if "minority_interest" in fm and fm["minority_interest"].value else Decimal(0)
                            pref_n = _dec(fm["preference_capital"].value) if "preference_capital" in fm and fm["preference_capital"].value else Decimal(0)
                            debt_n = _dec(fm["total_debt_incl_leases"].value) if "total_debt_incl_leases" in fm and fm["total_debt_incl_leases"].value else Decimal(0)
                            if nw_n is not None and ta_v >= (nw_n + mi_n + pref_n + debt_n):
                                # Balanced Schedule III BS: NIBOL = Total Assets - Total Equity - Total Debt
                                op_liab = ta_v - (nw_n + mi_n + pref_n + debt_n)
                            else:
                                # Fallback for partial/imbalanced balance sheets: strip ST debt & current leases from CL
                                st_debt_n = _dec(fm["short_term_borrowings"].value) if "short_term_borrowings" in fm and fm["short_term_borrowings"].value else Decimal(0)
                                cur_lease_n = _dec(fm["lease_liabilities_current"].value) if "lease_liabilities_current" in fm and fm["lease_liabilities_current"].value else Decimal(0)
                                op_liab = max(Decimal(0), _dec(fm["current_liabilities"].value or 0) - st_debt_n - cur_lease_n)
                            return op_assets - op_liab

                        noa_end = _calc_noa(fmap)
                        if (
                            prev_fmap
                            and "total_assets" in prev_fmap
                            and prev_fmap["total_assets"].value is not None
                            and "current_liabilities" in prev_fmap
                            and prev_fmap["current_liabilities"].value is not None
                        ):
                            noa_avg = (noa_end + _calc_noa(prev_fmap)) / Decimal(2)
                        else:
                            noa_avg = noa_end
                        noa_inputs = [
                            ebit_f.canonical_key,
                            fmap["total_assets"].canonical_key,
                            fmap["current_liabilities"].canonical_key,
                        ]
                        if noa_avg > 0:
                            rnoa_val = ((nopat / noa_avg) * Decimal(100)).quantize(
                                Decimal("0.01"), rounding=ROUND_HALF_UP
                            )
                            _add_fact(
                                source="calc",
                                company_id=cid,
                                metric="rnoa",
                                period=period,
                                basis=fbasis,  # type: ignore[arg-type]
                                value=float(rnoa_val),
                                unit="pct",
                                status="computed",
                                inputs=noa_inputs,
                            )
                        else:
                            _add_fact(
                                source="calc",
                                company_id=cid,
                                metric="rnoa",
                                period=period,
                                basis=fbasis,  # type: ignore[arg-type]
                                value=None,
                                unit="pct",
                                status="nm_negative_denom",
                                inputs=noa_inputs,
                                note="Negative Net Operating Assets (supplier/customer float exceeds operating assets); evaluate ROIC/ROE.",
                            )
            if (
                is_annual_period
                and ("roe" in req_metrics or lane in ("report", "research"))
                and "attributable_pat" in fmap
                and "attributable_net_worth" in fmap
            ):
                pat_f = fmap["attributable_pat"]
                nw_f = fmap["attributable_net_worth"]
                if pat_f.value is not None and nw_f.value and nw_f.value > 0:
                    pat_num = _dec(pat_f.value)
                    if pat_f.period_months and pat_f.period_months != 12:
                        pat_num = pat_num * Decimal(12) / Decimal(pat_f.period_months)
                        methodology_warnings.append(
                            f"Annualized {cid} {period} ({pat_f.period_months}M transitional FY) PAT for ROE."
                        )
                    nw_denom = _dec(nw_f.value)
                    if prev_fmap and "attributable_net_worth" in prev_fmap and prev_fmap["attributable_net_worth"].value and prev_fmap["attributable_net_worth"].value > 0:
                        nw_denom = (nw_denom + _dec(prev_fmap["attributable_net_worth"].value)) / Decimal(2)
                    roe_val = ((pat_num / nw_denom) * Decimal(100)).quantize(
                        Decimal("0.01"), rounding=ROUND_HALF_UP
                    )
                    _add_fact(
                        source="calc",
                        company_id=cid,
                        metric="roe",
                        period=period,
                        basis=fbasis,  # type: ignore[arg-type]
                        value=float(roe_val),
                        unit="pct",
                        status="computed",
                        inputs=[pat_f.canonical_key, nw_f.canonical_key],
                    )
            if (
                ("other_income_pct_pbt" in req_metrics or lane in ("report", "research"))
                and (co is None or co.company_type == "non_financial")
                and "other_income" in fmap
                and "pbt" in fmap
            ):
                oi_f, pbt_f = fmap["other_income"], fmap["pbt"]
                if oi_f.value is not None and pbt_f.value and pbt_f.value > 0:
                    oi_pct = ((_dec(oi_f.value) / _dec(pbt_f.value)) * Decimal(100)).quantize(
                        Decimal("0.01"), rounding=ROUND_HALF_UP
                    )
                    _add_fact(
                        source="calc",
                        company_id=cid,
                        metric="other_income_pct_pbt",
                        period=period,
                        basis=fbasis,  # type: ignore[arg-type]
                        value=float(oi_pct),
                        unit="pct",
                        status="computed",
                        inputs=[oi_f.canonical_key, pbt_f.canonical_key],
                    )
            if (
                ("ccc_days" in req_metrics or lane in ("report", "research"))
                and "ccc_days" not in co_blocked
                and (co is None or co.company_type == "non_financial")
                and period.upper().startswith(("FY", "H"))
                and rev_f
                and rev_f.value
                and rev_f.value > 0
                and "trade_receivables" in fmap
                and "trade_payables" in fmap
            ):
                tr_f = fmap["trade_receivables"]
                tp_f = fmap["trade_payables"]
                inv_f = fmap.get("inventories")
                if tr_f.value is not None and tp_f.value is not None:
                    # Scale CCC days by actual `period_months` on non-12M transitional FYs (e.g. 15M NESTLEIND FY24, [MED-04])
                    p_months_ccc = rev_f.period_months or (12 if period.upper().startswith("FY") else 6)
                    days_in_p = (Decimal(365) * Decimal(p_months_ccc)) / Decimal(12)
                    cogs_v = (
                        (_dec(fmap["cost_of_materials"].value) if "cost_of_materials" in fmap and fmap["cost_of_materials"].value else Decimal(0))
                        + (_dec(fmap["purchases_stock_in_trade"].value) if "purchases_stock_in_trade" in fmap and fmap["purchases_stock_in_trade"].value else Decimal(0))
                        + (_dec(fmap["inventory_change"].value) if "inventory_change" in fmap and fmap["inventory_change"].value else Decimal(0))
                    )
                    cogs_denom = cogs_v if cogs_v > 0 else _dec(rev_f.value)
                    dso = (_dec(tr_f.value) / _dec(rev_f.value)) * days_in_p
                    dio = ((_dec(inv_f.value) if inv_f and inv_f.value else Decimal(0)) / cogs_denom) * days_in_p
                    dpo = (_dec(tp_f.value) / cogs_denom) * days_in_p
                    ccc_val = (dso + dio - dpo).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
                    _add_fact(
                        source="calc",
                        company_id=cid,
                        metric="ccc_days",
                        period=period,
                        basis=fbasis,  # type: ignore[arg-type]
                        value=float(ccc_val),
                        unit="days",
                        status="computed",
                        inputs=[k for k in (tr_f.canonical_key, inv_f.canonical_key if inv_f else None, tp_f.canonical_key, rev_f.canonical_key) if k],
                    )
            if (
                ("interest_coverage" in req_metrics or lane in ("report", "research"))
                and "interest_coverage" not in co_blocked
                and "operating_ebit" in fmap
                and "finance_costs" in fmap
            ):
                ebit_f, fc_f = fmap["operating_ebit"], fmap["finance_costs"]
                if ebit_f.value is not None and fc_f.value and fc_f.value > 0:
                    ic_val = (_dec(ebit_f.value) / _dec(fc_f.value)).quantize(
                        Decimal("0.01"), rounding=ROUND_HALF_UP
                    )
                    _add_fact(
                        source="calc",
                        company_id=cid,
                        metric="interest_coverage",
                        period=period,
                        basis=fbasis,  # type: ignore[arg-type]
                        value=float(ic_val),
                        unit="ratio",
                        status="computed",
                        inputs=[ebit_f.canonical_key, fc_f.canonical_key],
                    )
            if (
                ("d_e_ex_leases" in req_metrics or lane in ("report", "research"))
                and "d_e_ex_leases" not in co_blocked
                and "financial_debt_ex_leases" in fmap
                and "attributable_net_worth" in fmap
            ):
                fd_f, nw_f = fmap["financial_debt_ex_leases"], fmap["attributable_net_worth"]
                if fd_f.value is not None and nw_f.value and nw_f.value > 0:
                    de_val = (_dec(fd_f.value) / _dec(nw_f.value)).quantize(
                        Decimal("0.01"), rounding=ROUND_HALF_UP
                    )
                    _add_fact(
                        source="calc",
                        company_id=cid,
                        metric="d_e_ex_leases",
                        period=period,
                        basis=fbasis,  # type: ignore[arg-type]
                        value=float(de_val),
                        unit="ratio",
                        status="computed",
                        inputs=[fd_f.canonical_key, nw_f.canonical_key],
                    )
            if (
                ("effective_tax_rate_pct" in req_metrics or lane in ("report", "research"))
                and "tax_expense" in fmap
                and "pbt" in fmap
            ):
                tax_f, pbt_f = fmap["tax_expense"], fmap["pbt"]
                if tax_f.value is not None and pbt_f.value and pbt_f.value > 0:
                    etr_val = ((_dec(tax_f.value) / _dec(pbt_f.value)) * Decimal(100)).quantize(
                        Decimal("0.01"), rounding=ROUND_HALF_UP
                    )
                    _add_fact(
                        source="calc",
                        company_id=cid,
                        metric="effective_tax_rate_pct",
                        period=period,
                        basis=fbasis,  # type: ignore[arg-type]
                        value=float(etr_val),
                        unit="pct",
                        status="computed",
                        inputs=[tax_f.canonical_key, pbt_f.canonical_key],
                    )
            if (
                ("cfo_to_ebitda" in req_metrics or lane in ("report", "research"))
                and "cfo_to_ebitda" not in co_blocked
                and "cfo" in fmap
                and "reported_ebitda" in fmap
            ):
                cfo_f, eb_f = fmap["cfo"], fmap["reported_ebitda"]
                if cfo_f.value is not None and eb_f.value and eb_f.value > 0:
                    ce_val = ((_dec(cfo_f.value) / _dec(eb_f.value)) * Decimal(100)).quantize(
                        Decimal("0.01"), rounding=ROUND_HALF_UP
                    )
                    _add_fact(
                        source="calc",
                        company_id=cid,
                        metric="cfo_to_ebitda",
                        period=period,
                        basis=fbasis,  # type: ignore[arg-type]
                        value=float(ce_val),
                        unit="pct",
                        status="computed",
                        inputs=[cfo_f.canonical_key, eb_f.canonical_key],
                    )
            if (
                ("cd_ratio_pct" in req_metrics or lane in ("report", "research"))
                and co
                and co.company_type == "bank"
                and "advances" in fmap
                and "deposits" in fmap
            ):
                adv_f, dep_f = fmap["advances"], fmap["deposits"]
                if adv_f.value is not None and dep_f.value and dep_f.value > 0:
                    cdr_val = ((_dec(adv_f.value) / _dec(dep_f.value)) * Decimal(100)).quantize(
                        Decimal("0.01"), rounding=ROUND_HALF_UP
                    )
                    _add_fact(
                        source="calc",
                        company_id=cid,
                        metric="cd_ratio_pct",
                        period=period,
                        basis=fbasis,  # type: ignore[arg-type]
                        value=float(cdr_val),
                        unit="pct",
                        status="computed",
                        inputs=[adv_f.canonical_key, dep_f.canonical_key],
                    )
            if (
                ("cost_to_income_pct" in req_metrics or lane in ("report", "research"))
                and co
                and co.company_type == "bank"
                and "operating_expenses" in fmap
                and "nii" in fmap
            ):
                opex_f, nii_f = fmap["operating_expenses"], fmap["nii"]
                oi_f = fmap.get("other_income")
                tot_inc = _dec(nii_f.value or 0) + (_dec(oi_f.value) if oi_f and oi_f.value else Decimal(0))
                if opex_f.value is not None and tot_inc > 0:
                    cti_val = ((_dec(opex_f.value) / tot_inc) * Decimal(100)).quantize(
                        Decimal("0.01"), rounding=ROUND_HALF_UP
                    )
                    _add_fact(
                        source="calc",
                        company_id=cid,
                        metric="cost_to_income_pct",
                        period=period,
                        basis=fbasis,  # type: ignore[arg-type]
                        value=float(cti_val),
                        unit="pct",
                        status="computed",
                        inputs=[k for k in (opex_f.canonical_key, nii_f.canonical_key, oi_f.canonical_key if oi_f else None) if k],
                    )
            # Institutional Bank Credit Cost (bps) & PPOP / Assets (%) ([MEDIUM-4])
            if (
                ("credit_cost_bps" in req_metrics or lane in ("report", "research"))
                and co
                and co.company_type == "bank"
                and "provisions_and_contingencies" in fmap
                and "advances" in fmap
            ):
                prov_f, adv_f = fmap["provisions_and_contingencies"], fmap["advances"]
                if prov_f.value is not None and adv_f.value and adv_f.value > 0:
                    pm = prov_f.period_months or (3 if period.upper().startswith("Q") else 12)
                    ann_prov = _dec(prov_f.value) * (Decimal(12) / Decimal(pm))
                    cc_bps = ((ann_prov / _dec(adv_f.value)) * Decimal(10000)).quantize(
                        Decimal("0.01"), rounding=ROUND_HALF_UP
                    )
                    _add_fact(
                        source="calc",
                        company_id=cid,
                        metric="credit_cost_bps",
                        period=period,
                        basis=fbasis,  # type: ignore[arg-type]
                        value=float(cc_bps),
                        unit="bps",
                        status="computed",
                        inputs=[prov_f.canonical_key, adv_f.canonical_key],
                    )
            if (
                ("ppop_roa_pct" in req_metrics or lane in ("report", "research"))
                and co
                and co.company_type == "bank"
                and "ppop" in fmap
                and "total_assets" in fmap
            ):
                ppop_f, ta_f = fmap["ppop"], fmap["total_assets"]
                if ppop_f.value is not None and ta_f.value and ta_f.value > 0:
                    pm = ppop_f.period_months or (3 if period.upper().startswith("Q") else 12)
                    ann_ppop = _dec(ppop_f.value) * (Decimal(12) / Decimal(pm))
                    ppop_roa = ((ann_ppop / _dec(ta_f.value)) * Decimal(100)).quantize(
                        Decimal("0.01"), rounding=ROUND_HALF_UP
                    )
                    _add_fact(
                        source="calc",
                        company_id=cid,
                        metric="ppop_roa_pct",
                        period=period,
                        basis=fbasis,  # type: ignore[arg-type]
                        value=float(ppop_roa),
                        unit="pct",
                        status="computed",
                        inputs=[ppop_f.canonical_key, ta_f.canonical_key],
                    )

        # Multi-year 5Y CFO / PAT Cash Conversion (non-financials, up to 5 annual periods)
        co_blocked = blocked_by_company.get(cid, set())
        if (
            ("cfo_to_pat_5y" in req_metrics or lane in ("report", "research"))
            and "cfo_to_pat_5y" not in co_blocked
            and (co is None or co.company_type == "non_financial")
        ):
            annual_cfo_pat: list[tuple[str, ComputeFact, ComputeFact, ComputeFact | None]] = []
            for (fcid, period, fbasis), fmap in facts_by_co_period.items():
                if fcid != cid or fbasis != basis or not period.upper().startswith("FY"):
                    continue
                if (
                    "cfo" in fmap
                    and "attributable_pat" in fmap
                    and fmap["cfo"].value is not None
                    and fmap["attributable_pat"].value is not None
                ):
                    annual_cfo_pat.append(
                        (period, fmap["cfo"], fmap["attributable_pat"], fmap.get("reported_ebitda"))
                    )
            annual_cfo_pat.sort(
                key=lambda tup: tup[1].period_end.toordinal() if tup[1].period_end else 0,
                reverse=True,
            )
            # Keep up to 5 most recent FYs; require >= 2 years for a meaningful multi-year sum
            window = annual_cfo_pat[:5]
            if len(window) >= 2:
                sum_cfo = sum((_dec(t[1].value or 0) for t in window), Decimal(0))
                sum_pat = sum((_dec(t[2].value or 0) for t in window), Decimal(0))
                span_lbl = f"{len(window)}Y({window[-1][0]}..{window[0][0]})"
                c5_inputs = [t[1].canonical_key for t in window] + [t[2].canonical_key for t in window]
                cfo_eb_ctx: dict[str, float] | None = None
                if all(t[3] is not None and t[3].value is not None for t in window):
                    sum_eb = sum((_dec(t[3].value or 0) for t in window if t[3]), Decimal(0))
                    if sum_eb > 0:
                        cfo_eb_ctx = {"cfo_to_ebitda_5y": float((sum_cfo / sum_eb) * Decimal(100))}
                if sum_pat > 0:
                    c5_val = ((sum_cfo / sum_pat) * Decimal(100)).quantize(
                        Decimal("0.01"), rounding=ROUND_HALF_UP
                    )
                    _add_fact(
                        source="calc",
                        company_id=cid,
                        metric="cfo_to_pat_5y",
                        period=span_lbl,
                        basis=basis,
                        value=float(c5_val),
                        unit="pct",
                        status="computed",
                        inputs=c5_inputs,
                        context_metrics=cfo_eb_ctx,
                    )
                else:
                    _add_fact(
                        source="calc",
                        company_id=cid,
                        metric="cfo_to_pat_5y",
                        period=span_lbl,
                        basis=basis,
                        value=None,
                        unit="pct",
                        status="nm_negative_denom",
                        inputs=c5_inputs,
                    )

        # ROIIC (3Y / 5Y), 5Y Capital Allocation Waterfall, 5Y Share-Count CAGR, & Universal Forensics
        if (co is None or co.company_type == "non_financial") and co_annual_keys:
            # Incremental ROIC (`roiic_3y` requires 4 FYs t-3..t, `roiic_5y` requires 6 FYs t-5..t, [HIGH-04])
            if (req_metrics & {"roiic_3y", "roiic_5y"} or lane in ("report", "research")) and len(co_annual_keys) >= 4:
                def _annual_nopat_ic(fm: dict[str, ComputeFact]) -> tuple[Decimal, Decimal] | None:
                    if "operating_ebit" not in fm or "attributable_net_worth" not in fm:
                        return None
                    eb_v = fm["operating_ebit"].value
                    nw_v = fm["attributable_net_worth"].value
                    if eb_v is None or nw_v is None:
                        return None
                    eb_d = _dec(eb_v)
                    pm = fm["operating_ebit"].period_months
                    if pm and pm != 12:
                        eb_d = eb_d * Decimal(12) / Decimal(pm)
                    etr = Decimal("0.2517")
                    if "pbt" in fm and "tax_expense" in fm and fm["pbt"].value and fm["pbt"].value > 0 and fm["tax_expense"].value is not None:
                        etr = min(max(_dec(fm["tax_expense"].value) / _dec(fm["pbt"].value), Decimal(0)), Decimal("0.40"))
                    nop = eb_d * (Decimal(1) - etr)
                    mi_d = _dec(fm["minority_interest"].value) if "minority_interest" in fm and fm["minority_interest"].value else Decimal(0)
                    pr_d = _dec(fm["preference_capital"].value) if "preference_capital" in fm and fm["preference_capital"].value else Decimal(0)
                    db_d = _dec(fm["total_debt_incl_leases"].value) if "total_debt_incl_leases" in fm and fm["total_debt_incl_leases"].value else Decimal(0)
                    cs_d = (
                        (_dec(fm["cash_and_cash_equivalents"].value) if "cash_and_cash_equivalents" in fm and fm["cash_and_cash_equivalents"].value else Decimal(0))
                        + (_dec(fm["current_investments"].value) if "current_investments" in fm and fm["current_investments"].value else Decimal(0))
                        + (_dec(fm["other_bank_balances"].value) if "other_bank_balances" in fm and fm["other_bank_balances"].value else Decimal(0))
                    )
                    assoc_d = _dec(fm["associates_investments"].value) if "associates_investments" in fm and fm["associates_investments"].value else Decimal(0)
                    rv_f = fm.get("revenue_from_ops")
                    opc = (_dec(rv_f.value) * Decimal("0.02")) if rv_f and rv_f.value and rv_f.value > 0 else Decimal(0)
                    gw_d = _dec(fm["goodwill"].value) if "goodwill" in fm and fm["goodwill"].value else Decimal(0)
                    ic_ex = _dec(nw_v) + mi_d + pr_d + db_d - max(Decimal(0), cs_d - opc) - assoc_d - gw_d
                    return nop, ic_ex

                end_p = co_annual_keys[-1][1]
                end_ni = _annual_nopat_ic(co_annual_keys[-1][3])
                for lookback_idx, metric_slug in ((-4, "roiic_3y"), (-6, "roiic_5y")):
                    if len(co_annual_keys) >= abs(lookback_idx) and end_ni is not None:
                        base_p = co_annual_keys[lookback_idx][1]
                        base_ni = _annual_nopat_ic(co_annual_keys[lookback_idx][3])
                        if base_ni is not None:
                            d_nopat = end_ni[0] - base_ni[0]
                            d_ic = end_ni[1] - base_ni[1]
                            span_tag = f"{base_p}..{end_p}"
                            if d_ic > 0:
                                roiic_v = ((d_nopat / d_ic) * Decimal(100)).quantize(
                                    Decimal("0.01"), rounding=ROUND_HALF_UP
                                )
                                _add_fact(
                                    source="calc",
                                    company_id=cid,
                                    metric=metric_slug,
                                    period=span_tag,
                                    basis=basis,
                                    value=float(roiic_v),
                                    unit="pct",
                                    status="computed",
                                    inputs=[f"{cid}:annual:{base_p}", f"{cid}:annual:{end_p}"],
                                )
                            else:
                                _add_fact(
                                    source="calc",
                                    company_id=cid,
                                    metric=metric_slug,
                                    period=span_tag,
                                    basis=basis,
                                    value=None,
                                    unit="pct",
                                    status="nm_negative_denom",
                                    inputs=[f"{cid}:annual:{base_p}", f"{cid}:annual:{end_p}"],
                                    note="Incremental invested capital <= 0 (capital light / shrinking asset base).",
                                )

            # 5Y Cash-Flow Capital Allocation Waterfall (`cfo_5y_cum`, `capex_5y_cum`, `fcf_5y_cum`, `capex_share_of_cfo_5y_pct`)
            if lane == "report" or req_metrics & {"cfo_5y_cum", "capex_5y_cum", "fcf_5y_cum", "capex_share_of_cfo_5y_pct"}:
                wf_rows = [
                    (p_lbl, fm["cfo"], fm["capex"])
                    for _, p_lbl, _, fm in co_annual_keys[-5:]
                    if "cfo" in fm and "capex" in fm and fm["cfo"].value is not None and fm["capex"].value is not None
                ]
                if len(wf_rows) >= 2:
                    wf_span = f"{len(wf_rows)}Y({wf_rows[0][0]}..{wf_rows[-1][0]})"
                    wf_cfo = sum((_dec(r[1].value or 0) for r in wf_rows), Decimal(0))
                    wf_capex = sum((abs(_dec(r[2].value or 0)) for r in wf_rows), Decimal(0))
                    wf_fcf = wf_cfo - wf_capex
                    wf_in = [r[1].canonical_key for r in wf_rows] + [r[2].canonical_key for r in wf_rows]
                    for m_slug, m_dec in (
                        ("cfo_5y_cum", wf_cfo),
                        ("capex_5y_cum", wf_capex),
                        ("fcf_5y_cum", wf_fcf),
                    ):
                        _add_fact(
                            source="calc",
                            company_id=cid,
                            metric=m_slug,
                            period=wf_span,
                            basis=basis,
                            value=float(m_dec.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)),
                            unit="inr_crore",
                            status="computed",
                            inputs=wf_in,
                        )
                    if wf_cfo > 0:
                        reinv_pct = ((wf_capex / wf_cfo) * Decimal(100)).quantize(
                            Decimal("0.01"), rounding=ROUND_HALF_UP
                        )
                        _add_fact(
                            source="calc",
                            company_id=cid,
                            metric="capex_share_of_cfo_5y_pct",
                            period=wf_span,
                            basis=basis,
                            value=float(reinv_pct),
                            unit="pct",
                            status="computed",
                            inputs=wf_in,
                        )

            # Universal Non-BFSI Forensics: Cash Yield % & CWIP / Net PPE %
            _, latest_fy_lbl, _, latest_fy_fm = co_annual_keys[-1]
            if lane in ("report", "research") or "cash_yield_pct" in req_metrics:
                oi_latest = latest_fy_fm.get("other_income")
                cash_pool = (
                    (_dec(latest_fy_fm["cash_and_cash_equivalents"].value) if "cash_and_cash_equivalents" in latest_fy_fm and latest_fy_fm["cash_and_cash_equivalents"].value else Decimal(0))
                    + (_dec(latest_fy_fm["current_investments"].value) if "current_investments" in latest_fy_fm and latest_fy_fm["current_investments"].value else Decimal(0))
                    + (_dec(latest_fy_fm["other_bank_balances"].value) if "other_bank_balances" in latest_fy_fm and latest_fy_fm["other_bank_balances"].value else Decimal(0))
                )
                if oi_latest and oi_latest.value is not None and cash_pool > 0:
                    cy_val = ((_dec(oi_latest.value) / cash_pool) * Decimal(100)).quantize(
                        Decimal("0.01"), rounding=ROUND_HALF_UP
                    )
                    _add_fact(
                        source="calc",
                        company_id=cid,
                        metric="cash_yield_pct",
                        period=latest_fy_lbl,
                        basis=basis,
                        value=float(cy_val),
                        unit="pct",
                        status="computed",
                        inputs=[oi_latest.canonical_key],
                    )
            if lane in ("report", "research") or "cwip_to_net_ppe_pct" in req_metrics:
                cwip_f = latest_fy_fm.get("cwip")
                ppe_f = latest_fy_fm.get("net_ppe")
                if cwip_f and ppe_f and cwip_f.value is not None and ppe_f.value and ppe_f.value > 0:
                    cwip_pct = ((_dec(cwip_f.value) / _dec(ppe_f.value)) * Decimal(100)).quantize(
                        Decimal("0.01"), rounding=ROUND_HALF_UP
                    )
                    _add_fact(
                        source="calc",
                        company_id=cid,
                        metric="cwip_to_net_ppe_pct",
                        period=latest_fy_lbl,
                        basis=basis,
                        value=float(cwip_pct),
                        unit="pct",
                        status="computed",
                        inputs=[cwip_f.canonical_key, ppe_f.canonical_key],
                    )

        # 5Y Split/Bonus-Adjusted Share-Count CAGR (`share_count_cagr_5y_pct`)
        sh_series = (shares_history or {}).get(cid) or []
        if (lane == "report" or "share_count_cagr_5y_pct" in req_metrics) and len(sh_series) >= 2:
            sh_new = sh_series[0]
            # Pick oldest observation up to ~5.5 years back
            sh_old = sh_series[-1]
            for cand_sh in sh_series[1:]:
                if (
                    isinstance(sh_new.get("as_of_date"), date)
                    and isinstance(cand_sh.get("as_of_date"), date)
                    and (sh_new["as_of_date"] - cand_sh["as_of_date"]).days <= 2050
                ):
                    sh_old = cand_sh
            if (
                isinstance(sh_new.get("as_of_date"), date)
                and isinstance(sh_old.get("as_of_date"), date)
                and sh_new.get("split_adj_shares_crore")
                and sh_old.get("split_adj_shares_crore")
            ):
                span_days = (sh_new["as_of_date"] - sh_old["as_of_date"]).days
                s_new_v = float(sh_new["split_adj_shares_crore"])
                s_old_v = float(sh_old["split_adj_shares_crore"])
                if span_days >= 300 and s_new_v > 0 and s_old_v > 0:
                    years_span = span_days / 365.25
                    sh_cagr = round(((s_new_v / s_old_v) ** (1.0 / years_span) - 1.0) * 100.0, 2)
                    span_lbl_sh = f"{sh_old['as_of_date'].isoformat()}..{sh_new['as_of_date'].isoformat()}"
                    _add_fact(
                        source="calc",
                        company_id=cid,
                        metric="share_count_cagr_5y_pct",
                        period=span_lbl_sh,
                        basis=basis,
                        value=sh_cagr,
                        unit="pct",
                        status="computed",
                        inputs=[f"{cid}:pit_split_adj_shares:{span_lbl_sh}"],
                    )

        # Beneish 8-Variable M-Score (non-financials, newest pair of consecutive annual periods)
        if (
            ("beneish_m_score" in req_metrics or lane in ("report", "research"))
            and "beneish_m_score" not in co_blocked
            and (co is None or co.company_type == "non_financial")
            and len(co_annual_keys) >= 2
        ):
            _, curr_p, _, curr_fm = co_annual_keys[-1]
            _, prev_p, _, prev_fm = co_annual_keys[-2]
            curr_vals = {k: f.value for k, f in curr_fm.items() if f.value is not None}
            prev_vals = {k: f.value for k, f in prev_fm.items() if f.value is not None}
            m_val = compute_beneish_m_score_for_pair(curr_vals, prev_vals)
            if m_val is not None:
                _add_fact(
                    source="calc",
                    company_id=cid,
                    metric="beneish_m_score",
                    period=curr_p,
                    basis=basis,
                    value=m_val,
                    unit="ratio",
                    status="computed",
                    inputs=[f"{cid}:annual:{prev_p}", f"{cid}:annual:{curr_p}"],
                    note="SGAI uses Schedule III other_expenses proxy.",
                )
                if m_val > -1.78:
                    if co and co.analysis_archetype == "cyclical_commodity":
                        methodology_warnings.append(
                            f"Beneish Forensic Caveat ({cid}): M-Score sits in the elevated accrual watch zone "
                            "(SGAI uses Schedule III other_expenses proxy), though heavy capex cycles in cyclical "
                            "commodities can inflate AQI/LVGI; cross-check CFO-to-EBITDA cash conversion."
                        )
                    else:
                        methodology_warnings.append(
                            f"Beneish Accrual Watch ({cid}): 8-variable M-Score sits in the elevated accrual "
                            "zone (SGAI uses Schedule III other_expenses proxy); verify receivables ageing and cash conversion."
                        )

        # Holdco SOTP Valuation (0% / 20% / 30% discount bands) & Bank Core P/ABV
        co_holdings = [
            h for h in (entity_holdings or []) if str(h.get("parent_company_id")) == cid
        ]
        sub_mkt = subsidiary_market_data or {}
        if mcap_fact is not None and co_holdings:
            gross_sub_val = Decimal(0)
            sub_inputs: list[str] = [mcap_fact.canonical_key]
            priced_subs = 0
            for h in co_holdings:
                sym = str(h.get("subsidiary_company_id") or h.get("listed_nse_symbol") or "")
                smd = sub_mkt.get(sym)
                if smd and smd.get("adj_close") is not None and smd.get("adjusted_shares_crore") is not None:
                    sub_mcap = _dec(smd["adj_close"]) * _dec(smd["adjusted_shares_crore"])
                    raw_stake = h.get("stake_pct") if h.get("stake_pct") is not None else (h.get("ownership_pct") or 0)
                    stake = _dec(raw_stake) / Decimal(100)
                    gross_sub_val += sub_mcap * stake
                    sub_inputs.append(f"{sym}:market_cap")
                    priced_subs += 1

            if priced_subs > 0:
                mcap_dec_sotp = _dec(mcap_fact.value or 0)
                if mcap_dec_sotp > 0 and (
                    lane in ("report", "research")
                    or "sotp" in req_metrics
                    or "sotp_listed_subs_pct_of_mcap" in req_metrics
                ):
                    sub_pct_mcap = ((gross_sub_val / mcap_dec_sotp) * Decimal(100)).quantize(
                        Decimal("0.01"), rounding=ROUND_HALF_UP
                    )
                    _add_fact(
                        source="calc",
                        company_id=cid,
                        metric="sotp_listed_subs_pct_of_mcap",
                        period=mcap_fact.period,
                        basis=basis,
                        value=float(sub_pct_mcap),
                        unit="pct",
                        status="computed",
                        inputs=sub_inputs,
                    )
                want_sotp = bool(
                    "sotp" in req_metrics
                    or lane in ("report", "research")
                    or (co and co.analysis_archetype == "conglomerate_sotp")
                    or (co and co.has_nbfc_subsidiary and basis == "consolidated")
                )
                if want_sotp and co and co.company_type != "bank":
                    _add_fact(
                        source="calc",
                        company_id=cid,
                        metric="sotp_listed_subs_gross_value",
                        period=mcap_fact.period,
                        basis=basis,
                        value=float(gross_sub_val.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)),
                        unit="inr_crore",
                        status="computed",
                        inputs=sub_inputs,
                    )
                    for disc_pct in (0, 20, 30):
                        post_disc = gross_sub_val * (Decimal(100 - disc_pct) / Decimal(100))
                        implied_core = _dec(mcap_fact.value or 0) - post_disc
                        _add_fact(
                            source="calc",
                            company_id=cid,
                            metric=f"sotp_implied_core_value_disc_{disc_pct}pct",
                            period=mcap_fact.period,
                            basis=basis,
                            value=float(implied_core.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)),
                            unit="inr_crore",
                            status="computed",
                            inputs=sub_inputs,
                        )
                if co and co.company_type == "bank" and (
                    "bank_core_p_abv" in req_metrics or lane in ("report", "research")
                ):
                    _add_fact(
                        source="calc",
                        company_id=cid,
                        metric="sotp_listed_subs_gross_value",
                        period=mcap_fact.period,
                        basis=basis,
                        value=float(gross_sub_val.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)),
                        unit="inr_crore",
                        status="computed",
                        inputs=sub_inputs,
                    )
                    nw_cands_b = [f for f in facts_by_co_metric[(cid, "attributable_net_worth")] if f.value is not None]
                    nnpa_cands_b = [f for f in facts_by_co_metric[(cid, "net_npa")] if f.value is not None]
                    if nw_cands_b:
                        nw_bank_f = nw_cands_b[0]
                        # Period-match Net NPA to `nw_bank_f.period` ([NEW-04]); fall back to `nnpa_pct * advances / 100`
                        # instead of silently defaulting missing Net NPA to 0 ([HIGH-05]).
                        nnpa_matched = next(
                            (f for f in nnpa_cands_b if f.period == nw_bank_f.period),
                            None,
                        )
                        net_npa_val: Decimal | None = None
                        bank_abv_inputs: list[str] = [mcap_fact.canonical_key, *sub_inputs, nw_bank_f.canonical_key]
                        if nnpa_matched is not None:
                            net_npa_val = _dec(nnpa_matched.value or 0)
                            bank_abv_inputs.append(nnpa_matched.canonical_key)
                        else:
                            nnpa_pct_f = next(
                                (
                                    f
                                    for f in facts_by_co_metric[(cid, "nnpa_pct")]
                                    if f.value is not None and f.period == nw_bank_f.period
                                ),
                                next(
                                    (f for f in facts_by_co_metric[(cid, "nnpa_pct")] if f.value is not None),
                                    None,
                                ),
                            )
                            adv_f = next(
                                (
                                    f
                                    for f in facts_by_co_metric[(cid, "advances")]
                                    if f.value is not None and f.period == nw_bank_f.period
                                ),
                                next(
                                    (f for f in facts_by_co_metric[(cid, "advances")] if f.value is not None),
                                    None,
                                ),
                            )
                            if nnpa_pct_f is not None and adv_f is not None:
                                net_npa_val = (
                                    (_dec(nnpa_pct_f.value or 0) / Decimal(100)) * _dec(adv_f.value or 0)
                                ).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
                                bank_abv_inputs.extend([nnpa_pct_f.canonical_key, adv_f.canonical_key])
                            elif nnpa_cands_b:
                                net_npa_val = _dec(nnpa_cands_b[0].value or 0)
                                bank_abv_inputs.append(nnpa_cands_b[0].canonical_key)
                        if net_npa_val is not None:
                            # Deduct standalone carrying value of listed subsidiaries from Core ABV when seeded ([HIGH-05])
                            sub_book_cost = sum(
                                (
                                    _dec(h.get("book_carrying_value_inr_crore") or 0)
                                    for h in co_holdings
                                    if h.get("book_carrying_value_inr_crore") is not None
                                ),
                                Decimal(0),
                            )
                            if sub_book_cost == 0 and gross_sub_val > 0:
                                methodology_warnings.append(
                                    f"Bank Core P/ABV Carrying-Cost Note ({cid}): standalone book investment cost "
                                    "of listed subsidiaries is not seeded in `entity_holdings`; Core ABV deducts Net NPA "
                                    "only and may slightly understate true Core P/ABV."
                                )
                            abv = _dec(nw_bank_f.value or 0) - sub_book_cost - net_npa_val
                            core_mcap = _dec(mcap_fact.value or 0) - (gross_sub_val * Decimal("0.80"))
                            if abv > 0 and core_mcap > 0:
                                p_abv = (core_mcap / abv).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
                                _add_fact(
                                    source="calc",
                                    company_id=cid,
                                    metric="bank_core_p_abv",
                                    period=nw_bank_f.period,
                                    basis=basis,
                                    value=float(p_abv),
                                    unit="ratio",
                                    status="computed",
                                    inputs=bank_abv_inputs,
                                )
                        else:
                            methodology_warnings.append(
                                f"Bank Core P/ABV Guard ({cid}): omitted `bank_core_p_abv` because neither "
                                "absolute `net_npa` nor `nnpa_pct` + `advances` was available (refusing zero-NNPA fallback)."
                            )

        # INR WACC, Dynamic Equity Beta, Coverage-Tiered Debt Spread, ROIC-vs-WACC Spread &
        # Unlevered FCFF Reverse-DCF + 3x3 Sensitivity Matrix ([CRITICAL-5], [HIGH-5], [MEDIUM-4])
        _ARCHETYPE_DEFAULT_BETA: dict[str, Decimal] = {
            "core_compounder": Decimal("0.85"),
            "lease_heavy": Decimal("1.05"),
            "conglomerate_sotp": Decimal("1.12"),
            "cyclical_commodity": Decimal("1.32"),
            "psu_utility": Decimal("0.90"),
            "bank": Decimal("1.05"),
            "nbfc": Decimal("1.18"),
            "insurer": Decimal("0.95"),
        }
        _SECTOR_BETA_OVERRIDE: dict[str, Decimal] = {
            "Fast Moving Consumer Goods": Decimal("0.68"),
            "Healthcare": Decimal("0.74"),
            "Information Technology": Decimal("0.84"),
            "Metals & Mining": Decimal("1.38"),
        }
        if (
            mcap_fact is not None
            and macro_anchor is not None
            and (
                req_metrics & {"reverse_dcf_fcf", "wacc_inr_pct"}
                or lane in ("report", "research")
            )
        ):
            rf_pct = _dec(macro_anchor.get("gsec_10y_pct") or 6.5)
            erp_pct = _dec(macro_anchor.get("india_erp_pct") or 6.4)
            # Determine equity beta: empirical Blume beta from risk_metrics > sector > archetype > 1.0
            emp_beta_raw = (risk_metrics or {}).get(cid, {}).get("empirical_beta_1y")
            if emp_beta_raw is None:
                emp_beta_raw = (risk_metrics or {}).get(cid, {}).get("blume_beta")
            prior_beta = (
                _SECTOR_BETA_OVERRIDE[co.sector]
                if co is not None and co.sector in _SECTOR_BETA_OVERRIDE
                else (
                    _ARCHETYPE_DEFAULT_BETA[co.analysis_archetype]
                    if co is not None and co.analysis_archetype in _ARCHETYPE_DEFAULT_BETA
                    else Decimal("1.00")
                )
            )
            if emp_beta_raw is not None and 0.3 <= float(emp_beta_raw) <= 2.5:
                # 50/50 shrinkage blend between empirical rolling Blume beta and bottom-up sector prior ([HIGH-09])
                equity_beta = ((_dec(emp_beta_raw) + prior_beta) / Decimal(2)).quantize(
                    Decimal("0.01"), rounding=ROUND_HALF_UP
                )
            else:
                equity_beta = prior_beta

            coe_pct = (rf_pct + equity_beta * erp_pct).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
            _add_fact(
                source="calc",
                company_id=cid,
                metric="cost_of_equity_pct",
                period=mcap_fact.period,
                basis=basis,
                value=float(coe_pct),
                unit="pct",
                status="computed",
                inputs=["macro_anchors:gsec_10y_pct", "macro_anchors:india_erp_pct", f"beta:{equity_beta}"],
            )
            if co is None or co.company_type == "non_financial":
                debt_c = [f for f in facts_by_co_metric[(cid, "total_debt_incl_leases")] if f.value is not None]
                debt_val_w = _dec(debt_c[0].value or 0) if debt_c else Decimal(0)
                mcap_val_w = _dec(mcap_fact.value or 0)
                tot_cap_w = mcap_val_w + debt_val_w
                w_e = (mcap_val_w / tot_cap_w) if tot_cap_w > 0 else Decimal(1)
                w_d = Decimal(1) - w_e

                # Synthetic credit spread from trailing Interest Coverage ratio ([HIGH-5])
                ic_cands = [f for f in facts_by_co_metric[(cid, "interest_coverage")] if f.value is not None]
                if ic_cands:
                    ic_v = float(ic_cands[0].value or 0.0)
                    if ic_v >= 8.5:
                        credit_spread = Decimal("1.10")
                    elif ic_v >= 4.0:
                        credit_spread = Decimal("1.75")
                    elif ic_v >= 2.5:
                        credit_spread = Decimal("2.75")
                    else:
                        credit_spread = Decimal("4.50")
                else:
                    credit_spread = Decimal("1.50")

                # Effective tax shield from latest FY ETR (bounded [0%, 35%], default Sec 115BAA 25.17%)
                etr_cands = [f for f in facts_by_co_metric[(cid, "effective_tax_rate_pct")] if f.value is not None]
                eff_tax_dec = (
                    min(max(_dec(etr_cands[0].value or 25.17) / Decimal(100), Decimal(0)), Decimal("0.35"))
                    if etr_cands
                    else Decimal("0.2517")
                )
                kd_after_tax = (rf_pct + credit_spread) * (Decimal(1) - eff_tax_dec)
                wacc_val = (w_e * coe_pct + w_d * kd_after_tax).quantize(
                    Decimal("0.01"), rounding=ROUND_HALF_UP
                )
                _add_fact(
                    source="calc",
                    company_id=cid,
                    metric="wacc_inr_pct",
                    period=mcap_fact.period,
                    basis=basis,
                    value=float(wacc_val),
                    unit="pct",
                    status="computed",
                    inputs=[mcap_fact.canonical_key, "macro_anchors:gsec_10y_pct", f"beta:{equity_beta}", f"spread:{credit_spread}"],
                )
                if latest_roic_ex_gw is not None:
                    spread = (_dec(latest_roic_ex_gw) - wacc_val).quantize(
                        Decimal("0.01"), rounding=ROUND_HALF_UP
                    )
                    _add_fact(
                        source="calc",
                        company_id=cid,
                        metric="roic_vs_wacc_spread_pct",
                        period=mcap_fact.period,
                        basis=basis,
                        value=float(spread),
                        unit="pct",
                        status="computed",
                        inputs=[f"{cid}:roic_ex_goodwill", f"{cid}:wacc_inr_pct"],
                    )
                if (
                    computed_ev_val is not None
                    and latest_fy_fcf is not None
                    and latest_fy_fcf.value is not None
                ):
                    # Ind AS 7 (Para 31-33) Unlevered FCFF parity with Enterprise Value & WACC ([CRIT-01]):
                    # Under Indian Schedule III XBRL (`InterestPaidClassifiedAsFinancingActivities`),
                    # Interest Paid is classified under Financing Activities (CFF), so CFO already adds
                    # back 100% of Finance Costs while operating taxes include the interest tax shield `t * I`:
                    #   FCFF = (CFO_IndAS - |CapEx|) - (Finance Costs * eff_tax_rate)
                    fc_match = next(
                        (
                            f
                            for f in facts
                            if f.company_id == cid
                            and f.metric == "finance_costs"
                            and f.period == latest_fy_fcf.period
                            and f.value is not None
                        ),
                        None,
                    )
                    interest_tax_shield = (
                        abs(_dec(fc_match.value or 0)) * eff_tax_dec
                        if fc_match is not None
                        else Decimal(0)
                    )
                    base_fcff = _dec(latest_fy_fcf.value) - interest_tax_shield
                    if co and co.analysis_archetype == "lease_heavy":
                        methodology_warnings.append(
                            f"Ind AS 116 Reverse-DCF Caveat ({cid}): base FCFF deducts cash CapEx and the "
                            "interest tax shield under Ind AS 7, but non-cash Right-of-Use (ROU) lease "
                            "additions sit outside cash CapEx; cross-check against pre-Ind-AS-116 cash flows."
                        )
                    if base_fcff > 0:
                        implied_g = solve_reverse_dcf_fcf_cagr(
                            enterprise_value_cr=float(computed_ev_val),
                            base_fcf_cr=float(base_fcff),
                            wacc_pct=float(wacc_val),
                        )
                        if implied_g is not None:
                            rdcf_inputs = [mcap_fact.canonical_key, latest_fy_fcf.canonical_key]
                            if fc_match is not None:
                                rdcf_inputs.append(fc_match.canonical_key)
                            _add_fact(
                                source="calc",
                                company_id=cid,
                                metric="reverse_dcf_implied_fcf_cagr_pct",
                                period=latest_fy_fcf.period,
                                basis=basis,
                                value=implied_g,
                                unit="pct",
                                status="computed",
                                inputs=rdcf_inputs,
                            )
                            # Deterministic 3x3 Reverse-DCF (WACC +/- 100 bps) x (Terminal g: 4%, 5%, 6%) sensitivity grid ([MEDIUM-4])
                            if lane == "report":
                                wacc_grid = [float(wacc_val) - 1.0, float(wacc_val), float(wacc_val) + 1.0]
                                tg_grid = [4.0, 5.0, 6.0]
                                s_lines = [
                                    f"| {cid} Reverse-DCF Implied 10Y FCFF CAGR | Terminal g = 4.0% | Terminal g = 5.0% (Base) | Terminal g = 6.0% |",
                                    "|---|---|---|---|",
                                ]
                                for w_i in wacc_grid:
                                    tag_w = " *(Base)*" if abs(w_i - float(wacc_val)) < 1e-6 else ""
                                    cells: list[str] = []
                                    for tg_i in tg_grid:
                                        g_cell = solve_reverse_dcf_fcf_cagr(
                                            enterprise_value_cr=float(computed_ev_val),
                                            base_fcf_cr=float(base_fcff),
                                            wacc_pct=w_i,
                                            terminal_growth_pct=tg_i,
                                        )
                                        cells.append(f"{g_cell:.2f}%" if g_cell is not None else "N/M")
                                    s_lines.append(f"| WACC = {w_i:.2f}%{tag_w} | {cells[0]} | {cells[1]} | {cells[2]} |")
                                reverse_dcf_sensitivity_tables.append("\n".join(s_lines))

                                sc_tbl = _build_dcf_three_scenario_table(
                                    company_id=cid,
                                    base_fcff=float(base_fcff),
                                    implied_g_pct=implied_g,
                                    wacc_pct=float(wacc_val),
                                    spot_ev=float(computed_ev_val),
                                )
                                if sc_tbl is not None:
                                    reverse_dcf_sensitivity_tables.append(sc_tbl)

                            if latest_roic_ex_gw is not None and implied_g > latest_roic_ex_gw:
                                methodology_warnings.append(
                                    f"Damodaran Reinvestment Feasibility ({cid}): Reverse-DCF implied 10Y FCFF CAGR "
                                    "exceeds current organic ROIC ex-goodwill, implying aggressive capital efficiency "
                                    "expansion or multiple compression risk."
                                )
                            if implied_g > 18.0:
                                methodology_warnings.append(
                                    f"Indian Nifty-500 Base-Rate Sanity Check ({cid}): Reverse-DCF implied 10Y FCFF "
                                    "CAGR sits above the historical top-decile Nifty-500 compounding base rate, "
                                    "indicating demanding market-implied growth expectations."
                                )

            # Excess-Return ROE vs Cost of Equity (`roe_vs_coe_spread_pct` & `justified_pb_excess_return` for NBFC/Bank/PSU)
            roe_cands = [f for f in facts_by_co_metric[(cid, "roe")] if f.value is not None]
            if roe_cands and (
                lane in ("report", "research")
                or req_metrics & {"roe_vs_coe_spread_pct", "justified_pb_excess_return"}
            ):
                latest_roe_f = roe_cands[0]
                roe_spread = (_dec(latest_roe_f.value or 0) - coe_pct).quantize(
                    Decimal("0.01"), rounding=ROUND_HALF_UP
                )
                _add_fact(
                    source="calc",
                    company_id=cid,
                    metric="roe_vs_coe_spread_pct",
                    period=latest_roe_f.period,
                    basis=basis,
                    value=float(roe_spread),
                    unit="pct",
                    status="computed",
                    inputs=[latest_roe_f.canonical_key, "macro_anchors:gsec_10y_pct"],
                )
                if co and co.company_type in ("nbfc", "bank"):
                    g_term = min(Decimal("5.00"), max(Decimal("0.00"), coe_pct - Decimal("3.00")))
                    denom_er = coe_pct - g_term
                    if denom_er > Decimal("1.00"):
                        just_pb = max(
                            Decimal("0.20"),
                            Decimal("1.00") + ((_dec(latest_roe_f.value or 0) - coe_pct) / denom_er),
                        ).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
                        _add_fact(
                            source="calc",
                            company_id=cid,
                            metric="justified_pb_excess_return",
                            period=latest_roe_f.period,
                            basis=basis,
                            value=float(just_pb),
                            unit="ratio",
                            status="computed",
                            inputs=[latest_roe_f.canonical_key, "macro_anchors:gsec_10y_pct"],
                        )

        # Cyclical Commodity Valuation: 5Y-7Y Mid-Cycle EBITDA, Through-Cycle ROE & Cyclical Peak Trap
        if (
            (co and co.analysis_archetype == "cyclical_commodity")
            or req_metrics & {"mid_cycle_ebitda_norm", "ev_to_mid_cycle_ebitda", "through_cycle_roe_avg_pct"}
        ) and (co is None or co.company_type == "non_financial"):
            ann_ebs = [
                f
                for f in facts_by_co_metric[(cid, "reported_ebitda")]
                if f.period.upper().startswith("FY") and f.value is not None
            ][:7]
            if ann_ebs:
                mc_eb = (
                    sum((_dec(f.value or 0) for f in ann_ebs), Decimal(0)) / Decimal(len(ann_ebs))
                ).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
                mc_span = (
                    f"{len(ann_ebs)}Y({ann_ebs[-1].period}..{ann_ebs[0].period})"
                    if len(ann_ebs) >= 2
                    else ann_ebs[0].period
                )
                _add_fact(
                    source="calc",
                    company_id=cid,
                    metric="mid_cycle_ebitda_norm",
                    period=mc_span,
                    basis=basis,
                    value=float(mc_eb),
                    unit="inr_crore",
                    status="computed",
                    inputs=[f.canonical_key for f in ann_ebs],
                )
                if computed_ev_val is not None and mc_eb > 0:
                    ev_mc = (computed_ev_val / mc_eb).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
                    _add_fact(
                        source="calc",
                        company_id=cid,
                        metric="ev_to_mid_cycle_ebitda",
                        period=mc_span,
                        basis=basis,
                        value=float(ev_mc),
                        unit="ratio",
                        status="computed",
                        inputs=[f.canonical_key for f in ann_ebs],
                    )
            ann_roes = [
                f
                for f in facts_by_co_metric[(cid, "roe")]
                if f.period.upper().startswith("FY") and f.value is not None
            ][:7]
            if len(ann_roes) >= 2:
                tc_roe = (
                    sum((_dec(f.value or 0) for f in ann_roes), Decimal(0)) / Decimal(len(ann_roes))
                ).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
                tc_span = f"{len(ann_roes)}Y({ann_roes[-1].period}..{ann_roes[0].period})"
                _add_fact(
                    source="calc",
                    company_id=cid,
                    metric="through_cycle_roe_avg_pct",
                    period=tc_span,
                    basis=basis,
                    value=float(tc_roe),
                    unit="pct",
                    status="computed",
                    inputs=[f.canonical_key for f in ann_roes],
                )
            ann_ebm = [
                f
                for f in facts_by_co_metric[(cid, "ebitda_margin_pct")]
                if f.period.upper().startswith("FY") and f.value is not None
            ]
            pe_f_cands = [f for f in facts_by_co_metric[(cid, "pe_ttm")] if f.value is not None]
            if len(ann_ebm) >= 2 and pe_f_cands:
                mean_ebm = sum(float(f.value or 0) for f in ann_ebm) / len(ann_ebm)
                if (float(ann_ebm[0].value or 0) - mean_ebm) >= 2.5 and float(pe_f_cands[0].value or 99.0) < 15.0:
                    methodology_warnings.append(
                        f"Cyclical Peak Trap Alert ({cid}): low trailing P/E coincides with operating margins "
                        "materially above multi-year average; evaluate mid-cycle EV/EBITDA rather than peak earnings."
                    )

        # PSU / Dividend-Payer Valuation: Trailing Dividend Yield vs 10Y G-Sec (post-2020 slab-tax basis)
        if mcap_fact is not None and md and md.get("adj_close"):
            dps_t = (trailing_dividends_dps or {}).get(cid)
            div_yield_dec: Decimal | None = None
            div_inputs: list[str] = [mcap_fact.canonical_key]
            if dps_t is not None and dps_t > 0:
                div_yield_dec = ((_dec(dps_t) / _dec(md["adj_close"])) * Decimal(100)).quantize(
                    Decimal("0.01"), rounding=ROUND_HALF_UP
                )
                div_inputs.append(f"{cid}:corporate_actions:trailing_dps")
            else:
                div_paid_c = [
                    f
                    for f in facts
                    if f.company_id == cid
                    and f.metric == "dividends_paid"
                    and f.period.upper().startswith("FY")
                    and f.value is not None
                ]
                if div_paid_c and _dec(mcap_fact.value or 0) > 0 and abs(_dec(div_paid_c[0].value or 0)) > 0:
                    div_yield_dec = (
                        (abs(_dec(div_paid_c[0].value or 0)) / _dec(mcap_fact.value or 1)) * Decimal(100)
                    ).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
                    div_inputs.append(div_paid_c[0].canonical_key)
            if div_yield_dec is not None and (
                lane in ("report", "research")
                or (co and co.analysis_archetype == "psu_utility")
                or req_metrics & {"dividend_yield_pct", "dividend_yield_vs_gsec_spread_pct"}
            ):
                if any((as_of - d_dt).days <= 365 for d_dt in co_demerger_dates):
                    methodology_warnings.append(
                        f"Demerger Dividend Yield Seam ({cid}): trailing 12M dividends include pre-demerger "
                        "combined-entity payouts divided by post-demerger share price; verify standalone payout policy."
                    )
                _add_fact(
                    source="calc",
                    company_id=cid,
                    metric="dividend_yield_pct",
                    period=mcap_fact.period,
                    basis=basis,
                    value=float(div_yield_dec),
                    unit="pct",
                    status="computed",
                    inputs=div_inputs,
                )
                if macro_anchor is not None and macro_anchor.get("gsec_10y_pct") is not None:
                    dy_spread = (div_yield_dec - _dec(macro_anchor["gsec_10y_pct"])).quantize(
                        Decimal("0.01"), rounding=ROUND_HALF_UP
                    )
                    _add_fact(
                        source="calc",
                        company_id=cid,
                        metric="dividend_yield_vs_gsec_spread_pct",
                        period=mcap_fact.period,
                        basis=basis,
                        value=float(dy_spread),
                        unit="pct",
                        status="computed",
                        inputs=div_inputs + ["macro_anchors:gsec_10y_pct"],
                    )
                    if co and co.analysis_archetype == "psu_utility":
                        psu_tax_note = (
                            f"PSU Dividend Yield Tax Basis ({cid}): post-Finance Act 2020, DDT is abolished "
                            "and equity dividends are taxed at shareholder marginal slab rates alongside 10Y G-Sec coupons."
                        )
                        if psu_tax_note not in methodology_warnings:
                            methodology_warnings.append(psu_tax_note)

        # Quantitative Microstructure, Surveillance & Risk-Adjusted Metrics
        rm = (risk_metrics or {}).get(cid)
        if rm and (
            req_metrics
            & {
                "adtv_20d_inr_crore",
                "delivery_pct_20d",
                "days_to_liquidate_100cr",
                "amihud_illiquidity_1e6",
                "empirical_beta_1y",
                "downside_capture_pct",
                "est_roundtrip_delivery_friction_bps",
                "est_stcg_tax_rate_pct",
                "est_ltcg_tax_rate_pct",
                "drawdown_from_52w_high_pct",
                "max_drawdown_pct",
                "annualized_volatility_pct",
                "sharpe_ratio",
                "sortino_ratio",
            }
            or lane in ("report", "research")
        ):
            rm_period = (
                rm["trade_date"].isoformat()
                if isinstance(rm.get("trade_date"), date)
                else as_of.isoformat()
            )
            rm_series = str(rm.get("series") or "EQ").upper()
            if rm_series in ("BE", "BZ", "ST"):
                methodology_warnings.append(
                    f"NSE Microstructure Surveillance Alert ({cid}): trading in `{rm_series}` "
                    "Trade-for-Trade / surveillance segment (no intraday netting, tighter circuit bands)."
                )
            if rm.get("asm_gsm_stage"):
                methodology_warnings.append(
                    f"NSE ASM/GSM Surveillance Stage ({cid}): stock flagged under `{rm['asm_gsm_stage']}`; "
                    "apply stricter liquidity and margin haircuts."
                )
            for rk, unit_r in (
                ("adtv_20d_inr_crore", "inr_crore"),
                ("delivery_pct_20d", "pct"),
                ("days_to_liquidate_100cr", "days"),
                ("amihud_illiquidity_1e6", "ratio"),
                ("empirical_beta_1y", "ratio"),
                ("downside_capture_pct", "pct"),
                ("est_roundtrip_delivery_friction_bps", "bps"),
                ("est_stcg_tax_rate_pct", "pct"),
                ("est_ltcg_tax_rate_pct", "pct"),
                ("drawdown_from_52w_high_pct", "pct"),
                ("max_drawdown_pct", "pct"),
                ("annualized_volatility_pct", "pct"),
                ("sharpe_ratio", "ratio"),
                ("sortino_ratio", "ratio"),
            ):
                if rm.get(rk) is not None:
                    _add_fact(
                        source="calc",
                        company_id=cid,
                        metric=rk,
                        period=rm_period,
                        basis=basis,
                        value=float(rm[rk]),
                        unit=unit_r,
                        status="computed",
                        inputs=[f"{cid}:pit_adjusted_prices:{rm_period}"],
                    )

        # Structured Sector Operational KPIs (`company_operational_kpis`: Insurer IEV/VNB/APE, Bank CASA/PCR, [HIGH-08])
        co_op_kpis = [k for k in (operational_kpis or []) if str(k.get("company_id") or "") == cid]
        latest_iev_val: Decimal | None = None
        latest_iev_key: str | None = None
        for krow in co_op_kpis[:16]:
            kname = str(krow.get("kpi_name") or "").strip()
            kval = krow.get("value")
            if not kname or kval is None:
                continue
            kfact = _add_fact(
                source="sql",
                company_id=cid,
                metric=kname,
                period=str(krow.get("period") or as_of.isoformat()),
                basis=krow.get("basis") or basis,  # type: ignore[arg-type]
                value=float(kval),
                unit=str(krow.get("unit") or "ratio"),
                source_doc_id=str(krow["source_doc_id"]) if krow.get("source_doc_id") else None,
                available_from=krow.get("available_from") if isinstance(krow.get("available_from"), date) else as_of,
            )
            if kname in ("iev_inr_crore", "embedded_value_inr_crore") and latest_iev_val is None and float(kval) > 0:
                latest_iev_val = _dec(kval)
                latest_iev_key = kfact.canonical_key
        if (
            co
            and co.company_type == "insurer"
            and mcap_fact is not None
            and mcap_fact.value is not None
            and latest_iev_val is not None
            and latest_iev_val > 0
        ):
            p_iev = (_dec(mcap_fact.value) / latest_iev_val).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
            _add_fact(
                source="calc",
                company_id=cid,
                metric="p_to_iev",
                period=mcap_fact.period,
                basis=basis,
                value=float(p_iev),
                unit="ratio",
                status="computed",
                inputs=[k for k in (mcap_fact.canonical_key, latest_iev_key) if k],
            )

        # Management Guidance vs. Execution Track Record ("Say-Do Ratio", [HIGH-08])
        co_guid = [g for g in (guidance_ledger or []) if str(g.get("company_id") or "") == cid]
        if co_guid:
            resolved_g = [g for g in co_guid if str(g.get("outcome") or "").lower() in ("beat", "met", "missed")]
            if resolved_g:
                hits_g = sum(1 for g in resolved_g if str(g.get("outcome") or "").lower() in ("beat", "met"))
                hit_rate = round((hits_g / len(resolved_g)) * 100.0, 2)
                _add_fact(
                    source="calc",
                    company_id=cid,
                    metric="guidance_hit_rate_pct",
                    period=f"N={len(resolved_g)}",
                    basis=basis,
                    value=hit_rate,
                    unit="pct",
                    status="computed",
                    inputs=[f"{cid}:guidance_ledger:{len(resolved_g)}"],
                )
            g_lines = [
                f"| {cid} Management Guidance vs. Execution Ledger | Guided On | Guidance | Delivered Actual | Outcome |",
                "|---|---|---|---|---|",
            ]
            for g in co_guid[:8]:
                g_u = str(g.get("unit") or "pct")
                if g.get("guidance_low") is not None and g.get("guidance_high") is not None:
                    g_rng = f"{format_metric_value(float(g['guidance_low']), g_u)} – {format_metric_value(float(g['guidance_high']), g_u)}"
                elif g.get("guidance_point") is not None:
                    g_rng = format_metric_value(float(g["guidance_point"]), g_u)
                else:
                    g_rng = "—"
                act_s = (
                    format_metric_value(float(g["delivered_actual"]), g_u)
                    if g.get("delivered_actual") is not None
                    else "Pending"
                )
                g_dt = g["guided_on"].isoformat() if isinstance(g.get("guided_on"), date) else str(g.get("guided_on") or "")
                g_lines.append(
                    f"| {g.get('guidance_period')} `{g.get('metric')}` | {g_dt} | {g_rng} | {act_s} | `{g.get('outcome')}` |"
                )
            reverse_dcf_sensitivity_tables.append("\n".join(g_lines))

        # Forward Street Consensus Estimates & 3M Revision Momentum (Variant Perception, [HIGH-08])
        co_cons = [ce for ce in (consensus_estimates or []) if str(ce.get("company_id") or "") == cid]
        if co_cons:
            c_lines = [
                f"| {cid} Forward Street Consensus | Metric | Mean | Range (Low–High) | 3M Revision | Analysts |",
                "|---|---|---|---|---|---|",
            ]
            for ce in co_cons[:8]:
                ce_u = str(ce.get("unit") or "inr_crore")
                ce_m = str(ce.get("metric") or "")
                ce_p = str(ce.get("fiscal_period") or "")
                mean_v = ce.get("consensus_mean")
                if mean_v is None:
                    continue
                _add_fact(
                    source="sql",
                    company_id=cid,
                    metric=f"consensus_{ce_m}",
                    period=ce_p,
                    basis=basis,
                    value=float(mean_v),
                    unit=ce_u,
                    available_from=ce.get("available_from") if isinstance(ce.get("available_from"), date) else as_of,
                )
                if ce_m == "eps" and md and md.get("adj_close") and float(mean_v) > 0:
                    fwd_pe = (_dec(md["adj_close"]) / _dec(mean_v)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
                    _add_fact(
                        source="calc",
                        company_id=cid,
                        metric="forward_pe_consensus",
                        period=ce_p,
                        basis=basis,
                        value=float(fwd_pe),
                        unit="ratio",
                        status="computed",
                        inputs=[f"{cid}:adj_close", f"{cid}:consensus_eps:{ce_p}"],
                    )
                if ce.get("revision_3m_pct") is not None and ce_m == "eps":
                    _add_fact(
                        source="sql",
                        company_id=cid,
                        metric="consensus_eps_rev_3m_pct",
                        period=ce_p,
                        basis=basis,
                        value=float(ce["revision_3m_pct"]),
                        unit="pct",
                        available_from=ce.get("available_from") if isinstance(ce.get("available_from"), date) else as_of,
                    )
                lo_s = format_metric_value(float(ce["consensus_low"]), ce_u) if ce.get("consensus_low") is not None else "—"
                hi_s = format_metric_value(float(ce["consensus_high"]), ce_u) if ce.get("consensus_high") is not None else "—"
                rev_s = f"{float(ce['revision_3m_pct']):+.1f}%" if ce.get("revision_3m_pct") is not None else "—"
                n_an = str(ce.get("num_analysts") or "—")
                c_lines.append(
                    f"| {ce_p} | `{ce_m}` | **{format_metric_value(float(mean_v), ce_u)}** | {lo_s} – {hi_s} | {rev_s} | {n_an} |"
                )
            if len(c_lines) > 2:
                reverse_dcf_sensitivity_tables.append("\n".join(c_lines))

        # Audited Indian Macro Transmission Anchors (10Y G-Sec, RBI Repo, USD/INR, Brent)
        if lane == "report" and isinstance(macro_anchor, dict):
            anchor_dt = macro_anchor.get("anchor_date")
            anchor_period = (
                anchor_dt.isoformat() if isinstance(anchor_dt, date) else str(anchor_dt or as_of.isoformat())
            )
            for mk_col, mk_slug, mk_unit in (
                ("gsec_10y_pct", "macro_gsec_10y_pct", "pct"),
                ("rbi_repo_pct", "macro_rbi_repo_pct", "pct"),
                ("usd_inr", "macro_usd_inr", "inr_per_usd"),
                ("brent_usd", "macro_brent_usd", "usd_per_bbl"),
            ):
                if macro_anchor.get(mk_col) is not None:
                    _add_fact(
                        source="sql",
                        company_id=cid,
                        metric=mk_slug,
                        period=anchor_period,
                        basis=basis,
                        value=float(macro_anchor[mk_col]),
                        unit=mk_unit,
                        status="reported",
                        available_from=anchor_dt if isinstance(anchor_dt, date) else as_of,
                    )

        # Conglomerate / Multi-Division Segment Attribution & Capital Efficiency (`EBIT / Segment Assets`)
        if lane == "report" and segments:
            co_clean_segs: dict[tuple[str, str], dict[str, Any]] = {}
            for seg_r in segments:
                if str(seg_r.get("company_id") or cid) != cid:
                    continue
                sname = str(seg_r.get("segment_name") or "").strip()
                if not sname or re.match(
                    r"^(?:ReportableSegments\d+|(?:One|Two|Three|Four|Five)ReportableSegmentRevenue\d+)Member$",
                    sname,
                    re.IGNORECASE,
                ):
                    continue
                sp_lbl = str(seg_r.get("period") or "").strip()
                if not sp_lbl:
                    continue
                skey = (sp_lbl, sname)
                srev = abs(float(seg_r.get("revenue_inr_crore") or 0.0))
                if skey not in co_clean_segs or srev > abs(
                    float(co_clean_segs[skey].get("revenue_inr_crore") or 0.0)
                ):
                    co_clean_segs[skey] = seg_r

            def _seg_fy_sort_key(p_str: str) -> int:
                m_fy = re.match(r"^FY(\d{2,4})$", p_str.upper())
                if not m_fy:
                    return -1
                y_i = int(m_fy.group(1))
                return y_i if y_i >= 100 else (2000 + y_i)

            annual_seg_periods = sorted(
                {p for (p, _), r in co_clean_segs.items() if str(r.get("period_type") or "") == "annual" or _seg_fy_sort_key(p) > 0},
                key=_seg_fy_sort_key,
                reverse=True,
            )
            if annual_seg_periods:
                latest_ann_p = annual_seg_periods[0]
                prior_ann_p = annual_seg_periods[1] if len(annual_seg_periods) >= 2 else None
                latest_ann_segs = sorted(
                    [r for (p, _), r in co_clean_segs.items() if p == latest_ann_p],
                    key=lambda r: abs(float(r.get("ebit_inr_crore") or 0.0)),
                    reverse=True,
                )[:6]
                prior_by_name = (
                    {
                        str(r.get("segment_name") or "").strip(): r
                        for (p, _), r in co_clean_segs.items()
                        if p == prior_ann_p
                    }
                    if prior_ann_p
                    else {}
                )
                tot_pos_ebit = sum(
                    max(0.0, float(r.get("ebit_inr_crore") or 0.0)) for r in latest_ann_segs
                )
                tot_seg_assets = sum(
                    max(0.0, float(r.get("assets_inr_crore") or 0.0)) for r in latest_ann_segs
                )
                for sr in latest_ann_segs:
                    sname = str(sr.get("segment_name") or "").strip()
                    sslug = re.sub(r"[^a-z0-9]+", "_", sname.lower()).strip("_")[:24]
                    if not sslug:
                        continue
                    ebit_v = sr.get("ebit_inr_crore")
                    ast_v = sr.get("assets_inr_crore")
                    if ebit_v is not None:
                        _add_fact(
                            source="sql",
                            company_id=cid,
                            metric=f"segment_{sslug}_ebit",
                            period=latest_ann_p,
                            basis=basis,
                            value=float(ebit_v),
                            unit="inr_crore",
                            status="reported",
                            source_doc_id=sr.get("source_doc_id"),
                            available_from=sr.get("available_from"),
                            note=f"Segment EBIT for {sname}",
                        )
                        pr_sr = prior_by_name.get(sname)
                        if pr_sr is not None and pr_sr.get("ebit_inr_crore") is not None and prior_ann_p:
                            _add_fact(
                                source="sql",
                                company_id=cid,
                                metric=f"segment_{sslug}_ebit",
                                period=prior_ann_p,
                                basis=basis,
                                value=float(pr_sr["ebit_inr_crore"]),
                                unit="inr_crore",
                                status="reported",
                                source_doc_id=pr_sr.get("source_doc_id"),
                                available_from=pr_sr.get("available_from"),
                                note=f"Prior-year segment EBIT for {sname}",
                            )
                        if tot_pos_ebit > 0:
                            share_pct = round((float(ebit_v) / tot_pos_ebit) * 100.0, 2)
                            _add_fact(
                                source="calc",
                                company_id=cid,
                                metric=f"segment_{sslug}_ebit_share_pct",
                                period=latest_ann_p,
                                basis=basis,
                                value=share_pct,
                                unit="pct",
                                status="computed",
                                inputs=[f"{cid}:segment_{sslug}_ebit:{latest_ann_p}"],
                                note=f"Share of positive segment EBIT for {sname}",
                            )
                    if ast_v is not None and float(ast_v) > 0:
                        _add_fact(
                            source="sql",
                            company_id=cid,
                            metric=f"segment_{sslug}_assets",
                            period=latest_ann_p,
                            basis=basis,
                            value=float(ast_v),
                            unit="inr_crore",
                            status="reported",
                            source_doc_id=sr.get("source_doc_id"),
                            available_from=sr.get("available_from"),
                            note=f"Segment assets for {sname}",
                        )
                        if ebit_v is not None:
                            seg_roa = round((float(ebit_v) / float(ast_v)) * 100.0, 2)
                            _add_fact(
                                source="calc",
                                company_id=cid,
                                metric=f"segment_{sslug}_ebit_to_assets_pct",
                                period=latest_ann_p,
                                basis=basis,
                                value=seg_roa,
                                unit="pct",
                                status="computed",
                                inputs=[
                                    f"{cid}:segment_{sslug}_ebit:{latest_ann_p}",
                                    f"{cid}:segment_{sslug}_assets:{latest_ann_p}",
                                ],
                                note=f"Annualized EBIT / Segment Assets for {sname}",
                            )
                            if (
                                co is not None
                                and co.analysis_archetype == "conglomerate_sotp"
                                and tot_seg_assets > 0
                                and (float(ast_v) / tot_seg_assets) * 100.0 >= 15.0
                                and seg_roa < 3.0
                            ):
                                ast_share = (float(ast_v) / tot_seg_assets) * 100.0
                                methodology_warnings.append(
                                    f"Conglomerate Capital-Drag Attribution ({cid}, {latest_ann_p}): "
                                    f"'{sname}' holds {ast_share:.1f}% of reportable segment assets "
                                    f"at {seg_roa:.2f}% EBIT-on-segment-assets, materially diluting "
                                    "consolidated ROCE/ROIC relative to mature operating divisions."
                                )

        # SEBI Reg-23(9) RPT Forensics & Dec 2025 Schedule XII Full-Year Materiality Check
        co_rpts = [r for r in (rpt_rows or []) if str(r.get("company_id")) == cid]
        if co_rpts:
            latest_hy = str(co_rpts[0].get("half_year_period") or "LATEST")
            hy_rpts = [r for r in co_rpts if str(r.get("half_year_period") or "LATEST") == latest_hy]

            # Group H1 + H2 of the same FY for SEBI LODR Reg 23(1) full-year cumulative materiality check
            fy_suffix = latest_hy[-4:] if latest_hy.upper().startswith(("H1FY", "H2FY")) else ""
            fy_rpts = (
                [
                    r
                    for r in co_rpts
                    if str(r.get("half_year_period") or "").upper().endswith(fy_suffix.upper())
                ]
                if fy_suffix
                else hy_rpts
            )
            distinct_halves = {str(r.get("half_year_period") or "") for r in fy_rpts}

            ann_revs = [
                f
                for f in facts
                if f.company_id == cid
                and f.metric == "revenue_from_ops"
                and f.period.upper().startswith("FY")
                and f.value is not None
            ]
            if ann_revs:
                turnover_cr = _dec(ann_revs[0].value or 0)
                if ann_revs[0].period_months and ann_revs[0].period_months != 12:
                    turnover_cr = turnover_cr * Decimal(12) / Decimal(ann_revs[0].period_months)
                by_cp: dict[str, Decimal] = defaultdict(Decimal)
                cp_rel: dict[str, str] = {}
                for r in fy_rpts:
                    cp_key = str(r.get("counterparty_name", "Unknown"))
                    by_cp[cp_key] += abs(_dec(r.get("value_inr_crore") or 0))
                    cp_rel.setdefault(cp_key, str(r.get("relationship_type") or "other").lower())
                span_tag = fy_suffix if len(distinct_halves) >= 2 else f"{latest_hy} (single half-year YTD)"
                sub_material: list[tuple[str, Decimal]] = []
                threshold_str = ""
                for cp_name, cp_val in sorted(by_cp.items(), key=lambda x: x[1], reverse=True):
                    res = check_schedule_xii_material_rpt(
                        consolidated_turnover_cr=turnover_cr,
                        rpt_value_cr=cp_val,
                    )
                    if res["is_material"]:
                        threshold_str = format_metric_value(float(res["threshold_inr_crore"]), "inr_crore")
                        if cp_rel.get(cp_name) == "subsidiary":
                            sub_material.append((cp_name, cp_val))
                        else:
                            methodology_warnings.append(
                                f"SEBI LODR Schedule XII Material RPT ({cid}, {span_tag}): aggregate "
                                f"transactions with {cp_name} ({format_metric_value(float(cp_val), 'inr_crore')}) "
                                f"exceed the tiered Schedule XII materiality threshold ({threshold_str})."
                            )
                if sub_material:
                    top_subs = ", ".join(
                        f"{name} ({format_metric_value(float(val), 'inr_crore')})"
                        for name, val in sub_material[:3]
                    )
                    extra_cnt = len(sub_material) - 3
                    extra_txt = f" (+{extra_cnt} more)" if extra_cnt > 0 else ""
                    methodology_warnings.append(
                        f"SEBI LODR Schedule XII Material RPT ({cid}, {span_tag}): {len(sub_material)} "
                        f"intra-group subsidiary counterparties exceed the {threshold_str} threshold — "
                        f"led by {top_subs}{extra_txt} (note: wholly-owned consolidated subsidiary "
                        "transactions are exempt from shareholder approval under Reg 23(5)(b) and "
                        "eliminated on consolidation; verify non-WOS / minority-held subsidiary arms-length terms)."
                    )

            # Financial RPT tunneling (loans + guarantees to promoter/other_group/kmp) % Net Worth
            fin_rpt_sum = sum(
                (
                    abs(_dec(r.get("value_inr_crore") or 0))
                    for r in hy_rpts
                    if r.get("tx_category") in ("loan_given", "guarantee_given")
                    and r.get("relationship_type") in ("promoter", "other_group", "kmp")
                ),
                Decimal(0),
            )
            nw_cands = [
                f for f in facts if f.company_id == cid and f.metric == "attributable_net_worth" and f.value and f.value > 0
            ]
            if nw_cands and (fin_rpt_sum > 0 or "financial_rpt_pct_networth" in req_metrics):
                rpt_nw_pct = ((fin_rpt_sum / _dec(nw_cands[0].value or 1)) * Decimal(100)).quantize(
                    Decimal("0.01"), rounding=ROUND_HALF_UP
                )
                _add_fact(
                    source="calc",
                    company_id=cid,
                    metric="financial_rpt_pct_networth",
                    period=latest_hy,
                    basis=basis,
                    value=float(rpt_nw_pct),
                    unit="pct",
                    status="computed",
                    inputs=[nw_cands[0].canonical_key],
                )

            # Duration-matched MNC Royalty % PBT:
            # Prefer exact matching 6M H1/H2 PBT; if only 12M FY PBT is present, pro-rate 12M PBT
            # to 6M (`* 6 / period_months`) so 6M royalty is never understated by dividing by 12M PBT!
            royalty_sum = sum(
                (
                    abs(_dec(r.get("value_inr_crore") or 0))
                    for r in hy_rpts
                    if r.get("tx_category") == "royalty"
                ),
                Decimal(0),
            )
            hy_pbt_cands = [
                f
                for f in facts
                if f.company_id == cid
                and f.metric == "pbt"
                and f.period.upper() == latest_hy.upper()
                and f.value
                and f.value > 0
            ]
            fy_pbt_cands = [
                f
                for f in facts
                if f.company_id == cid
                and f.metric == "pbt"
                and f.period.upper().startswith("FY")
                and f.value
                and f.value > 0
            ]
            chosen_pbt = hy_pbt_cands[0] if hy_pbt_cands else (fy_pbt_cands[0] if fy_pbt_cands else None)
            if chosen_pbt is not None and (royalty_sum > 0 or "mnc_royalty_pct_pbt" in req_metrics):
                pbt_denom = _dec(chosen_pbt.value or 1)
                if chosen_pbt.period.upper().startswith("FY"):
                    pbt_months = chosen_pbt.period_months or 12
                    pbt_denom = (pbt_denom * Decimal(6)) / Decimal(pbt_months)
                    methodology_warnings.append(
                        f"Duration Alignment ({cid}): pro-rated {chosen_pbt.period} ({pbt_months}M) PBT to 6M "
                        f"equivalent to match half-yearly {latest_hy} Reg-23(9) royalty outflow."
                    )
                roy_pbt = ((royalty_sum / pbt_denom) * Decimal(100)).quantize(
                    Decimal("0.01"), rounding=ROUND_HALF_UP
                )
                _add_fact(
                    source="calc",
                    company_id=cid,
                    metric="mnc_royalty_pct_pbt",
                    period=latest_hy,
                    basis=basis,
                    value=float(roy_pbt),
                    unit="pct",
                    status="computed",
                    inputs=[chosen_pbt.canonical_key],
                )

    # 5C. Register verified whitelisted `calculator` sandbox outputs as citable `{{c:n}}` aliases ([MEDIUM-1])
    for calc_item in calculator_facts or []:
        res_v = calc_item.get("result")
        if isinstance(res_v, (int, float)):
            c_cid = str(calc_item.get("company_id") or (resolved.company_ids[0] if resolved.company_ids else "PORTFOLIO"))
            c_co = resolved.companies.get(c_cid)
            c_basis = resolved.basis_by_company.get(
                c_cid, c_co.default_basis if c_co else "consolidated"
            )
            _add_fact(
                source="calc",
                company_id=c_cid,
                metric=f"calc_{calc_item.get('op', 'custom')}",
                period=str(calc_item.get("period") or as_of.isoformat()),
                basis=c_basis,
                value=float(res_v),
                unit=str(calc_item.get("unit") or "ratio"),
                status="computed",
                inputs=[f"calculator:{calc_item.get('op', 'custom')}"],
                note=str(calc_item.get("working") or ""),
            )

    # 6. Signed Deltas (`{{d:n}}`) — cross-company (for 2+ companies) OR period-over-period
    if len(resolved.company_ids) >= 2:
        c1, c2 = resolved.company_ids[0], resolved.company_ids[1]
        by_m_p: dict[tuple[str, str], dict[str, ComputeFact]] = defaultdict(dict)
        for f in facts:
            if f.company_id in (c1, c2) and f.value is not None:
                by_m_p[(f.metric, f.period)][f.company_id] = f
        for (metric, period), pair in sorted(by_m_p.items()):
            if c1 in pair and c2 in pair:
                f1, f2 = pair[c1], pair[c2]
                assert f1.value is not None and f2.value is not None
                diff = f1.value - f2.value
                pct = (diff / abs(f2.value) * 100.0) if abs(f2.value) > 1e-9 else None
                direction: Literal["up", "down", "flat"] = (
                    "up" if diff > 1e-6 else ("down" if diff < -1e-6 else "flat")
                )
                d_idx += 1
                alias = f"{{{{d:{d_idx}}}}}"
                fmt = _format_delta(diff, pct, f1.unit)
                deltas.append(
                    DeltaSpec(
                        alias=alias,
                        label=f"{c1} vs {c2} ({metric}, {period})",
                        from_key=f2.canonical_key,
                        to_key=f1.canonical_key,
                        abs_delta=round(diff, 4),
                        pct_delta=round(pct, 2) if pct is not None else None,
                        unit=f1.unit,
                        direction=direction,
                        formatted=fmt,
                        comparison_basis="peer_diff",
                    )
                )
                alias_map[alias] = fmt
    elif len(resolved.company_ids) == 1:
        # Period-over-period delta for the same company, metric, AND duration bucket
        # (never diff a 3M quarter like Q2FY27 against 6M H1FY27 or 12M FY26!).
        # Includes both SQL facts AND computed ratios/margins/FCF (excluding spot multiples).
        # Spot valuation multiples and 5Y cumulative ratios are excluded from period diffs
        # because diffing spot P/E or 5Y CFO/PAT across reporting buckets is invalid.
        _SPOT_METRICS = {
            "adj_close",
            "adjusted_shares_outstanding",
            "market_cap",
            "pe_ttm",
            "adjusted_pe_ttm",
            "pb_ratio",
            "ev_to_ebitda_reported",
            "ev_to_ebitda_pre_ind_as_116",
            "cfo_to_pat_5y",
            "free_float_pct",
            "pledged_pct_3y_delta",
            "roiic_3y",
            "roiic_5y",
            "cfo_5y_cum",
            "capex_5y_cum",
            "fcf_5y_cum",
            "capex_share_of_cfo_5y_pct",
            "share_count_cagr_5y_pct",
            "lease_share_of_debt_pct",
            "sotp_listed_subs_gross_value",
            "sotp_listed_subs_pct_of_mcap",
            "sotp_implied_core_value_disc_0pct",
            "sotp_implied_core_value_disc_20pct",
            "sotp_implied_core_value_disc_30pct",
            "bank_core_p_abv",
            "cost_of_equity_pct",
            "wacc_inr_pct",
            "roic_vs_wacc_spread_pct",
            "reverse_dcf_implied_fcf_cagr_pct",
            "roe_vs_coe_spread_pct",
            "justified_pb_excess_return",
            "mid_cycle_ebitda_norm",
            "ev_to_mid_cycle_ebitda",
            "through_cycle_roe_avg_pct",
            "dividend_yield_pct",
            "dividend_yield_vs_gsec_spread_pct",
            "adtv_20d_inr_crore",
            "delivery_pct_20d",
            "days_to_liquidate_100cr",
            "amihud_illiquidity_1e6",
            "empirical_beta_1y",
            "downside_capture_pct",
            "est_roundtrip_delivery_friction_bps",
            "est_stcg_tax_rate_pct",
            "est_ltcg_tax_rate_pct",
            "drawdown_from_52w_high_pct",
            "max_drawdown_pct",
            "annualized_volatility_pct",
            "sharpe_ratio",
            "sortino_ratio",
            "p_to_iev",
            "guidance_hit_rate_pct",
            "forward_pe_consensus",
            "consensus_eps_rev_3m_pct",
            "dcf_bear_ev_inr_crore",
            "dcf_base_ev_inr_crore",
            "dcf_bull_ev_inr_crore",
            "peer_median_pe_ttm",
            "peer_median_pb",
            "peer_median_pb_ratio",
            "peer_median_p_abv",
            "peer_median_p_iev",
            "peer_median_roe",
            "peer_median_ev_ebitda",
            "peer_median_ev_to_ebitda",
            "sector_aggregate_pe_ttm",
            "macro_gsec_10y_pct",
            "macro_rbi_repo_pct",
            "macro_usd_inr",
            "macro_brent_usd",
        }

        def _period_bucket(p: str) -> str:
            pu = p.upper()
            if pu.startswith("Q"):
                return "quarterly"
            if pu.startswith("H"):
                return "half_yearly"
            if pu.startswith("FY"):
                return "annual"
            return "other"

        def _emit_delta(
            latest: ComputeFact,
            prior: ComputeFact,
            basis_tag: Literal[
                "annual_yoy",
                "same_quarter_yoy",
                "half_yearly_yoy",
                "sequential_qoq",
                "sequential_qoq_fallback",
                "sequential_hoh",
                "ttm_yoy",
                "peer_diff",
            ],
        ) -> None:
            nonlocal d_idx
            # Guard against near-zero denominators (1e-9) and use a 1e-6 deadband for "flat"
            assert latest.value is not None and prior.value is not None
            diff = latest.value - prior.value
            pct = (diff / abs(prior.value) * 100.0) if abs(prior.value) > 1e-9 else None
            direction_val: Literal["up", "down", "flat"] = (
                "up" if diff > 1e-6 else ("down" if diff < -1e-6 else "flat")
            )
            d_idx += 1
            alias = f"{{{{d:{d_idx}}}}}"
            fmt = _format_delta(diff, pct, latest.unit)
            suffix = " [seasonal_qoq_only]" if basis_tag == "sequential_qoq_fallback" else ""
            deltas.append(
                DeltaSpec(
                    alias=alias,
                    label=f"{latest.company_id} {latest.metric}: {prior.period} -> {latest.period} ({basis_tag}){suffix}",
                    from_key=prior.canonical_key,
                    to_key=latest.canonical_key,
                    abs_delta=round(diff, 4),
                    pct_delta=round(pct, 2) if pct is not None else None,
                    unit=latest.unit,
                    direction=direction_val,
                    formatted=fmt,
                    comparison_basis=basis_tag,
                )
            )
            alias_map[alias] = fmt

        by_metric_bucket: dict[tuple[str, str], list[ComputeFact]] = defaultdict(list)
        for f in facts:
            if (
                f.value is not None
                and f.metric not in _SPOT_METRICS
                and not f.metric.startswith("consensus_")
                and not f.metric.endswith(("_ebit_share_pct", "_assets", "_ebit_to_assets_pct"))
            ):
                by_metric_bucket[(f.metric, _period_bucket(f.period))].append(f)

        qoq_fallback_warned = False
        for (_metric, bucket), series in sorted(by_metric_bucket.items()):
            if len(series) < 2:
                continue
            if bucket == "quarterly":
                prior, c_basis = _select_prior_quarter(series)
                if prior is not None and c_basis != "unavailable":
                    _emit_delta(series[0], prior, c_basis)
                    if c_basis == "same_quarter_yoy" and series[1].period != prior.period:
                        # Also emit secondary sequential QoQ delta when available
                        _emit_delta(series[0], series[1], "sequential_qoq")
                    elif c_basis == "sequential_qoq_fallback" and not qoq_fallback_warned:
                        methodology_warnings.append(
                            "Seasonality Caution (`seasonal_qoq_only`): Prior-year matching quarter was not "
                            "available for Same-Quarter YoY comparison; sequential QoQ delta is shown instead."
                        )
                        qoq_fallback_warned = True
            elif bucket == "annual":
                _emit_delta(series[0], series[1], "annual_yoy")
            elif bucket == "half_yearly":
                # Same half across consecutive FYs (e.g. H1FY27 vs H1FY26) is a 12M YoY delta,
                # whereas adjacent halves (H2FY26 vs H1FY26) are 6M sequential HoH ([MEDIUM-2]).
                p0_u, p1_u = series[0].period.upper(), series[1].period.upper()
                if p0_u[:2] == p1_u[:2] and p0_u[:2] in ("H1", "H2"):
                    _emit_delta(series[0], series[1], "half_yearly_yoy")
                else:
                    _emit_delta(series[0], series[1], "sequential_hoh")

    # 7. Code-rendered verified Markdown tables
    markdown_tables: list[str] = []
    if facts:
        lines = [
            "| Company | Period | Basis | Metric | Value | Standard | Available From |",
            "|---|---|---|---|---|---|---|",
        ]
        for f in facts[:30]:
            std_lbl = f.accounting_standard or "—"
            avail_lbl = f.available_from.isoformat() if f.available_from else "—"
            lines.append(
                f"| {f.company_id} | {f.period} | {f.basis} | `{f.metric}` | **{f.formatted}** | {std_lbl} | {avail_lbl} |"
            )
        markdown_tables.append("\n".join(lines))

    if deltas:
        d_lines = [
            "| Alias | Comparison | Delta | Direction |",
            "|---|---|---|---|",
        ]
        for d in deltas[:15]:
            d_lines.append(f"| `{d.alias}` | {d.label} | **{d.formatted}** | `{d.direction}` |")
        markdown_tables.append("\n".join(d_lines))

    if segments:
        s_lines = [
            "| Company | Period | Segment | Revenue | EBIT | Assets |",
            "|---|---|---|---|---|---|",
        ]
        for s in segments[:20]:
            rev_s = format_metric_value(s.get("revenue_inr_crore"), "inr_crore") if s.get("revenue_inr_crore") is not None else "—"
            ebit_s = format_metric_value(s.get("ebit_inr_crore"), "inr_crore") if s.get("ebit_inr_crore") is not None else "—"
            assets_s = format_metric_value(s.get("assets_inr_crore"), "inr_crore") if s.get("assets_inr_crore") is not None else "—"
            s_lines.append(
                f"| {s.get('company_id')} | {s.get('period')} | {s.get('segment_name')} | {rev_s} | {ebit_s} | {assets_s} |"
            )
        markdown_tables.append("\n".join(s_lines))

    # 7B. Deterministic Peer Comparison Medians & Aggregate Sector P/E (Spec §9.1 #7)
    if len(resolved.company_ids) == 1 and peer_companies:
        primary_cid = resolved.company_ids[0]
        primary_co = resolved.companies.get(primary_cid)
        primary_basis = resolved.basis_by_company.get(
            primary_cid, primary_co.default_basis if primary_co else "consolidated"
        )
        _compute_peer_comparison_block(
            primary_cid=primary_cid,
            primary_co=primary_co,
            primary_basis=primary_basis,
            primary_blocked=blocked_by_company.get(primary_cid, set()),
            peer_companies=peer_companies,
            peer_financial_rows=peer_financial_rows,
            peer_market_data=peer_market_data,
            events=events,
            as_of=as_of,
            facts_by_co_metric=facts_by_co_metric,
            add_fact_fn=_add_fact,
            methodology_warnings=methodology_warnings,
            markdown_tables=markdown_tables,
        )

    markdown_tables.extend(reverse_dcf_sensitivity_tables)

    # 8. S0 Abstention Gate (Quant + Qual)
    # Never allow the Answer node to fabricate from pretraining memory when evidence is empty.
    if lane == "learn":
        if not concept_passages:
            return ComputeOutput(
                grounding_state="S0",
                abstention_reason=(
                    "No matching concept passages were retrieved from the indexed Zerodha Varsity "
                    "or custom lecture corpus for this query."
                ),
            )
        return ComputeOutput(
            grounding_state="grounded",
            methodology_warnings=methodology_warnings,
        )

    filing_or_news_passages = [
        p
        for p in concept_passages
        if p.collection in ("filings", "news")
        or p.source_name in ("exchange", "nse", "bse", "company_ir", "external_news")
    ]
    q_low = resolved.standalone_query.lower()
    _qual_pdf_only_cues = (
        "concall",
        "earnings call",
        "conference call",
        "analyst q&a",
        "analyst pushback",
        "prepared remarks",
        "management commentary",
        "caro",
        "auditor remark",
        "auditor qualification",
        "contingent liabilit",
        "msme dues",
        "ageing schedule",
        "md&a",
        "boards report",
        "board's report",
    )
    is_pure_qual_filing_query = bool(
        resolved.company_ids
        and not resolved.normalized_metrics
        and not filing_or_news_passages
        and (
            (resolved.intent == "filings_or_news" and not rpt_rows and not events and not segments)
            or any(cue in q_low for cue in _qual_pdf_only_cues)
        )
    )
    if is_pure_qual_filing_query:
        missing_pdf_keys = sorted(
            k
            for k, v in resolved.coverage_gaps.items()
            if v == "unavailable_in_poc" and k.endswith((":annual_report_pdf", ":concall_pdf"))
        )
        gap_detail = (
            f" (`unavailable_in_poc`: {', '.join(missing_pdf_keys)})"
            if missing_pdf_keys
            else ""
        )
        return ComputeOutput(
            grounding_state="S0",
            abstention_reason=(
                f"No verified Annual Report, Earnings Concall PDF, or trusted news passages were "
                f"retrieved as of {as_of.isoformat()} for companies={resolved.company_ids}"
                f"{gap_detail}."
            ),
            coverage_gaps=dict(resolved.coverage_gaps),
            methodology_warnings=methodology_warnings,
        )

    if not facts and not blocked_notices and not concept_passages:
        return ComputeOutput(
            grounding_state="S0",
            abstention_reason=(
                f"No audited financial data found in PostgreSQL as of {as_of.isoformat()} for "
                f"companies={resolved.company_ids} and metrics={resolved.normalized_metrics}."
            ),
            methodology_warnings=methodology_warnings,
        )

    if (
        lane in ("report", "research")
        and resolved.company_ids
        and not filing_or_news_passages
        and any(
            v == "unavailable_in_poc" and k.endswith((":annual_report_pdf", ":concall_pdf"))
            for k, v in resolved.coverage_gaps.items()
        )
    ):
        qual_gate_note = (
            "Qualitative PDF Coverage Gate: Annual Report / Earnings Concall PDF transcripts are "
            "marked `unavailable_in_poc` for active companies without indexed PDFs; synthesis is "
            "restricted strictly to audited XBRL SQL, SEBI Reg-23(9) RPT, segments, and exchange events."
        )
        if qual_gate_note not in methodology_warnings:
            methodology_warnings.append(qual_gate_note)

    return ComputeOutput(
        grounding_state="grounded",
        facts=facts,
        deltas=deltas,
        alias_map=alias_map,
        blocked_notices=blocked_notices,
        methodology_warnings=methodology_warnings,
        coverage_gaps=dict(resolved.coverage_gaps),
        markdown_tables=markdown_tables,
        findings=findings,
    )


def _escape_compact_cell(value: Any) -> str:
    """Escape pipe delimiters and newlines for compact single-line tabular cells."""
    if value is None:
        return ""
    return str(value).replace("|", "/").replace("\r", " ").replace("\n", " ").strip()


def format_facts_compact_table(
    facts: Sequence[ComputeFact],
    *,
    include_status: bool = False,
    include_note: bool = False,
) -> str:
    """
    Serialize `ComputeFact` rows into a lossless, deterministic, single-header pipe table
    (`[{n}]{{col1|col2|...}}`) instead of verbose `indent=2` JSON.

    Omit optional columns (`accounting_standard`, `status_tag`, `peer_percentile_band`,
    `note`) whenever no fact in `facts` populates them, cutting ~45–60% of input tokens
    while preserving 100% of aliases (`{{f:n}}`, `{{c:n}}`), values, and qualitative tags.
    """
    if not facts:
        return "None"

    cols: list[tuple[str, str]] = [
        ("alias", "alias"),
        ("company", "company_id"),
        ("period", "period"),
        ("basis", "basis"),
        ("metric", "metric"),
        ("formatted", "formatted"),
    ]
    if include_status:
        cols.append(("status", "status"))
    if any(f.accounting_standard for f in facts):
        cols.append(("accounting_standard", "accounting_standard"))
    if any(f.status_tag for f in facts):
        cols.append(("status_tag", "status_tag"))
    if any(f.peer_percentile_band for f in facts):
        cols.append(("peer_percentile_band", "peer_percentile_band"))
    if include_note and any(f.note for f in facts):
        cols.append(("note", "note"))

    header = f"[{len(facts)}]{{{'|'.join(col_name for col_name, _ in cols)}}}"
    lines = [header]
    for f in facts:
        lines.append("|".join(_escape_compact_cell(getattr(f, attr)) for _, attr in cols))
    return "\n".join(lines)


def format_deltas_compact_table(deltas: Sequence[DeltaSpec]) -> str:
    """
    Serialize signed `DeltaSpec` rows into a lossless, deterministic, single-header pipe table
    (`[{n}]{{alias|label|formatted|direction|...}}`) preserving every `{{d:n}}` alias,
    direction, and `comparison_basis` while eliminating repeated JSON keys and whitespace.
    """
    if not deltas:
        return "None"

    cols: list[tuple[str, str]] = [
        ("alias", "alias"),
        ("label", "label"),
        ("formatted", "formatted"),
        ("direction", "direction"),
    ]
    if any(d.comparison_basis is not None for d in deltas):
        cols.append(("comparison_basis", "comparison_basis"))

    header = f"[{len(deltas)}]{{{'|'.join(col_name for col_name, _ in cols)}}}"
    lines = [header]
    for d in deltas:
        lines.append("|".join(_escape_compact_cell(getattr(d, attr)) for _, attr in cols))
    return "\n".join(lines)
