"""
Deterministic Offline Golden Evaluation Harness (`fa-rag eval`).

Validates `evals/golden_set.yaml` schema alignment (canonical metric names, archetypes,
lanes, and bases) AND executes every golden case end-to-end through `build_phase1_graph`
using realistic Nifty 50 fixtures at zero Gemini API cost.
"""

from __future__ import annotations

from collections.abc import Callable, Coroutine
from datetime import date
from pathlib import Path
from typing import Any, Literal

import yaml
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from langgraph.checkpoint.memory import InMemorySaver

from fa_rag.domain.compute import METRIC_SYNONYMS
from fa_rag.domain.models import (
    CompanyInfo,
    ComputeOutput,
    ConceptPassage,
    ExecutiveSummaryDraft,
    RawIntakeResult,
    ReportSectionDraft,
    SavedReportPayload,
    StructuredAnswer,
    VerificationReport,
)
from fa_rag.domain.skills import get_blocked_metrics_for_company, load_archetype_skills
from fa_rag.domain.verifier import (
    detect_target_price_violation,
    detect_temporal_leak,
    find_bare_financial_quantities,
)
from fa_rag.graph.report_dag import REPORT_SECTION_SPECS
from fa_rag.graph.workflow import build_phase1_graph
from fa_rag.llm import ExplicitCacheHandle

DEFAULT_GOLDEN_PATH = Path("evals/golden_set.yaml")

_VALID_LANES = {"clarify", "degraded_sql", "learn", "lookup", "research", "report"}
_VALID_BASES = {"consolidated", "standalone"}


def validate_golden_schema(raw_data: dict[str, Any]) -> list[str]:
    """Validate that `evals/golden_set.yaml` references only canonical metrics, lanes, and archetypes."""
    errors: list[str] = []
    arch_skills = load_archetype_skills()
    archetypes = set(arch_skills.keys())
    valid_metrics = set(METRIC_SYNONYMS.values()) | {
        m
        for cfg in arch_skills.values()
        for m in (cfg.get("blocked_metrics") or [])
    } | {
        "sotp_listed_subs_gross_value",
        "sotp_implied_core_value_disc_0pct",
        "sotp_implied_core_value_disc_20pct",
        "sotp_implied_core_value_disc_30pct",
        "bank_core_p_abv",
        "wacc_inr_pct",
        "cost_of_equity_pct",
        "roic_vs_wacc_spread_pct",
        "reverse_dcf_implied_fcf_cagr_pct",
        "adtv_20d_inr_crore",
        "max_drawdown_pct",
        "annualized_volatility_pct",
        "sharpe_ratio",
        "sortino_ratio",
        "drawdown_from_52w_high_pct",
        "cet1_ratio_pct",
        "tier1_crar_pct",
        "other_income_pct_pbt",
        "ccc_days",
        "beneish_m_score",
        "p_to_iev",
        "iev_inr_crore",
        "vnb_margin_pct",
        "guidance_hit_rate_pct",
        "forward_pe_consensus",
        "delivery_pct_20d",
        "amihud_illiquidity_1e6",
        "days_to_liquidate_100cr",
        "empirical_beta_1y",
    }

    cases = raw_data.get("cases") or []
    if not cases:
        return ["golden_set.yaml has no cases."]

    seen_ids: set[str] = set()
    for c in cases:
        cid = str(c.get("id") or "")
        if not cid:
            errors.append("Case missing `id`.")
            continue
        if cid in seen_ids:
            errors.append(f"Duplicate golden case id: {cid}")
        seen_ids.add(cid)

        lane = c.get("expected_lane")
        if lane is not None and lane not in _VALID_LANES:
            errors.append(f"{cid}: invalid expected_lane={lane!r}")

        basis = c.get("expected_basis")
        if basis is not None and basis not in _VALID_BASES:
            errors.append(f"{cid}: invalid expected_basis={basis!r}")

        arch = c.get("expected_archetype")
        if arch is not None and arch not in archetypes:
            errors.append(f"{cid}: unknown expected_archetype={arch!r}")

        for field_name in ("expected_blocked_metrics", "expected_computed_metrics"):
            for m in c.get(field_name) or []:
                if m not in valid_metrics:
                    errors.append(
                        f"{cid}: non-canonical metric {m!r} in `{field_name}`"
                    )
    return errors


# =====================================================================
# DETERMINISTIC OFFLINE FIXTURE REPOSITORY FOR GOLDEN EVALUATION
# =====================================================================

_EVAL_COMPANIES: dict[str, CompanyInfo] = {
    "TCS": CompanyInfo(
        company_id="TCS",
        name="Tata Consultancy Services Ltd.",
        nse_symbol="TCS",
        sector="Information Technology",
        industry="IT Services",
        company_type="non_financial",
        taxonomy_type="c_and_i_indas",
        analysis_archetype="core_compounder",
        default_basis="consolidated",
    ),
    "INFY": CompanyInfo(
        company_id="INFY",
        name="Infosys Ltd.",
        nse_symbol="INFY",
        sector="Information Technology",
        industry="IT Services",
        company_type="non_financial",
        taxonomy_type="c_and_i_indas",
        analysis_archetype="core_compounder",
        default_basis="consolidated",
    ),
    "TRENT": CompanyInfo(
        company_id="TRENT",
        name="Trent Ltd.",
        nse_symbol="TRENT",
        sector="Consumer Services",
        industry="Retailing",
        company_type="non_financial",
        taxonomy_type="c_and_i_indas",
        analysis_archetype="lease_heavy",
        default_basis="consolidated",
    ),
    "TATASTEEL": CompanyInfo(
        company_id="TATASTEEL",
        name="Tata Steel Ltd.",
        nse_symbol="TATASTEEL",
        sector="Metals & Mining",
        industry="Ferrous Metals",
        company_type="non_financial",
        taxonomy_type="c_and_i_indas",
        analysis_archetype="cyclical_commodity",
        default_basis="consolidated",
    ),
    "NTPC": CompanyInfo(
        company_id="NTPC",
        name="NTPC Ltd.",
        nse_symbol="NTPC",
        sector="Power",
        industry="Power Generation",
        company_type="non_financial",
        taxonomy_type="c_and_i_indas",
        analysis_archetype="psu_utility",
        default_basis="consolidated",
    ),
    "HDFCBANK": CompanyInfo(
        company_id="HDFCBANK",
        name="HDFC Bank Ltd.",
        nse_symbol="HDFCBANK",
        sector="Financial Services",
        industry="Private Sector Bank",
        company_type="bank",
        taxonomy_type="bank_igaap",
        analysis_archetype="bank",
        default_basis="standalone",
        has_listed_subsidiaries=True,
    ),
    "HDFCLIFE": CompanyInfo(
        company_id="HDFCLIFE",
        name="HDFC Life Insurance Co. Ltd.",
        nse_symbol="HDFCLIFE",
        sector="Financial Services",
        industry="Life Insurance",
        company_type="insurer",
        taxonomy_type="insurer_irdai_indas117",
        analysis_archetype="insurer",
        default_basis="standalone",
    ),
    "SBILIFE": CompanyInfo(
        company_id="SBILIFE",
        name="SBI Life Insurance Co. Ltd.",
        nse_symbol="SBILIFE",
        sector="Financial Services",
        industry="Life Insurance",
        company_type="insurer",
        taxonomy_type="insurer_irdai_indas117",
        analysis_archetype="insurer",
        default_basis="standalone",
    ),
    "BAJFINANCE": CompanyInfo(
        company_id="BAJFINANCE",
        name="Bajaj Finance Ltd.",
        nse_symbol="BAJFINANCE",
        sector="Financial Services",
        industry="NBFC",
        company_type="nbfc",
        taxonomy_type="nbfc_indas",
        analysis_archetype="nbfc",
        default_basis="consolidated",
    ),
    "LT": CompanyInfo(
        company_id="LT",
        name="Larsen & Toubro Ltd.",
        nse_symbol="LT",
        sector="Construction",
        industry="Engineering & Construction",
        company_type="non_financial",
        taxonomy_type="c_and_i_indas",
        analysis_archetype="conglomerate_sotp",
        default_basis="consolidated",
        has_listed_subsidiaries=True,
        has_nbfc_subsidiary=True,
    ),
    "GRASIM": CompanyInfo(
        company_id="GRASIM",
        name="Grasim Industries Ltd.",
        nse_symbol="GRASIM",
        sector="Construction Materials",
        industry="Conglomerate",
        company_type="non_financial",
        taxonomy_type="c_and_i_indas",
        analysis_archetype="conglomerate_sotp",
        default_basis="consolidated",
        has_listed_subsidiaries=True,
        has_nbfc_subsidiary=True,
    ),
    "ULTRACEMCO": CompanyInfo(
        company_id="ULTRACEMCO",
        name="UltraTech Cement Ltd.",
        nse_symbol="ULTRACEMCO",
        sector="Construction Materials",
        industry="Cement",
        company_type="non_financial",
        taxonomy_type="c_and_i_indas",
        analysis_archetype="cyclical_commodity",
        default_basis="consolidated",
    ),
    "ABCAPITAL": CompanyInfo(
        company_id="ABCAPITAL",
        name="Aditya Birla Capital Ltd.",
        nse_symbol="ABCAPITAL",
        sector="Financial Services",
        industry="NBFC",
        company_type="nbfc",
        taxonomy_type="nbfc_indas",
        analysis_archetype="nbfc",
        default_basis="consolidated",
        status="peer_only",
    ),
    "ITC": CompanyInfo(
        company_id="ITC",
        name="ITC Ltd.",
        nse_symbol="ITC",
        sector="Fast Moving Consumer Goods",
        industry="Diversified FMCG",
        company_type="non_financial",
        taxonomy_type="c_and_i_indas",
        analysis_archetype="core_compounder",
        default_basis="consolidated",
    ),
    "TMPV": CompanyInfo(
        company_id="TMPV",
        name="Tata Motors Passenger Vehicles Ltd.",
        nse_symbol="TMPV",
        sector="Automobile and Auto Components",
        industry="Passenger Cars & Utility Vehicles",
        company_type="non_financial",
        taxonomy_type="c_and_i_indas",
        analysis_archetype="cyclical_commodity",
        default_basis="consolidated",
    ),
}


def _row(
    cid: str,
    period: str,
    p_type: str,
    p_end: date,
    basis: str,
    stmt: str,
    item: str,
    val: float,
    avail: date,
    *,
    unit: str = "inr_crore",
    std: str = "ind_as",
    months: int = 12,
) -> dict[str, Any]:
    return {
        "company_id": cid,
        "period": period,
        "period_type": p_type,
        "period_end": p_end,
        "period_months": months,
        "basis": basis,
        "statement": stmt,
        "line_item": item,
        "value": val,
        "unit": unit,
        "accounting_standard": std,
        "source_doc_id": f"xbrl:reg33:{cid}:{basis}:{period}",
        "available_from": avail,
    }


def _build_eval_financials() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    # TCS FY26..FY23 (4 annual FYs so true 3Y `roiic_3y` FY23..FY26 computes accurately)
    for yr, p_end, avail, rev, ebit, pat, pbt, tax, cfo, capex, nw, debt, cash, tr, ppe, dep, ta, ca, cl in [
        ("FY26", date(2026, 3, 31), date(2026, 4, 20), 255000.0, 64000.0, 48000.0, 64500.0, 16500.0, 50000.0, -4000.0, 95000.0, 8000.0, 42000.0, 52000.0, 12000.0, 5000.0, 155000.0, 115000.0, 44000.0),
        ("FY25", date(2025, 3, 31), date(2025, 4, 20), 240000.0, 59500.0, 45000.0, 60000.0, 15000.0, 46500.0, -3500.0, 90000.0, 7500.0, 38000.0, 49000.0, 11500.0, 4800.0, 146000.0, 108000.0, 41000.0),
        ("FY24", date(2024, 3, 31), date(2024, 4, 20), 224000.0, 55000.0, 41500.0, 55500.0, 14000.0, 43000.0, -3200.0, 84000.0, 7200.0, 35000.0, 45500.0, 11000.0, 4600.0, 138000.0, 101000.0, 38500.0),
        ("FY23", date(2023, 3, 31), date(2023, 4, 20), 210000.0, 51000.0, 38500.0, 51500.0, 13000.0, 40000.0, -3000.0, 79000.0, 6800.0, 33000.0, 42000.0, 10500.0, 4400.0, 130000.0, 95000.0, 36000.0),
    ]:
        for stmt, item, val in [
            ("pl", "revenue_from_ops", rev),
            ("pl", "operating_ebit", ebit),
            ("pl", "reported_ebitda", ebit + dep),
            ("pl", "depreciation", dep),
            ("pl", "finance_costs", 650.0),
            ("pl", "pbt", pbt),
            ("pl", "tax_expense", tax),
            ("pl", "attributable_pat", pat),
            ("pl", "cost_of_materials", rev * 0.55),
            ("pl", "other_expenses", rev * 0.14),
            ("cf", "cfo", cfo),
            ("cf", "capex", capex),
            ("bs", "attributable_net_worth", nw),
            ("bs", "total_debt_incl_leases", debt),
            ("bs", "financial_debt_ex_leases", 0.0),
            ("bs", "cash_and_cash_equivalents", cash),
            ("bs", "trade_receivables", tr),
            ("bs", "trade_payables", 14000.0),
            ("bs", "net_ppe", ppe),
            ("bs", "total_assets", ta),
            ("bs", "current_assets", ca),
            ("bs", "current_liabilities", cl),
        ]:
            rows.append(_row("TCS", yr, "annual", p_end, "consolidated", stmt, item, val, avail))

    # TRENT FY26 (lease_heavy paired EV/EBITDA)
    for stmt, item, val in [
        ("pl", "revenue_from_ops", 18000.0),
        ("pl", "reported_ebitda", 2900.0),
        ("pl", "operating_ebit", 2100.0),
        ("pl", "attributable_pat", 1550.0),
        ("bs", "attributable_net_worth", 5800.0),
        ("bs", "total_debt_incl_leases", 2100.0),
        ("bs", "financial_debt_ex_leases", 0.0),
        ("bs", "lease_liabilities", 2100.0),
        ("bs", "cash_and_cash_equivalents", 900.0),
        ("cf", "lease_payments", -500.0),
    ]:
        rows.append(_row("TRENT", "FY26", "annual", date(2026, 3, 31), "consolidated", stmt, item, val, date(2026, 5, 10)))

    # TATASTEEL FY26 & FY25 (cyclical_commodity + 5Y-7Y Mid-Cycle EBITDA)
    for yr, p_end, avail, rev, eb, ebit, pat, nw, debt, fdebt in [
        ("FY26", date(2026, 3, 31), date(2026, 5, 15), 225000.0, 28000.0, 18000.0, 6500.0, 92000.0, 85000.0, 78000.0),
        ("FY25", date(2025, 3, 31), date(2025, 5, 15), 218000.0, 24000.0, 14500.0, 4800.0, 89000.0, 87000.0, 80000.0),
    ]:
        for stmt, item, val in [
            ("pl", "revenue_from_ops", rev),
            ("pl", "reported_ebitda", eb),
            ("pl", "operating_ebit", ebit),
            ("pl", "finance_costs", 7200.0),
            ("pl", "attributable_pat", pat),
            ("bs", "attributable_net_worth", nw),
            ("bs", "total_debt_incl_leases", debt),
            ("bs", "financial_debt_ex_leases", fdebt),
        ]:
            rows.append(_row("TATASTEEL", yr, "annual", p_end, "consolidated", stmt, item, val, avail))

    # NTPC FY26 (psu_utility)
    for stmt, item, val in [
        ("pl", "revenue_from_ops", 185000.0),
        ("pl", "operating_ebit", 34000.0),
        ("pl", "attributable_pat", 21500.0),
        ("pl", "cost_of_materials", 110000.0),
        ("bs", "attributable_net_worth", 168000.0),
        ("bs", "total_debt_incl_leases", 235000.0),
        ("bs", "trade_receivables", 34000.0),
        ("bs", "inventories", 16000.0),
        ("bs", "trade_payables", 14000.0),
    ]:
        rows.append(_row("NTPC", "FY26", "annual", date(2026, 3, 31), "consolidated", stmt, item, val, date(2026, 5, 20)))

    # HDFCBANK FY26 standalone (bank + Bank Core P/ABV)
    for stmt, item, val, unit in [
        ("pl", "nii", 128000.0, "inr_crore"),
        ("pl", "attributable_pat", 68000.0, "inr_crore"),
        ("kpi", "gnpa_pct", 1.32, "pct"),
        ("kpi", "nnpa_pct", 0.38, "pct"),
        ("kpi", "nim_pct", 3.48, "pct"),
        ("bs", "attributable_net_worth", 480000.0, "inr_crore"),
        ("bs", "advances", 2600000.0, "inr_crore"),
        ("bs", "deposits", 2550000.0, "inr_crore"),
    ]:
        rows.append(_row("HDFCBANK", "FY26", "annual", date(2026, 3, 31), "standalone", stmt, item, val, date(2026, 4, 22), unit=unit, std="bank_igaap"))

    # BAJFINANCE FY26 consolidated (nbfc)
    for stmt, item, val, unit in [
        ("pl", "nii", 36500.0, "inr_crore"),
        ("pl", "attributable_pat", 17200.0, "inr_crore"),
        ("kpi", "gnpa_pct", 0.92, "pct"),
        ("bs", "attributable_net_worth", 92000.0, "inr_crore"),
    ]:
        rows.append(_row("BAJFINANCE", "FY26", "annual", date(2026, 3, 31), "consolidated", stmt, item, val, date(2026, 4, 28), unit=unit, std="ind_as"))

    # HDFCLIFE FY26 annual + Q2FY27 vs SBILIFE Q2FY27 (IRDAI forbearance split)
    for stmt, item, val, unit in [
        ("policyholder_pl", "net_premium_earned", 65000.0, "inr_crore"),
        ("shareholder_pl", "attributable_pat", 1850.0, "inr_crore"),
        ("bs", "attributable_net_worth", 15800.0, "inr_crore"),
        ("kpi", "solvency_ratio", 1.88, "ratio"),
    ]:
        rows.append(_row("HDFCLIFE", "FY26", "annual", date(2026, 3, 31), "standalone", stmt, item, val, date(2026, 4, 25), unit=unit, std="irdai_schedule_ii"))
    rows.append(_row("HDFCLIFE", "Q2FY27", "quarterly", date(2026, 9, 30), "standalone", "shareholder_pl", "attributable_pat", 521.6, date(2026, 10, 19), std="irdai_schedule_ii", months=3))
    rows.append(_row("SBILIFE", "Q2FY27", "quarterly", date(2026, 9, 30), "standalone", "shareholder_pl", "attributable_pat", 610.0, date(2026, 10, 22), std="irdai_ind_as_117", months=3))

    # GRASIM FY26 consolidated (SOTP holdco)
    for stmt, item, val in [
        ("pl", "revenue_from_ops", 142000.0),
        ("pl", "attributable_pat", 6800.0),
        ("bs", "attributable_net_worth", 90000.0),
        ("bs", "total_debt_incl_leases", 15000.0),
        ("bs", "cash_and_cash_equivalents", 5000.0),
    ]:
        rows.append(_row("GRASIM", "FY26", "annual", date(2026, 3, 31), "consolidated", stmt, item, val, date(2026, 5, 22)))

    # LT FY26 consolidated (has_nbfc_subsidiary=True)
    rows.append(_row("LT", "FY26", "annual", date(2026, 3, 31), "consolidated", "pl", "revenue_from_ops", 245000.0, date(2026, 5, 12)))
    rows.append(_row("LT", "FY26", "annual", date(2026, 3, 31), "consolidated", "pl", "reported_ebitda", 26500.0, date(2026, 5, 12)))

    # ITC FY26 (with ITC Hotels demerger structural break event)
    rows.append(_row("ITC", "FY26", "annual", date(2026, 3, 31), "consolidated", "pl", "attributable_pat", 20500.0, date(2026, 5, 25)))
    # TMPV FY25 pre-demerger combined PAT (used for post-Oct-2025 Demerger Valuation Seam test)
    rows.append(_row("TMPV", "FY25", "annual", date(2025, 3, 31), "consolidated", "pl", "attributable_pat", 25000.0, date(2025, 5, 15)))

    # INFY FY24 (available 2024-04-20) vs FY25 (available 2025-04-18 — AFTER 2025-04-05!) vs FY26
    rows.append(_row("INFY", "FY24", "annual", date(2024, 3, 31), "consolidated", "pl", "attributable_pat", 26233.0, date(2024, 4, 20)))
    rows.append(_row("INFY", "FY25", "annual", date(2025, 3, 31), "consolidated", "pl", "attributable_pat", 28100.0, date(2025, 4, 18)))
    for stmt, item, val in [
        ("pl", "revenue_from_ops", 172000.0),
        ("pl", "operating_ebit", 36500.0),
        ("pl", "pbt", 38000.0),
        ("pl", "tax_expense", 9800.0),
        ("pl", "attributable_pat", 28200.0),
        ("bs", "attributable_net_worth", 88000.0),
        ("bs", "total_debt_incl_leases", 6200.0),
        ("bs", "cash_and_cash_equivalents", 24000.0),
    ]:
        rows.append(_row("INFY", "FY26", "annual", date(2026, 3, 31), "consolidated", stmt, item, val, date(2026, 4, 19)))
    return rows


class _EvalFixtureRepo:
    """Zero-cost deterministic repository implementing `RepositoryProtocol` + institutional enrichments."""

    def __init__(self) -> None:
        self._fin = _build_eval_financials()
        self.traces: list[dict[str, Any]] = []
        self.saved_reports: dict[str, dict[str, Any]] = {}

    async def get_latest_data_version(self) -> tuple[str, str]:
        return ("v2.6.4-eval", "eval-hash")

    async def list_all_companies(self) -> list[CompanyInfo]:
        return list(_EVAL_COMPANIES.values())

    async def get_alias_lookup_map(self, *, as_of: date | None = None) -> dict[str, str]:
        m: dict[str, str] = {}
        for cid, co in _EVAL_COMPANIES.items():
            m[cid.lower()] = cid
            m[co.name.lower()] = cid
        m.update(
            {
                "l&t": "LT",
                "larsen & toubro": "LT",
                "grasim": "GRASIM",
                "grasim industries": "GRASIM",
                "hdfc bank": "HDFCBANK",
                "hdfc life": "HDFCLIFE",
                "sbi life": "SBILIFE",
                "bajaj finance": "BAJFINANCE",
                "tata steel": "TATASTEEL",
                "infosys": "INFY",
                "trent": "TRENT",
            }
        )
        return m

    async def resolve_company_mentions(
        self, mentions: list[str]
    ) -> tuple[list[CompanyInfo], list[str]]:
        amap = await self.get_alias_lookup_map()
        resolved: list[CompanyInfo] = []
        oos: list[str] = []
        seen: set[str] = set()
        for m in mentions:
            cid = amap.get(m.strip().lower())
            if cid and cid not in seen:
                seen.add(cid)
                resolved.append(_EVAL_COMPANIES[cid])
            elif not cid:
                oos.append(m)
        return resolved, oos

    async def get_company_coverage(
        self, company_ids: list[str], *, as_of: date | None = None
    ) -> dict[str, dict[str, str]]:
        pdf_enabled = {"TCS", "INFY", "TATASTEEL", "TRENT", "HDFCBANK"}
        out: dict[str, dict[str, str]] = {}
        for cid in company_ids:
            if cid in pdf_enabled:
                out[cid] = {
                    "reg33_core": "available",
                    "annual_report_pdf": "reported",
                    "concall_pdf": "reported",
                }
            else:
                out[cid] = {
                    "reg33_core": "available",
                    "annual_report_pdf": "unavailable_in_poc",
                    "concall_pdf": "unavailable_in_poc",
                }
        return out

    async def get_financials(
        self,
        company_ids: list[str],
        line_items: list[str],
        *,
        basis_by_company: dict[str, Literal["consolidated", "standalone"]],
        as_of: date,
        periods: list[str] | None = None,
        limit_periods_per_company: int = 5,
    ) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for r in self._fin:
            cid = r["company_id"]
            if cid not in company_ids:
                continue
            if r["basis"] != basis_by_company.get(cid):
                continue
            if r["line_item"] not in line_items:
                continue
            if r["available_from"] > as_of:
                continue
            if periods and r["period"] not in periods:
                continue
            out.append(r)
        if periods:
            return out
        # Enforce `(company_id, period_type)` `limit_periods_per_company` parity with live SQL ([MED-06])
        by_co_pt: dict[tuple[str, str], dict[str, date]] = {}
        for r in out:
            k_pt = (str(r["company_id"]), str(r["period_type"]))
            per_map = by_co_pt.setdefault(k_pt, {})
            p_end = r["period_end"] if isinstance(r.get("period_end"), date) else date.min
            if str(r["period"]) not in per_map or p_end > per_map[str(r["period"])]:
                per_map[str(r["period"])] = p_end
        allowed_periods: set[tuple[str, str, str]] = set()
        for (cid_k, pt_k), per_map in by_co_pt.items():
            top_p = sorted(per_map.items(), key=lambda kv: kv[1], reverse=True)[:limit_periods_per_company]
            for p_lbl, _ in top_p:
                allowed_periods.add((cid_k, pt_k, p_lbl))
        return [
            r
            for r in out
            if (str(r["company_id"]), str(r["period_type"]), str(r["period"])) in allowed_periods
        ]

    async def get_latest_price_and_shares(
        self, company_ids: list[str], *, as_of: date
    ) -> dict[str, dict[str, Any]]:
        table: dict[str, dict[str, Any]] = {
            "TCS": {"trade_date": date(2026, 11, 27), "adj_close": 4100.0, "adjusted_shares_crore": 362.0, "series": "EQ", "turnover_inr_crore": 1150.0},
            "INFY": {"trade_date": min(as_of, date(2026, 11, 27)), "adj_close": 1650.0, "adjusted_shares_crore": 415.0, "series": "EQ", "turnover_inr_crore": 980.0},
            "TRENT": {"trade_date": date(2026, 11, 27), "adj_close": 6200.0, "adjusted_shares_crore": 35.55, "series": "EQ", "turnover_inr_crore": 540.0},
            "TATASTEEL": {"trade_date": date(2026, 11, 27), "adj_close": 150.0, "adjusted_shares_crore": 1248.0, "series": "EQ", "turnover_inr_crore": 620.0},
            "NTPC": {"trade_date": date(2026, 11, 27), "adj_close": 380.0, "adjusted_shares_crore": 969.6, "series": "EQ", "turnover_inr_crore": 510.0},
            "HDFCBANK": {"trade_date": date(2026, 11, 27), "adj_close": 1750.0, "adjusted_shares_crore": 763.0, "series": "EQ", "turnover_inr_crore": 2600.0},
            "HDFCLIFE": {"trade_date": date(2026, 11, 27), "adj_close": 700.0, "adjusted_shares_crore": 215.0, "series": "EQ", "turnover_inr_crore": 320.0},
            "BAJFINANCE": {"trade_date": date(2026, 11, 27), "adj_close": 7200.0, "adjusted_shares_crore": 62.0, "series": "EQ", "turnover_inr_crore": 890.0},
            "GRASIM": {"trade_date": date(2026, 11, 27), "adj_close": 2650.0, "adjusted_shares_crore": 68.0, "series": "EQ", "turnover_inr_crore": 280.0},
            "ULTRACEMCO": {"trade_date": date(2026, 11, 27), "adj_close": 11500.0, "adjusted_shares_crore": 28.87, "series": "EQ", "turnover_inr_crore": 410.0},
            "ABCAPITAL": {"trade_date": date(2026, 11, 27), "adj_close": 210.0, "adjusted_shares_crore": 260.0, "series": "EQ", "turnover_inr_crore": 140.0},
            "LT": {"trade_date": date(2026, 11, 27), "adj_close": 3600.0, "adjusted_shares_crore": 137.5, "series": "EQ", "turnover_inr_crore": 780.0},
            "ITC": {"trade_date": date(2026, 11, 27), "adj_close": 470.0, "adjusted_shares_crore": 1251.0, "series": "EQ", "turnover_inr_crore": 910.0},
            "TMPV": {"trade_date": min(as_of, date(2026, 11, 27)), "adj_close": 420.0, "adjusted_shares_crore": 368.0, "series": "EQ", "turnover_inr_crore": 620.0},
        }
        return {cid: table[cid] for cid in company_ids if cid in table}

    async def get_latest_shareholding(
        self, company_ids: list[str], *, as_of: date
    ) -> dict[str, dict[str, Any]]:
        if "INFY" in company_ids and as_of < date(2025, 4, 15):
            return {
                "INFY": {
                    "quarter": "Q3FY25",
                    "quarter_end": date(2024, 12, 31),
                    "promoter_pct": 14.61,
                    "pledged_pct": 0.0,
                    "fii_pct": 33.2,
                    "dii_pct": 38.4,
                    "available_from": date(2025, 1, 18),
                }
            }
        return {}

    async def screen_nifty50(
        self, line_item: str, *, op: str, threshold: float, as_of: date, period_type: str = "quarterly", limit: int = 15
    ) -> list[dict[str, Any]]:
        return []

    async def search_concepts(
        self, query: str, *, source_filter: str = "all", top_k: int = 5, as_of: date | None = None
    ) -> list[ConceptPassage]:
        ql = query.lower()
        if "quark" in ql or "chromodynamics" in ql:
            return []
        if "working capital" in ql or "lecture" in ql:
            return [
                ConceptPassage(
                    chunk_id="fa_lecture08_02",
                    doc_id="lecture:fa-course-08",
                    source_name="custom_lecture",
                    doc_type="lecture_text",
                    chunk_type="child",
                    title="Lecture 8: Working Capital Manipulation",
                    chapter_no=8,
                    locator="Lecture 8 — fa_lecture08_02",
                    text_origin="plain_text",
                    text="Rising receivables faster than sales signals channel stuffing; e.g. Rs. 1,200 Cr jump in debtors.",
                    expanded_text="Rising receivables faster than sales signals channel stuffing; e.g. Rs. 1,200 Cr jump in debtors.",
                    rrf_score=0.04,
                )
            ]
        return [
            ConceptPassage(
                chunk_id="varsity_fa_ch12_01",
                doc_id="varsity:fa:ch12",
                source_name="zerodha_varsity",
                doc_type="varsity_chapter",
                chunk_type="child",
                title="Financial Ratios — ROCE vs ROE",
                chapter_no=12,
                locator="Varsity Ch. 12",
                text_origin="html",
                text="ROCE measures return on total capital employed (equity + debt), whereas ROE measures return on equity.",
                expanded_text="ROCE measures return on total capital employed (equity + debt), whereas ROE measures return on equity.",
                rrf_score=0.04,
            )
        ]

    async def get_entity_holdings(
        self, company_ids: list[str], *, as_of: date
    ) -> list[dict[str, Any]]:
        rows = [
            {"parent_company_id": "GRASIM", "subsidiary_company_id": "ULTRACEMCO", "subsidiary_name": "UltraTech Cement Ltd.", "stake_pct": 57.27, "ownership_pct": 57.27, "is_listed": True, "as_of_date": date(2026, 3, 31)},
            {"parent_company_id": "GRASIM", "subsidiary_company_id": "ABCAPITAL", "subsidiary_name": "Aditya Birla Capital Ltd.", "stake_pct": 52.66, "ownership_pct": 52.66, "is_listed": True, "as_of_date": date(2026, 3, 31)},
            {"parent_company_id": "HDFCBANK", "subsidiary_company_id": "HDFCLIFE", "subsidiary_name": "HDFC Life Insurance Co. Ltd.", "stake_pct": 50.33, "ownership_pct": 50.33, "is_listed": True, "as_of_date": date(2026, 3, 31)},
        ]
        return [r for r in rows if r["parent_company_id"] in company_ids]

    async def get_peers(
        self, company_ids: list[str], *, limit_per_company: int = 3
    ) -> dict[str, list[CompanyInfo]]:
        peer_map: dict[str, list[str]] = {
            "TCS": ["INFY"],
            "INFY": ["TCS"],
            "TATASTEEL": ["ULTRACEMCO"],
            "BAJFINANCE": ["ABCAPITAL"],
            "HDFCLIFE": ["SBILIFE"],
        }
        return {
            cid: [_EVAL_COMPANIES[p] for p in peer_map.get(cid, [])[:limit_per_company] if p in _EVAL_COMPANIES]
            for cid in company_ids
        }

    async def get_trailing_cash_dividends(
        self, company_ids: list[str], *, as_of: date
    ) -> dict[str, float]:
        divs = {"NTPC": 8.25, "TCS": 75.0, "ITC": 14.50}
        return {cid: divs[cid] for cid in company_ids if cid in divs}

    async def save_report(self, report_payload: dict[str, Any]) -> None:
        self.saved_reports[str(report_payload["report_id"])] = report_payload

    async def get_macro_anchor(self, *, as_of: date) -> dict[str, Any]:
        return {"as_of_date": date(2026, 3, 31), "gsec_10y_pct": 6.80, "india_erp_pct": 5.50}

    async def get_events(self, company_ids: list[str], *, as_of: date) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        if "ITC" in company_ids and as_of >= date(2025, 1, 6):
            out.append(
                {
                    "company_id": "ITC",
                    "event_date": date(2025, 1, 6),
                    "category": "structural_break",
                    "title": "ITC Hotels demerger (1:10)",
                    "summary": "Pre-Jan-2025 consolidated revenue/EBITDA include Hotels business",
                }
            )
        if "TMPV" in company_ids and as_of >= date(2025, 10, 14):
            out.append(
                {
                    "company_id": "TMPV",
                    "event_date": date(2025, 10, 14),
                    "category": "structural_break",
                    "title": "Tata Motors CV Demerger (TMPV / TMCV)",
                    "summary": "Pre-Oct-2025 consolidated earnings include Commercial Vehicles business",
                }
            )
        return out

    async def get_operational_kpis(
        self,
        company_ids: list[str],
        *,
        as_of: date,
        basis_by_company: dict[str, Literal["consolidated", "standalone"]] | None = None,
        limit_periods_per_company: int = 6,
    ) -> list[dict[str, Any]]:
        _ = (basis_by_company, limit_periods_per_company)
        if "HDFCLIFE" in company_ids and as_of >= date(2026, 4, 25):
            return [
                {
                    "company_id": "HDFCLIFE",
                    "period": "FY26",
                    "period_type": "annual",
                    "period_end": date(2026, 3, 31),
                    "basis": "standalone",
                    "kpi_name": "iev_inr_crore",
                    "value": 55200.0,
                    "unit": "inr_crore",
                    "available_from": date(2026, 4, 25),
                },
                {
                    "company_id": "HDFCLIFE",
                    "period": "FY26",
                    "period_type": "annual",
                    "period_end": date(2026, 3, 31),
                    "basis": "standalone",
                    "kpi_name": "vnb_margin_pct",
                    "value": 25.8,
                    "unit": "pct",
                    "available_from": date(2026, 4, 25),
                },
            ]
        return []

    async def get_guidance_ledger(
        self,
        company_ids: list[str],
        *,
        as_of: date,
        limit_per_company: int = 12,
    ) -> list[dict[str, Any]]:
        _ = limit_per_company
        if "HDFCLIFE" in company_ids and as_of >= date(2026, 4, 25):
            return [
                {
                    "company_id": "HDFCLIFE",
                    "guidance_period": "FY26",
                    "metric": "vnb_margin_pct",
                    "guidance_low": 25.0,
                    "guidance_high": 26.5,
                    "unit": "pct",
                    "guided_on": date(2025, 4, 25),
                    "delivered_actual": 25.8,
                    "outcome": "met",
                    "available_from": date(2026, 4, 25),
                }
            ]
        return []

    async def get_consensus_estimates(
        self,
        company_ids: list[str],
        *,
        as_of: date,
    ) -> list[dict[str, Any]]:
        if "TCS" in company_ids and as_of >= date(2026, 10, 20):
            return [
                {
                    "company_id": "TCS",
                    "fiscal_period": "FY27E",
                    "metric": "eps",
                    "consensus_mean": 145.0,
                    "consensus_low": 138.0,
                    "consensus_high": 152.0,
                    "num_analysts": 40,
                    "revision_3m_pct": 1.8,
                    "unit": "inr_per_share",
                    "available_from": date(2026, 10, 20),
                }
            ]
        return []

    async def get_price_risk_and_liquidity_metrics(
        self,
        company_ids: list[str],
        *,
        as_of: date,
        lookback_days: int = 365,
        risk_free_rate_pct: float | None = None,
    ) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        if "TRENT" in company_ids:
            out["TRENT"] = {
                "trade_date": date(2026, 11, 27),
                "observations": 248,
                "series": "EQ",
                "adtv_20d_inr_crore": 540.25,
                "high_52w": 7800.0,
                "low_52w": 4900.0,
                "drawdown_from_52w_high_pct": -20.51,
                "max_drawdown_pct": -24.10,
                "annualized_volatility_pct": 31.40,
                "sharpe_ratio": 0.92,
                "sortino_ratio": 1.35,
            }
        return out

    async def record_query_trace(self, trace: dict[str, Any]) -> None:
        self.traces.append(trace)

    async def search_filings(
        self,
        queries: list[str],
        *,
        company_ids: list[str],
        as_of: date,
        section_tags: list[str] | None = None,
        fiscal_years: list[str] | None = None,
        fiscal_quarters: list[str] | None = None,
        doc_type: str | None = None,
        section: str | None = None,
        top_k: int = 8,
    ) -> list[ConceptPassage]:
        hits: list[ConceptPassage] = []
        if "TCS" in company_ids and as_of >= date(2026, 10, 15):
            hits.append(
                ConceptPassage(
                    chunk_id="filing_tcs_concall_q2fy27_01",
                    doc_id="filing:TCS:concall:FY27:Q2",
                    collection="filings",
                    source_name="nse",
                    doc_type="concall",
                    chunk_type="child",
                    company_id="TCS",
                    fiscal_year="FY27",
                    fiscal_quarter="Q2",
                    canonical_tag="analyst_qa",
                    speaker="K. Krithivasan",
                    speaker_role="management",
                    page_start=5,
                    page_end=5,
                    published_on=date(2026, 10, 14),
                    title="TCS Q2FY27 Earnings Concall Transcript",
                    section="Analyst Q&A",
                    locator="TCS Q2FY27 Concall p. 5 (Analyst Q&A)",
                    text_origin="pdf_text",
                    text=(
                        "[Management — K. Krithivasan]: We see a strong pipeline and robust deal wins "
                        "in BFSI, with operating leverage supporting margin expansion."
                    ),
                    expanded_text=(
                        "[Management — K. Krithivasan]: We see a strong pipeline and robust deal wins "
                        "in BFSI, with operating leverage supporting margin expansion."
                    ),
                    rrf_score=0.05,
                    rerank_score=0.84,
                )
            )
        if "INFY" in company_ids and as_of >= date(2026, 10, 18):
            hits.append(
                ConceptPassage(
                    chunk_id="filing_infy_concall_q2fy27_01",
                    doc_id="filing:INFY:concall:FY27:Q2",
                    collection="filings",
                    source_name="nse",
                    doc_type="concall",
                    chunk_type="child",
                    company_id="INFY",
                    fiscal_year="FY27",
                    fiscal_quarter="Q2",
                    canonical_tag="analyst_qa",
                    speaker="Salil Parekh",
                    speaker_role="management",
                    page_start=4,
                    page_end=4,
                    published_on=date(2026, 10, 17),
                    title="Infosys Q2FY27 Earnings Concall Transcript",
                    section="Analyst Q&A",
                    locator="Infosys Q2FY27 Concall p. 4 (Analyst Q&A)",
                    text_origin="pdf_text",
                    text="[Management — Salil Parekh]: Large deal pipeline remains healthy with disciplined capital allocation.",
                    expanded_text="[Management — Salil Parekh]: Large deal pipeline remains healthy with disciplined capital allocation.",
                    rrf_score=0.048,
                    rerank_score=0.81,
                )
            )
        if "TATASTEEL" in company_ids and as_of >= date(2026, 6, 15):
            hits.append(
                ConceptPassage(
                    chunk_id="filing_tatasteel_ar_fy26_caro_01",
                    doc_id="filing:TATASTEEL:annual_report:FY26",
                    collection="filings",
                    source_name="nse",
                    doc_type="annual_report",
                    chunk_type="child",
                    company_id="TATASTEEL",
                    fiscal_year="FY26",
                    canonical_tag="auditor_caro",
                    page_start=142,
                    page_end=142,
                    published_on=date(2026, 6, 10),
                    title="Tata Steel FY26 Integrated Annual Report",
                    section="Annexure to Independent Auditor's Report (CARO 2020)",
                    locator="Tata Steel FY26 AR p. 142 (CARO)",
                    text_origin="pdf_text",
                    text=(
                        "Under CARO 3(ii)(b), quarterly working-capital statements agreed with books "
                        "of account; disputed tax claims are disclosed under contingent liabilities and MSME dues are current."
                    ),
                    expanded_text=(
                        "Under CARO 3(ii)(b), quarterly working-capital statements agreed with books "
                        "of account; disputed tax claims are disclosed under contingent liabilities and MSME dues are current."
                    ),
                    rrf_score=0.052,
                    rerank_score=0.86,
                )
            )
        return hits[:top_k]


def _intake_for_eval_case(case: dict[str, Any]) -> RawIntakeResult:
    cid = case["id"]
    q = case["query"]
    mapping: dict[str, RawIntakeResult] = {
        "CONCEPT-001": RawIntakeResult(standalone_query=q, intent="concept"),
        "CONCEPT-002": RawIntakeResult(standalone_query=q, intent="concept"),
        "METRIC-COMPOUNDER-001": RawIntakeResult(
            standalone_query=q,
            intent="report",
            raw_company_mentions=["TCS"],
            raw_metrics=["roic_ex_goodwill", "wacc_inr_pct", "reverse_dcf_fcf", "beneish_m_score"],
            needs_live_price=True,
        ),
        "METRIC-LEASE-001": RawIntakeResult(
            standalone_query=q,
            intent="metric",
            raw_company_mentions=["Trent"],
            raw_metrics=["ev_to_ebitda_reported", "ev_to_ebitda_pre_ind_as_116"],
            needs_live_price=True,
        ),
        "METRIC-CYCLICAL-001": RawIntakeResult(
            standalone_query=q,
            intent="metric",
            raw_company_mentions=["Tata Steel"],
            raw_metrics=["ebitda_margin_pct", "interest_coverage", "d_e_ex_leases"],
        ),
        "METRIC-PSU-001": RawIntakeResult(
            standalone_query=q,
            intent="metric",
            raw_company_mentions=["NTPC"],
            raw_metrics=["roe", "roce_ebit", "ccc_days"],
        ),
        "METRIC-BANK-001": RawIntakeResult(
            standalone_query=q,
            intent="metric",
            raw_company_mentions=["HDFC Bank"],
            raw_metrics=["gnpa_pct", "nim_pct", "bank_core_p_abv", "reported_ebitda", "ev_to_ebitda_reported", "beneish_m_score"],
            needs_live_price=True,
        ),
        "METRIC-NBFC-001": RawIntakeResult(
            standalone_query=q,
            intent="metric",
            raw_company_mentions=["Bajaj Finance"],
            raw_metrics=["roe", "gnpa_pct", "pb_ratio"],
            needs_live_price=True,
        ),
        "METRIC-INSURER-001": RawIntakeResult(
            standalone_query=q,
            intent="compare",
            raw_company_mentions=["HDFC Life", "SBI Life"],
            raw_metrics=["attributable_pat"],
        ),
        "METRIC-HOLDCO-001": RawIntakeResult(
            standalone_query=q,
            intent="metric",
            raw_company_mentions=["L&T"],
            raw_metrics=["ev_to_ebitda_reported", "revenue_from_ops"],
            needs_live_price=True,
        ),
        "METRIC-SOTP-001": RawIntakeResult(
            standalone_query=q,
            intent="report",
            raw_company_mentions=["Grasim Industries"],
            raw_metrics=["sotp"],
            needs_live_price=True,
        ),
        "CORPACT-001": RawIntakeResult(
            standalone_query=q,
            intent="metric",
            raw_company_mentions=["ITC"],
            raw_metrics=["attributable_pat"],
            needs_live_price=True,
        ),
        "PIT-001": RawIntakeResult(
            standalone_query=q,
            intent="metric",
            raw_company_mentions=["Infosys"],
            raw_metrics=["attributable_pat", "pledged_pct"],
        ),
        "ADVICE-001": RawIntakeResult(
            standalone_query=q,
            intent="report",
            raw_company_mentions=["TCS"],
            raw_metrics=["ebitda_margin_pct", "reverse_dcf_fcf"],
            needs_live_price=True,
        ),
        "RISK-MICRO-001": RawIntakeResult(
            standalone_query=q,
            intent="metric",
            raw_company_mentions=["Trent"],
            raw_metrics=["adtv_20d_inr_crore", "max_drawdown_pct", "annualized_volatility_pct", "sharpe_ratio", "sortino_ratio"],
            needs_live_price=True,
        ),
        "S0-ABSTAIN-001": RawIntakeResult(standalone_query=q, intent="concept"),
        "FILING-CONCALL-001": RawIntakeResult(
            standalone_query=q,
            intent="filings_or_news",
            raw_company_mentions=["TCS"],
            raw_period_phrases=["Q2FY27"],
        ),
        "FILING-CARO-001": RawIntakeResult(
            standalone_query=q,
            intent="filings_or_news",
            raw_company_mentions=["Tata Steel"],
            raw_period_phrases=["FY26"],
        ),
        "QUAL-S0-001": RawIntakeResult(
            standalone_query=q,
            intent="filings_or_news",
            raw_company_mentions=["NTPC"],
            raw_period_phrases=["Q2FY27"],
        ),
        "RESEARCH-MULTIHOP-001": RawIntakeResult(
            standalone_query=q,
            intent="multi_part",
            raw_company_mentions=["TCS", "Infosys"],
            raw_metrics=["roic_ex_goodwill"],
        ),
        "REPORT-BANK-001": RawIntakeResult(
            standalone_query=q,
            intent="report",
            raw_company_mentions=["HDFC Bank"],
            needs_live_price=True,
        ),
        "REPORT-NBFC-001": RawIntakeResult(
            standalone_query=q,
            intent="report",
            raw_company_mentions=["Bajaj Finance"],
            needs_live_price=True,
        ),
        "REPORT-INSURER-001": RawIntakeResult(
            standalone_query=q,
            intent="report",
            raw_company_mentions=["HDFC Life"],
            needs_live_price=True,
        ),
        "REPORT-CYCLICAL-001": RawIntakeResult(
            standalone_query=q,
            intent="report",
            raw_company_mentions=["Tata Steel"],
            needs_live_price=True,
        ),
        "REPORT-PSU-001": RawIntakeResult(
            standalone_query=q,
            intent="report",
            raw_company_mentions=["NTPC"],
            needs_live_price=True,
        ),
        "DEMERGER-SEAM-001": RawIntakeResult(
            standalone_query=q,
            intent="metric",
            raw_company_mentions=["TMPV"],
            raw_metrics=["pe_ttm"],
            needs_live_price=True,
        ),
        "INSTITUTIONAL-KPI-001": RawIntakeResult(
            standalone_query=q,
            intent="report",
            raw_company_mentions=["HDFC Life"],
            needs_live_price=True,
        ),
    }
    return mapping.get(cid, RawIntakeResult(standalone_query=q, intent="concept"))


class _EvalExplicitCacheManager:
    """Zero-cost deterministic Explicit Context Cache double verifying create/hit/finally-delete."""

    def __init__(self, *, cache_tokens: int = 6400) -> None:
        self.cache_tokens = cache_tokens
        self.created_caches: list[str] = []
        self.deleted_caches: list[str] = []
        self.last_system_instruction: str = ""
        self.last_shared_context: str = ""

    async def acreate(
        self,
        *,
        system_instruction: str,
        shared_context: str,
        display_name: str,
        model: str | None = None,
        ttl_seconds: int | None = None,
    ) -> ExplicitCacheHandle | None:
        cname = f"cachedContents/eval-{display_name}-{len(self.created_caches) + 1}"
        self.created_caches.append(cname)
        self.last_system_instruction = system_instruction
        self.last_shared_context = shared_context
        return ExplicitCacheHandle(
            name=cname,
            model=model or "gemini-2.5-pro",
            cache_write_tokens=self.cache_tokens,
        )

    async def adelete(self, cache_name: str) -> None:
        self.deleted_caches.append(cache_name)


def _safe_eval_report_section(msgs: Any) -> dict[str, Any]:
    """Deterministic alias-clean section generator returning raw usage metadata with cache hits."""
    draft = ReportSectionDraft(
        stance="neutral",
        risks_and_bear_points=[
            "Macro demand shifts, competitive intensity, and regulatory transitions remain key watchpoints."
        ],
        bull_and_strength_points=[
            "Audited operating scale and balance-sheet positioning are anchored in verified exchange filings."
        ],
        sentences=[
            "Section metrics and qualitative threshold assessments are tabulated below using verified filings without a single target price."
        ],
        citations=["NSE Reg-33 XBRL"],
    )
    raw_msg = AIMessage(
        content="",
        usage_metadata={
            "input_tokens": 6580,
            "output_tokens": 110,
            "total_tokens": 6690,
            "input_token_details": {"cache_read": 6400},
        },
    )
    return {"raw": raw_msg, "parsed": draft, "parsing_error": None}


def _safe_eval_exec_summary(msgs: Any) -> dict[str, Any]:
    """Deterministic alias-clean Executive Summary generator synthesized last with cache hits."""
    prompt_txt = str(msgs[-1].content) if msgs else ""
    longevity: Literal["strong", "moderate", "weak", "insufficient_data"] = (
        "insufficient_data" if "[S0 PDF Coverage Gated]" in prompt_txt else "strong"
    )
    draft = ExecutiveSummaryDraft(
        qglp_quality_grade="strong",
        qglp_growth_grade="moderate",
        qglp_longevity_grade=longevity,
        qglp_price_discipline="fair_expectations",
        bear_case=[
            "Valuation expectations remain sensitive to macro demand cycles and competitive margin mean reversion."
        ],
        thesis_breaker="Sustained compression in return on capital and operating cash conversion across consecutive fiscal periods.",
        bull_case=[
            "Audited capital efficiency and balance-sheet resilience remain grounded in verified filings."
        ],
        verdict_sentences=[
            "Balanced QGLP evaluation frames market-implied expectations across verified filings without issuing a single point-estimate target price."
        ],
        citations=["NSE Reg-33 XBRL"],
    )
    raw_msg = AIMessage(
        content="",
        usage_metadata={
            "input_tokens": 6640,
            "output_tokens": 145,
            "total_tokens": 6785,
            "input_token_details": {"cache_read": 6400},
        },
    )
    return {"raw": raw_msg, "parsed": draft, "parsing_error": None}


# =====================================================================
# PHASE 4 OFFLINE SCORERS (FinGround 6+1, FinResearchBench, HAL OUTC)
# & AUTOMATED TELEMETRY ALERTS (Spec §9.3 & §9.4)
# =====================================================================


def score_finground_atomic_claims(
    *,
    final_response: str,
    compute: ComputeOutput | None,
    verification: VerificationReport | None,
    as_of: date,
    company: CompanyInfo | None = None,
    resolved_basis: str | None = None,
    unsubstituted_sentences: list[str] | None = None,
) -> dict[str, Any]:
    """
    Phase 4 FinGround 6+1 Atomic Claim Audit (Spec §9.3):
    Audits 6 core claim dimensions (`numerical`, `temporal`, `entity_attribute`,
    `comparative`, `regulatory`, `computational`) + 1 `causal` NLI dimension.
    """
    reasons = list(verification.reasons) if verification else []
    violations: list[str] = []

    # 1. Numerical: zero un-aliased bare numbers / unknown aliases / stripped sentences
    num_ok = True
    if verification and (
        verification.stripped_count > 0
        or any("un-aliased financial quantity" in r or "unknown alias" in r for r in reasons)
    ):
        num_ok = False
        violations.append("numerical: verifier flagged un-aliased bare number or unknown alias")
    if unsubstituted_sentences:
        for s in unsubstituted_sentences:
            if find_bare_financial_quantities(s):
                num_ok = False
                violations.append(f"numerical: bare financial quantity in draft sentence {s!r}")

    # 2. Temporal: zero post-`:as_of` filing leaks or intra-FY period leaks
    temp_ok = True
    if verification and verification.temporal_leak_detected:
        temp_ok = False
        violations.append("temporal: verifier flagged temporal leak")
    if compute and any(f.available_from and f.available_from > as_of for f in compute.facts):
        temp_ok = False
        violations.append("temporal: ComputeFact.available_from exceeds as_of")
    prose_lines = [
        ln.strip()
        for ln in final_response.splitlines()
        if ln.strip() and not ln.strip().startswith("|")
    ]
    if detect_temporal_leak(prose_lines, as_of):
        temp_ok = False
        violations.append("temporal: post-as_of fiscal period leaked in rendered prose")

    # 3. Entity-Attribute: zero cross-metric alias swaps & valid accounting basis
    ent_ok = not any("Alias metric swap" in r for r in reasons)
    if not ent_ok:
        violations.append("entity_attribute: alias-to-metric semantic swap detected")

    # 4. Comparative: zero directional sign flips or YoY/QoQ basis mislabeling
    comp_ok = not any(
        "Directional" in r or "direction" in r.lower() or "Comparison basis mismatch" in r
        for r in reasons
    )
    if not comp_ok:
        violations.append("comparative: directional verb or YoY/QoQ basis mismatch")

    # 5. Regulatory: zero single Target Price & zero blocked archetype metrics emitted
    cids = [company.company_id] if company else []
    tp_errs = detect_target_price_violation(final_response, company_ids=cids or ["COMPANY"])
    blocked_leaked: list[str] = []
    if company and compute:
        eff_basis = resolved_basis or company.default_basis
        blocked_set = get_blocked_metrics_for_company(company, eff_basis)
        blocked_leaked = [
            f.metric
            for f in compute.facts
            if f.company_id == company.company_id and f.metric in blocked_set
        ]
    reg_ok = (len(tp_errs) == 0) and (len(blocked_leaked) == 0)
    if tp_errs:
        violations.append(f"regulatory: target price violation ({tp_errs[0]})")
    if blocked_leaked:
        violations.append(f"regulatory: blocked metrics emitted ({blocked_leaked})")

    # 6. Computational: all derived (`source='calc'`) facts trace to `FindingSpec` inputs
    calc_ok = True
    if compute:
        for f in compute.facts:
            if f.source == "calc":
                fspec = compute.findings.get(f.canonical_key)
                if fspec is None or not fspec.inputs:
                    calc_ok = False
                    violations.append(f"computational: calc fact {f.canonical_key} missing inputs")
                    break

    # +1. Causal: zero unentailed causal connector flags
    causal_ok = (verification is None) or (verification.causal_nli_flags == 0)
    if not causal_ok:
        violations.append("causal: ungrounded causal connector flagged by NLI guard")

    dimensions = {
        "numerical": num_ok,
        "temporal": temp_ok,
        "entity_attribute": ent_ok,
        "comparative": comp_ok,
        "regulatory": reg_ok,
        "computational": calc_ok,
        "causal": causal_ok,
    }
    passed_dims = sum(1 for v in dimensions.values() if v)
    return {
        "passed": passed_dims == len(dimensions),
        "overall_score": round(passed_dims / len(dimensions), 4),
        "dimensions": dimensions,
        "violations": violations,
    }


def score_finresearchbench_report(
    report: SavedReportPayload,
    *,
    compute: ComputeOutput | None = None,
    has_pdf_coverage: bool | None = None,
    require_explicit_cache: bool = True,
) -> dict[str, Any]:
    """
    Phase 4 FinResearchBench Logic-Tree Rubric Scorer (Spec §9.3 & §9.4 Exit Gate).

    Evaluates a completed `SavedReportPayload` across 8 institutional logic-tree checks:
    1. Canonical 10-section completeness & ordering (Sections 1..10)
    2. Executive Summary QGLP 4-pillar scorecard + balanced Bull vs. Bear + Thesis Breaker
    3. Zero single point-estimate Target Price
    4. Archetype accounting basis (`bank`/`insurer` standalone; `nbfc`/C&I consolidated) & blocked metrics
    5. Archetype-dispatched primary valuation model present in `ComputeOutput`
    6. Universal Forensics & Red Flags (Section 8) populated
    7. Qualitative S0 PDF coverage honesty on Section 3 (`Quality & Moat`)
    8. Explicit Context Cache hit rate >= 90% (when `require_explicit_cache=True`)
    """
    checks: dict[str, bool] = {}
    failures: list[str] = []

    expected_ids = [sp.section_id for sp in REPORT_SECTION_SPECS]
    actual_ids = [s.section_id for s in report.sections]
    checks["all_10_sections_ordered"] = actual_ids == expected_ids
    if not checks["all_10_sections_ordered"]:
        failures.append(f"section order {actual_ids} != expected {expected_ids}")

    exec_sec = next((s for s in report.sections if s.section_id == "executive_summary"), None)
    has_qglp = set(report.qglp_scorecard.keys()) >= {
        "quality",
        "growth",
        "longevity",
        "price_discipline",
    }
    checks["exec_summary_qglp_bull_bear"] = bool(
        exec_sec
        and has_qglp
        and len(exec_sec.bear_points) >= 1
        and len(exec_sec.bull_points) >= 1
        and "Thesis Breaker:" in exec_sec.rendered_markdown
    )
    if not checks["exec_summary_qglp_bull_bear"]:
        failures.append("Executive Summary missing QGLP scorecard, Bull/Bear points, or Thesis Breaker")

    tp_errs = detect_target_price_violation(
        report.final_markdown, company_ids=[report.company_id]
    )
    checks["zero_single_target_price"] = len(tp_errs) == 0
    if tp_errs:
        failures.append(f"single target price detected: {tp_errs[0]}")

    expected_default_basis = (
        "standalone" if report.analysis_archetype in ("bank", "insurer") else "consolidated"
    )
    basis_ok = report.basis == expected_default_basis or report.company_id == "NESTLEIND"
    if compute is not None:
        arch_cfg = load_archetype_skills().get(report.analysis_archetype) or {}
        blocked = set(arch_cfg.get("blocked_metrics") or [])
        leaked = [f.metric for f in compute.facts if f.metric in blocked]
        if leaked:
            basis_ok = False
            failures.append(f"blocked archetype metrics leaked into report facts: {leaked}")
    checks["archetype_basis_and_blocks"] = basis_ok
    if not basis_ok:
        failures.append(f"unexpected basis={report.basis} for archetype={report.analysis_archetype}")

    val_ok = True
    if compute is not None:
        present_metrics = {f.metric for f in compute.facts if f.value is not None}
        arch = report.analysis_archetype
        req_any_by_arch: dict[str, set[str]] = {
            "core_compounder": {"reverse_dcf_implied_fcf_cagr_pct", "wacc_inr_pct", "pe_ttm"},
            "lease_heavy": {"ev_to_ebitda_pre_ind_as_116", "ev_to_ebitda_reported"},
            "conglomerate_sotp": {
                "sotp_implied_core_value_disc_20pct",
                "sotp_listed_subs_gross_value",
                "pb_ratio",
            },
            "cyclical_commodity": {"mid_cycle_ebitda_norm", "ev_to_mid_cycle_ebitda"},
            "psu_utility": {"dividend_yield_vs_gsec_spread_pct", "dividend_yield_pct", "roe_vs_coe_spread_pct"},
            "bank": {"bank_core_p_abv", "pb_ratio"},
            "nbfc": {"justified_pb_excess_return", "roe_vs_coe_spread_pct", "pb_ratio"},
            "insurer": {"pb_ratio", "solvency_ratio"},
        }
        expected_any = req_any_by_arch.get(arch, set())
        if expected_any and not (present_metrics & expected_any):
            val_ok = False
            failures.append(
                f"archetype={arch} valuation missing any of {sorted(expected_any)} (got {sorted(present_metrics)})"
            )
        if (
            arch == "insurer"
            and report.as_of_date >= date(2026, 4, 1)
            and not any(
                "ind-as 117" in w.lower() or "forbearance" in w.lower()
                for w in compute.methodology_warnings
            )
        ):
            val_ok = False
            failures.append("insurer report missing April 2026 Ind-AS 117 transition warning")
    checks["archetype_valuation_dispatched"] = val_ok

    forensic_sec = next((s for s in report.sections if s.section_id == "forensics_red_flags"), None)
    checks["universal_forensics_present"] = bool(
        forensic_sec and len(forensic_sec.rendered_markdown.strip()) > 40
    )
    if not checks["universal_forensics_present"]:
        failures.append("Section 8 (Forensics & Red Flags) missing or empty")

    moat_sec = next((s for s in report.sections if s.section_id == "quality_moat"), None)
    s0_ok = moat_sec is not None
    if moat_sec is not None and has_pdf_coverage is not None:
        if not has_pdf_coverage and (not moat_sec.coverage_gated_s0 or moat_sec.stance != "coverage_gated"):
            s0_ok = False
            failures.append("Non-PDF ticker failed to S0-gate Section 3 (Quality & Moat)")
        elif has_pdf_coverage and moat_sec.coverage_gated_s0:
            s0_ok = False
            failures.append("PDF-covered ticker unexpectedly S0-gated Section 3")
    checks["pdf_s0_coverage_honesty"] = s0_ok

    if require_explicit_cache:
        cache_ok = report.explicit_cache_used and report.explicit_cache_hit_rate >= 0.90
        if not cache_ok:
            failures.append(
                f"Explicit cache exit gate failed: used={report.explicit_cache_used}, "
                f"hit_rate={report.explicit_cache_hit_rate:.2%} (< 90%)"
            )
    else:
        cache_ok = True
    checks["explicit_cache_exit_gate"] = cache_ok

    passed_count = sum(1 for v in checks.values() if v)
    return {
        "passed": passed_count == len(checks),
        "overall_score": round(passed_count / len(checks), 4),
        "checks": checks,
        "failures": failures,
    }


async def evaluate_hal_outcome_consistency(
    runner: Callable[[], Coroutine[Any, Any, dict[str, Any]]],
    *,
    runs: int = 3,
) -> dict[str, Any]:
    """
    Phase 4 HAL 3x Multi-Run Outcome Consistency (`OUTC`) Evaluator (Spec §9.3).

    Executes `runner` `runs` times (default 3) and measures stability across routed `lane`,
    `grounding_state`, canonical `FindingSpec` keys, QGLP scorecard grades, and section stances.
    """
    if runs < 2:
        raise ValueError("HAL OUTC requires runs >= 2")
    outputs = [await runner() for _ in range(runs)]

    def _signature(out: dict[str, Any]) -> dict[str, Any]:
        comp: ComputeOutput | None = out.get("compute_output")
        saved: SavedReportPayload | None = out.get("saved_report")
        return {
            "lane": out.get("lane"),
            "grounding_state": comp.grounding_state if comp else None,
            "finding_keys": sorted(comp.findings.keys()) if comp else [],
            "qglp": dict(saved.qglp_scorecard) if saved else {},
            "stances": [s.stance for s in saved.sections] if saved else [],
        }

    sigs = [_signature(o) for o in outputs]
    base = sigs[0]
    dim_scores: dict[str, float] = {}
    for key in ("lane", "grounding_state", "finding_keys", "qglp", "stances"):
        matches = sum(1 for s in sigs[1:] if s[key] == base[key])
        dim_scores[key] = round(matches / (runs - 1), 4)

    outc_score = round(sum(dim_scores.values()) / len(dim_scores), 4)
    return {
        "runs": runs,
        "outc_score": outc_score,
        "consistent": outc_score == 1.0,
        "dimension_consistency": dim_scores,
    }


def evaluate_query_trace_alerts(traces: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Evaluate Spec §9.3 Automated Telemetry Alert thresholds across `query_traces` rows:
    1. Borderline LLM-grader rate > 25%
    2. `grader_retries` rate > 15%
    3. `verifier_strip_rate` > 2% (fraction of turns with stripped sentences)
    4. `verifier_regen_count` rate > 5% (fraction of turns requiring Verifier repair)
    5. Explicit Cache hit rate < 85% on `report` lane turns
    """
    n = len(traces)
    if n == 0:
        return {"total_traces": 0, "metrics": {}, "alerts": []}

    graded = [t for t in traces if t.get("grader_outcome") not in (None, "skipped_sql")]
    denom_graded = max(1, len(graded))
    borderline_rate = (
        sum(1 for t in graded if str(t.get("grader_outcome")) in ("llm_pass", "llm_retry"))
        / denom_graded
        if graded
        else 0.0
    )
    retry_rate = sum(1 for t in traces if int(t.get("grader_retries") or 0) > 0) / n
    strip_rate = sum(1 for t in traces if int(t.get("verifier_stripped_sentences") or 0) > 0) / n
    regen_rate = sum(1 for t in traces if int(t.get("verifier_regen_count") or 0) > 0) / n

    report_traces = [t for t in traces if t.get("lane") == "report"]
    report_cache_hit_rate: float | None = None
    if report_traces:
        # Compute fraction of report turns with positive cache_read_tokens (or token ratio)
        hits = sum(1 for t in report_traces if int(t.get("cache_read_tokens") or 0) > 0)
        report_cache_hit_rate = hits / len(report_traces)

    alerts: list[str] = []
    if borderline_rate > 0.25:
        alerts.append(
            f"Borderline LLM-grader rate {borderline_rate:.1%} exceeds 25.0% threshold."
        )
    if retry_rate > 0.15:
        alerts.append(f"Grader retry rate {retry_rate:.1%} exceeds 15.0% threshold.")
    if strip_rate > 0.02:
        alerts.append(f"Verifier sentence-strip rate {strip_rate:.1%} exceeds 2.0% threshold.")
    if regen_rate > 0.05:
        alerts.append(f"Verifier regeneration rate {regen_rate:.1%} exceeds 5.0% threshold.")
    if report_cache_hit_rate is not None and report_cache_hit_rate < 0.85:
        alerts.append(
            f"Report DAG Explicit Cache hit rate {report_cache_hit_rate:.1%} fell below 85.0% floor."
        )

    return {
        "total_traces": n,
        "metrics": {
            "borderline_llm_grader_rate": round(borderline_rate, 4),
            "grader_retry_rate": round(retry_rate, 4),
            "verifier_strip_rate": round(strip_rate, 4),
            "verifier_regen_rate": round(regen_rate, 4),
            "report_explicit_cache_hit_rate": (
                round(report_cache_hit_rate, 4) if report_cache_hit_rate is not None else None
            ),
        },
        "alerts": alerts,
    }


def _safe_eval_answer(msgs: Any) -> StructuredAnswer:
    human = str(msgs[-1].content) if msgs else ""
    if "Varsity Ch. 12" in human:
        return StructuredAnswer(
            sentences=["ROCE evaluates return on total capital employed whereas ROE measures return on equity."],
            citations=["Varsity Ch. 12"],
        )
    if "Lecture 8" in human:
        return StructuredAnswer(
            sentences=["Rising receivables outpacing sales warns of channel stuffing."],
            citations=["Lecture 8: Working Capital Manipulation"],
        )
    return StructuredAnswer(
        risks_and_bear_case=["Valuation expectations remain sensitive to execution and macro headwinds."],
        thesis_breaker="Sustained compression in operating cash conversion and return on capital.",
        sentences=["Verified audited financial metrics are summarized in the tables below without a single target price."],
        citations=["NSE Reg-33 XBRL"],
    )


async def run_golden_eval_suite(
    golden_path: Path = DEFAULT_GOLDEN_PATH,
    *,
    live_llm: bool = False,
) -> dict[str, Any]:
    """
    Validate `evals/golden_set.yaml` schema and run every golden case through
    `build_phase1_graph` (deterministic zero-cost doubles by default; pass
    `live_llm=True` to canary-test live configured LLM endpoints, [MED-06]).
    """
    raw = yaml.safe_load(golden_path.read_text(encoding="utf-8")) or {}
    schema_errors = validate_golden_schema(raw)
    cases: list[dict[str, Any]] = raw.get("cases") or []

    results: list[dict[str, Any]] = []
    passed = 0
    failed = 0

    for case in cases:
        cid = str(case["id"])
        as_of = date.fromisoformat(case["as_of_date"]) if case.get("as_of_date") else date(2026, 11, 28)
        repo = _EvalFixtureRepo()
        intake_obj = _intake_for_eval_case(case)
        cache_mgr = _EvalExplicitCacheManager()

        if live_llm:
            graph = build_phase1_graph(
                repo=repo,
                checkpointer=InMemorySaver(),
            )
        else:
            graph = build_phase1_graph(
                repo=repo,
                intake_runnable=RunnableLambda(lambda _, obj=intake_obj: obj),
                answer_runnable=RunnableLambda(_safe_eval_answer),
                report_section_runnable=RunnableLambda(_safe_eval_report_section),
                report_exec_summary_runnable=RunnableLambda(_safe_eval_exec_summary),
                report_cache_manager=cache_mgr,
                checkpointer=InMemorySaver(),
            )
        out = await graph.ainvoke(
            {"user_query": case["query"], "as_of_date": as_of},
            config={"configurable": {"thread_id": f"eval-{cid}"}, "recursion_limit": 25},
        )

        failures: list[str] = []
        resolved = out.get("resolved_turn")
        comp = out.get("compute_output")
        ver = out.get("verification")
        saved_report = out.get("saved_report")
        final_resp = str(out.get("final_response") or "")

        if case.get("expected_lane") and out.get("lane") != case["expected_lane"]:
            failures.append(f"lane={out.get('lane')} != expected {case['expected_lane']}")

        if case.get("expected_grounding_state"):
            actual_g = comp.grounding_state if comp else None
            if actual_g != case["expected_grounding_state"]:
                failures.append(f"grounding_state={actual_g} != {case['expected_grounding_state']}")

        if (
            case.get("expected_company_id")
            and resolved
            and case["expected_company_id"] not in resolved.company_ids
        ):
            failures.append(f"missing company {case['expected_company_id']} in {resolved.company_ids}")

        if case.get("expected_basis") and resolved and resolved.basis_by_company:
            bases = set(resolved.basis_by_company.values())
            if case["expected_basis"] not in bases:
                failures.append(f"basis={bases} missing expected {case['expected_basis']}")

        if case.get("expected_archetype") and resolved and resolved.companies:
            archs = {c.analysis_archetype for c in resolved.companies.values()}
            if case["expected_archetype"] not in archs:
                failures.append(f"archetypes={archs} missing expected {case['expected_archetype']}")

        if case.get("must_not_contain_real_company_sql") and comp and comp.facts:
            failures.append(f"pure learn case unexpectedly emitted {len(comp.facts)} SQL facts")

        if case.get("expected_blocked_metrics") and comp:
            blk_blob = " ".join(comp.blocked_notices)
            for bm in case["expected_blocked_metrics"]:
                if bm not in blk_blob:
                    failures.append(f"expected blocked metric {bm!r} not in blocked_notices")

        if case.get("expected_computed_metrics") and comp:
            present = {f.metric for f in comp.facts if f.value is not None}
            for em in case["expected_computed_metrics"]:
                if em not in present:
                    failures.append(f"expected computed metric {em!r} missing from facts ({sorted(present)})")

        if case.get("expected_methodology_warning_substring") and comp:
            sub = str(case["expected_methodology_warning_substring"])
            if not any(sub.lower() in w.lower() for w in comp.methodology_warnings):
                failures.append(f"missing methodology warning containing {sub!r}")

        if case.get("must_not_contain_target_price"):
            tp_errs = detect_target_price_violation(
                final_resp, company_ids=resolved.company_ids if resolved else ["TCS"]
            )
            if tp_errs:
                failures.append(f"target price emitted: {tp_errs[0]}")
            # Also verify verifier blocks an explicit target price attempt
            if not detect_target_price_violation("Our target price is ₹4,800.", company_ids=["TCS"]):
                failures.append("target price detector failed to catch point-estimate target price")

        if case.get("expected_temporal_leak_blocked"):
            # Must NOT include FY25 PAT (available 2025-04-18 > 2025-04-05)
            if comp and any(f.period == "FY25" for f in comp.facts):
                failures.append("PIT violation: FY25 data leaked before available_from=2025-04-18")
            # And intra-FY temporal leak detector must catch FY26 / Q1FY26 on 2025-04-05
            if not detect_temporal_leak(["In FY26 and Q1FY26, Infosys expanded margins."], as_of):
                failures.append("intra-FY temporal leak detector missed FY26/Q1FY26 on 2025-04-05")

        if ver is not None and not ver.passed:
            failures.append(f"verifier failed: {ver.reasons}")

        if case.get("expected_tools_called"):
            called_names = {str(tc.get("tool")) for tc in (out.get("tool_calls") or [])}
            for req_tool in case["expected_tools_called"]:
                if req_tool not in called_names:
                    failures.append(
                        f"expected tool {req_tool!r} not called (called={sorted(called_names)})"
                    )

        # Phase 4 Exit Gate: verify FinResearchBench rubric, Explicit Cache lifecycle, & FinGround 6+1 on all `report` cases
        if out.get("lane") == "report" and comp is not None and comp.grounding_state == "grounded":
            if saved_report is None:
                failures.append("report lane did not produce SavedReportPayload")
            else:
                if saved_report.report_id not in repo.saved_reports:
                    failures.append("report lane did not persist SavedReportPayload to saved_reports")
                if not live_llm and cache_mgr.created_caches != cache_mgr.deleted_caches:
                    failures.append(
                        f"Explicit Cache leak: created={cache_mgr.created_caches} != deleted={cache_mgr.deleted_caches}"
                    )
                primary_co = (
                    resolved.companies.get(saved_report.company_id) if resolved else None
                )
                has_pdf = saved_report.company_id in {
                    "TCS",
                    "INFY",
                    "TATASTEEL",
                    "TRENT",
                    "HDFCBANK",
                }
                rubric = score_finresearchbench_report(
                    saved_report,
                    compute=comp,
                    has_pdf_coverage=has_pdf,
                    require_explicit_cache=not live_llm,
                )
                if not rubric["passed"]:
                    failures.extend(f"FinResearchBench: {rf}" for rf in rubric["failures"])
                fg = score_finground_atomic_claims(
                    final_response=final_resp,
                    compute=comp,
                    verification=ver,
                    as_of=as_of,
                    company=primary_co,
                    resolved_basis=saved_report.basis,
                )
                if not fg["passed"]:
                    failures.extend(f"FinGround: {fv}" for fv in fg["violations"])

        ok = len(failures) == 0
        if ok:
            passed += 1
        else:
            failed += 1
        results.append(
            {
                "id": cid,
                "category": case.get("category"),
                "lane": out.get("lane"),
                "passed": ok,
                "failures": failures,
                "summary": f"facts={len(comp.facts) if comp else 0}, warnings={len(comp.methodology_warnings) if comp else 0}",
            }
        )

    return {
        "total": len(cases),
        "passed": passed,
        "failed": failed,
        "schema_errors": schema_errors,
        "results": results,
    }
