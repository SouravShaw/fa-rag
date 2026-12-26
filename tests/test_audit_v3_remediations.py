"""
Regression Test Suite for Cross-Verified Principal Technical & Institutional Financial Audit v3
(CRIT-01..06, HIGH-01..09, MED-01..06, LOW-01..02, NEW-01..07).
"""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import BaseModel, SecretStr

from fa_rag.api import create_app
from fa_rag.config import settings
from fa_rag.domain.camel import (
    ExtractedForensicFlags,
    run_quarantined_camel_extractor,
    sanitize_markdown_output,
)
from fa_rag.domain.compute import run_compute_stage
from fa_rag.domain.external_providers import parse_rss_news_xml, run_whitelisted_calculator
from fa_rag.domain.models import (
    MAX_CHECKPOINT_FINDINGS,
    CompanyInfo,
    ComputeFact,
    ComputeOutput,
    ConceptPassage,
    FindingSpec,
    RawIntakeResult,
    ResolvedTurn,
    SectionOutput,
    merge_by_key,
)
from fa_rag.domain.verifier import (
    check_causal_entailment,
    detect_target_price_violation,
    find_bare_financial_quantities,
)
from fa_rag.evals import _EvalFixtureRepo, _safe_eval_answer
from fa_rag.graph.report_dag import enforce_section_stance_consistency
from fa_rag.graph.workflow import build_phase1_graph
from fa_rag.ingestion.xbrl_parser import parse_reg33_xbrl
from fa_rag.llm import build_pro_llm, build_structured_llm, estimate_gemini_cost_usd


def _co(
    cid: str,
    *,
    company_type: str = "non_financial",
    taxonomy_type: str = "c_and_i_indas",
    archetype: str = "core_compounder",
    basis: str = "consolidated",
    has_listed_subs: bool = False,
) -> CompanyInfo:
    return CompanyInfo(
        company_id=cid,
        name=f"{cid} Ltd.",
        nse_symbol=cid,
        sector="Industrials",
        industry="General",
        company_type=company_type,  # type: ignore[arg-type]
        taxonomy_type=taxonomy_type,  # type: ignore[arg-type]
        analysis_archetype=archetype,  # type: ignore[arg-type]
        default_basis=basis,  # type: ignore[arg-type]
        has_listed_subsidiaries=has_listed_subs,
    )


def test_crit01_ind_as_7_fcff_subtracts_tax_shield_not_adds_interest() -> None:
    """CRIT-01: Ind AS 7 CFO is pre-interest; FCFF must subtract `t * FinanceCosts`, never add `I * (1 - t)`."""
    co = _co("BHARTIARTL", archetype="lease_heavy")
    rows = [
        {"company_id": "BHARTIARTL", "period": "FY26", "period_type": "annual", "period_end": date(2026, 3, 31), "period_months": 12, "basis": "consolidated", "statement": "pl", "line_item": "revenue_from_ops", "value": 150000.0, "unit": "inr_crore", "available_from": date(2026, 5, 10)},
        {"company_id": "BHARTIARTL", "period": "FY26", "period_type": "annual", "period_end": date(2026, 3, 31), "period_months": 12, "basis": "consolidated", "statement": "pl", "line_item": "reported_ebitda", "value": 75000.0, "unit": "inr_crore", "available_from": date(2026, 5, 10)},
        {"company_id": "BHARTIARTL", "period": "FY26", "period_type": "annual", "period_end": date(2026, 3, 31), "period_months": 12, "basis": "consolidated", "statement": "pl", "line_item": "operating_ebit", "value": 45000.0, "unit": "inr_crore", "available_from": date(2026, 5, 10)},
        {"company_id": "BHARTIARTL", "period": "FY26", "period_type": "annual", "period_end": date(2026, 3, 31), "period_months": 12, "basis": "consolidated", "statement": "pl", "line_item": "finance_costs", "value": 20000.0, "unit": "inr_crore", "available_from": date(2026, 5, 10)},
        {"company_id": "BHARTIARTL", "period": "FY26", "period_type": "annual", "period_end": date(2026, 3, 31), "period_months": 12, "basis": "consolidated", "statement": "pl", "line_item": "pbt", "value": 25000.0, "unit": "inr_crore", "available_from": date(2026, 5, 10)},
        {"company_id": "BHARTIARTL", "period": "FY26", "period_type": "annual", "period_end": date(2026, 3, 31), "period_months": 12, "basis": "consolidated", "statement": "pl", "line_item": "tax_expense", "value": 6250.0, "unit": "inr_crore", "available_from": date(2026, 5, 10)},
        {"company_id": "BHARTIARTL", "period": "FY26", "period_type": "annual", "period_end": date(2026, 3, 31), "period_months": 12, "basis": "consolidated", "statement": "pl", "line_item": "attributable_pat", "value": 18000.0, "unit": "inr_crore", "available_from": date(2026, 5, 10)},
        {"company_id": "BHARTIARTL", "period": "FY26", "period_type": "annual", "period_end": date(2026, 3, 31), "period_months": 12, "basis": "consolidated", "statement": "cf", "line_item": "cfo", "value": 65000.0, "unit": "inr_crore", "available_from": date(2026, 5, 10)},
        {"company_id": "BHARTIARTL", "period": "FY26", "period_type": "annual", "period_end": date(2026, 3, 31), "period_months": 12, "basis": "consolidated", "statement": "cf", "line_item": "capex", "value": -35000.0, "unit": "inr_crore", "available_from": date(2026, 5, 10)},
        {"company_id": "BHARTIARTL", "period": "FY26", "period_type": "annual", "period_end": date(2026, 3, 31), "period_months": 12, "basis": "consolidated", "statement": "bs", "line_item": "attributable_net_worth", "value": 100000.0, "unit": "inr_crore", "available_from": date(2026, 5, 10)},
        {"company_id": "BHARTIARTL", "period": "FY26", "period_type": "annual", "period_end": date(2026, 3, 31), "period_months": 12, "basis": "consolidated", "statement": "bs", "line_item": "total_debt_incl_leases", "value": 200000.0, "unit": "inr_crore", "available_from": date(2026, 5, 10)},
    ]
    comp = run_compute_stage(
        lane="report",
        resolved=ResolvedTurn(
            standalone_query="Analyze BHARTIARTL",
            intent="report",
            company_ids=["BHARTIARTL"],
            companies={"BHARTIARTL": co},
            basis_by_company={"BHARTIARTL": "consolidated"},
        ),
        as_of=date(2026, 11, 28),
        data_version="v2.6.5",
        turn_no=1,
        financial_rows=rows,
        market_data={"BHARTIARTL": {"trade_date": date(2026, 11, 27), "adj_close": 1600.0, "adjusted_shares_crore": 500.0}},
        shareholding_data={},
        concept_passages=[],
        macro_anchor={"gsec_10y_pct": 6.50, "india_erp_pct": 6.40},
    )
    by_m = {f.metric: f.value for f in comp.facts}
    wacc = by_m["wacc_inr_pct"]
    implied_g = by_m["reverse_dcf_implied_fcf_cagr_pct"]
    assert wacc is not None and implied_g is not None

    # EV = 800,000 + 200,000 = 1,000,000; FCF = 30,000; ETR = 25%; Tax shield = 5,000 -> base_fcff = 25,000!
    calc_indas = run_whitelisted_calculator(
        "reverse_dcf",
        {"enterprise_value": 1000000.0, "base_fcf": 30000.0, "finance_costs": 20000.0, "tax_rate_pct": 25.0, "wacc_pct": wacc},
    )
    calc_exact = run_whitelisted_calculator(
        "reverse_dcf",
        {"enterprise_value": 1000000.0, "base_fcff": 25000.0, "wacc_pct": wacc},
    )
    assert calc_indas["result"] == calc_exact["result"] == implied_g
    assert any("Ind AS 116 Reverse-DCF Caveat" in w for w in comp.methodology_warnings)


def test_crit02_consolidated_attributable_pat_never_mirrors_pre_nci_pat() -> None:
    """CRIT-02: Map `ProfitLossForPeriodAttributableToOwnersOfParent` & never mirror raw consolidated `pat`."""
    xml_owner_tag = b"""<?xml version="1.0" encoding="UTF-8"?>
    <xbrli:xbrl xmlns:xbrli="http://www.xbrl.org/2003/instance" xmlns:in-bse-fin="http://www.bseindia.com/xbrl/fin/2020-03-31/in-bse-fin">
      <xbrli:context id="C1"><xbrli:entity><xbrli:identifier scheme="http://www.nseindia.com">GRASIM</xbrli:identifier></xbrli:entity>
        <xbrli:period><xbrli:startDate>2025-04-01</xbrli:startDate><xbrli:endDate>2026-03-31</xbrli:endDate></xbrli:period></xbrli:context>
      <xbrli:unit id="INR"><xbrli:measure>iso4217:INR</xbrli:measure></xbrli:unit>
      <in-bse-fin:RevenueFromOperations contextRef="C1" unitRef="INR">1400000000000</in-bse-fin:RevenueFromOperations>
      <in-bse-fin:Expenses contextRef="C1" unitRef="INR">1250000000000</in-bse-fin:Expenses>
      <in-bse-fin:ProfitBeforeTax contextRef="C1" unitRef="INR">150000000000</in-bse-fin:ProfitBeforeTax>
      <in-bse-fin:TaxExpense contextRef="C1" unitRef="INR">30000000000</in-bse-fin:TaxExpense>
      <in-bse-fin:ProfitLossForPeriod contextRef="C1" unitRef="INR">120000000000</in-bse-fin:ProfitLossForPeriod>
      <in-bse-fin:ProfitLossForPeriodAttributableToOwnersOfParent contextRef="C1" unitRef="INR">65000000000</in-bse-fin:ProfitLossForPeriodAttributableToOwnersOfParent>
    </xbrli:xbrl>"""
    b1 = parse_reg33_xbrl(xml_owner_tag, company_id="GRASIM", taxonomy_type="c_and_i_indas", basis="consolidated", available_from=date(2026, 5, 22))
    m1 = {r.line_item: r.value_inr_crore for r in b1.financials}
    assert m1["attributable_pat"] == Decimal("6500.0000")
    assert m1["pat"] == Decimal("12000.0000")

    # Consolidated filing with ONLY pre-NCI `pat` (no owner tag & no `minority_pat`) MUST NOT copy `pat` -> `attributable_pat`!
    xml_no_nci = b"""<?xml version="1.0" encoding="UTF-8"?>
    <xbrli:xbrl xmlns:xbrli="http://www.xbrl.org/2003/instance" xmlns:in-bse-fin="http://www.bseindia.com/xbrl/fin/2020-03-31/in-bse-fin">
      <xbrli:context id="C1"><xbrli:entity><xbrli:identifier scheme="http://www.nseindia.com">GRASIM</xbrli:identifier></xbrli:entity>
        <xbrli:period><xbrli:startDate>2025-04-01</xbrli:startDate><xbrli:endDate>2026-03-31</xbrli:endDate></xbrli:period></xbrli:context>
      <xbrli:unit id="INR"><xbrli:measure>iso4217:INR</xbrli:measure></xbrli:unit>
      <in-bse-fin:RevenueFromOperations contextRef="C1" unitRef="INR">1400000000000</in-bse-fin:RevenueFromOperations>
      <in-bse-fin:Expenses contextRef="C1" unitRef="INR">1250000000000</in-bse-fin:Expenses>
      <in-bse-fin:ProfitBeforeTax contextRef="C1" unitRef="INR">150000000000</in-bse-fin:ProfitBeforeTax>
      <in-bse-fin:TaxExpense contextRef="C1" unitRef="INR">30000000000</in-bse-fin:TaxExpense>
      <in-bse-fin:ProfitLossForPeriod contextRef="C1" unitRef="INR">120000000000</in-bse-fin:ProfitLossForPeriod>
    </xbrli:xbrl>"""
    b2 = parse_reg33_xbrl(xml_no_nci, company_id="GRASIM", taxonomy_type="c_and_i_indas", basis="consolidated", available_from=date(2026, 5, 22))
    m2 = {r.line_item: r.value_inr_crore for r in b2.financials}
    assert "attributable_pat" not in m2


@pytest.mark.asyncio
async def test_crit03_new01_enable_tools_json_schema_and_zero_tool_planner_fallback() -> None:
    """CRIT-03 & NEW-01: Opencode provider wiring, `method='json_schema'`, honest $0 non-Gemini cost, and 0-tool fallback."""
    orig = (settings.llm_provider, settings.opencode_base_url, settings.opencode_api_key)
    try:
        settings.llm_provider = "opencode"
        settings.opencode_base_url = "https://opencode.example.dev/v1"
        settings.opencode_api_key = SecretStr("sk-test")

        planner_llm = build_pro_llm()
        assert planner_llm.use_responses_api is False
        assert planner_llm.reasoning_effort == "none"
        assert planner_llm.temperature == 0.0

        # Verify build_structured_llm uses method="json_schema"
        class _Dummy(BaseModel):
            x: str

        seen_kwargs: dict[str, Any] = {}

        class _FakeChat:
            def with_structured_output(self, schema: Any, **kwargs: Any) -> Any:
                seen_kwargs.update(kwargs)
                return RunnableLambda(lambda _: _Dummy(x="ok"))

        build_structured_llm(_FakeChat(), _Dummy, include_raw=True)
        assert seen_kwargs["method"] == "json_schema"
        assert estimate_gemini_cost_usd("deepseek-v4.1-flash", {"input_tokens": 5000, "output_tokens": 500}) == 0.0
        assert estimate_gemini_cost_usd("mimo-v2.6-flash:free", {"input_tokens": 5000, "output_tokens": 500}) == 0.0
    finally:
        settings.llm_provider, settings.opencode_base_url, settings.opencode_api_key = orig

    # If live Planner returns plain text with 0 tool calls on step 0, fallback playbook MUST run (no false S0)!
    repo = _EvalFixtureRepo()
    graph = build_phase1_graph(
        repo=repo,
        intake_runnable=RunnableLambda(
            lambda _: RawIntakeResult(
                standalone_query="What did TCS management say in Q2FY27 concall?",
                intent="filings_or_news",
                raw_company_mentions=["TCS"],
            )
        ),
        planner_runnable=RunnableLambda(lambda _: AIMessage(content="I will summarize without calling tools.")),
        answer_runnable=RunnableLambda(_safe_eval_answer),
        checkpointer=InMemorySaver(),
    )
    out = await graph.ainvoke(
        {"user_query": "What did TCS management say in Q2FY27 concall?", "as_of_date": date(2026, 11, 28)},
        config={"configurable": {"thread_id": "t-zero-tool-fb"}, "recursion_limit": 25},
    )
    assert out["lane"] == "research"
    assert out["compute_output"].grounding_state == "grounded"
    called_tools = {tc.get("tool") for tc in out["tool_calls"]}
    assert "filings_rag" in called_tools


def test_crit04_spa_fallback_blocks_windows_backslash_path_traversal(tmp_path: Path) -> None:
    """CRIT-04: FastAPI `spa_fallback` must reject `..\\` traversal and never serve files outside `frontend_dist`."""
    secret_file = tmp_path / ".env"
    secret_file.write_text("GEMINI_API_KEY=super-secret-value\n", encoding="utf-8")
    dist_dir = tmp_path / "frontend" / "dist"
    dist_dir.mkdir(parents=True)
    (dist_dir / "index.html").write_text("<html>ok</html>", encoding="utf-8")

    app = create_app(repo=_EvalFixtureRepo(), checkpointer=InMemorySaver(), frontend_dist=dist_dir)
    with TestClient(app) as client:
        res_win = client.get("/..%5c..%5c.env")
        assert res_win.status_code in (400, 404)
        assert "super-secret-value" not in res_win.text

        res_ok = client.get("/")
        assert res_ok.status_code == 200
        assert "<html>ok</html>" in res_ok.text


def test_high01_high03_high04_high05_high06_med04_compute_invariants() -> None:
    """Verify EV single-period pinning + unlisted NCI floor, Penman NOA, 3Y ROIIC, Bank P/ABV, Demerger seam, and 15M CCC."""
    # 1. EV single-period pinning & unlisted NCI preservation (HIGH-01) + Penman RNOA (HIGH-03) + 15M CCC (MED-04)
    co = _co("NESTLEIND", has_listed_subs=True)
    rows = [
        # Latest H1FY27 BS has debt & cash ONLY (no associates/other_bank_balances)
        {"company_id": "NESTLEIND", "period": "H1FY27", "period_type": "half_yearly", "period_end": date(2026, 9, 30), "period_months": 6, "basis": "consolidated", "statement": "bs", "line_item": "total_debt_incl_leases", "value": 500.0, "unit": "inr_crore", "available_from": date(2026, 10, 20)},
        {"company_id": "NESTLEIND", "period": "H1FY27", "period_type": "half_yearly", "period_end": date(2026, 9, 30), "period_months": 6, "basis": "consolidated", "statement": "bs", "line_item": "cash_and_cash_equivalents", "value": 1000.0, "unit": "inr_crore", "available_from": date(2026, 10, 20)},
        {"company_id": "NESTLEIND", "period": "H1FY27", "period_type": "half_yearly", "period_end": date(2026, 9, 30), "period_months": 6, "basis": "consolidated", "statement": "bs", "line_item": "minority_interest", "value": 5000.0, "unit": "inr_crore", "available_from": date(2026, 10, 20)},
        # Prior 15M FY24 row with associates (must NOT bleed into H1FY27 EV!) + 15M CCC + balanced BS with ST debt
        {"company_id": "NESTLEIND", "period": "FY24", "period_type": "annual", "period_end": date(2024, 3, 31), "period_months": 15, "basis": "consolidated", "statement": "pl", "line_item": "revenue_from_ops", "value": 25000.0, "unit": "inr_crore", "available_from": date(2024, 5, 1)},
        {"company_id": "NESTLEIND", "period": "FY24", "period_type": "annual", "period_end": date(2024, 3, 31), "period_months": 15, "basis": "consolidated", "statement": "pl", "line_item": "reported_ebitda", "value": 6000.0, "unit": "inr_crore", "available_from": date(2024, 5, 1)},
        {"company_id": "NESTLEIND", "period": "FY24", "period_type": "annual", "period_end": date(2024, 3, 31), "period_months": 15, "basis": "consolidated", "statement": "pl", "line_item": "operating_ebit", "value": 5000.0, "unit": "inr_crore", "available_from": date(2024, 5, 1)},
        {"company_id": "NESTLEIND", "period": "FY24", "period_type": "annual", "period_end": date(2024, 3, 31), "period_months": 15, "basis": "consolidated", "statement": "pl", "line_item": "pbt", "value": 5000.0, "unit": "inr_crore", "available_from": date(2024, 5, 1)},
        {"company_id": "NESTLEIND", "period": "FY24", "period_type": "annual", "period_end": date(2024, 3, 31), "period_months": 15, "basis": "consolidated", "statement": "pl", "line_item": "tax_expense", "value": 1250.0, "unit": "inr_crore", "available_from": date(2024, 5, 1)},
        {"company_id": "NESTLEIND", "period": "FY24", "period_type": "annual", "period_end": date(2024, 3, 31), "period_months": 15, "basis": "consolidated", "statement": "bs", "line_item": "attributable_net_worth", "value": 4000.0, "unit": "inr_crore", "available_from": date(2024, 5, 1)},
        {"company_id": "NESTLEIND", "period": "FY24", "period_type": "annual", "period_end": date(2024, 3, 31), "period_months": 15, "basis": "consolidated", "statement": "bs", "line_item": "total_debt_incl_leases", "value": 2000.0, "unit": "inr_crore", "available_from": date(2024, 5, 1)},
        {"company_id": "NESTLEIND", "period": "FY24", "period_type": "annual", "period_end": date(2024, 3, 31), "period_months": 15, "basis": "consolidated", "statement": "bs", "line_item": "short_term_borrowings", "value": 1500.0, "unit": "inr_crore", "available_from": date(2024, 5, 1)},
        {"company_id": "NESTLEIND", "period": "FY24", "period_type": "annual", "period_end": date(2024, 3, 31), "period_months": 15, "basis": "consolidated", "statement": "bs", "line_item": "total_assets", "value": 10000.0, "unit": "inr_crore", "available_from": date(2024, 5, 1)},
        {"company_id": "NESTLEIND", "period": "FY24", "period_type": "annual", "period_end": date(2024, 3, 31), "period_months": 15, "basis": "consolidated", "statement": "bs", "line_item": "current_liabilities", "value": 4000.0, "unit": "inr_crore", "available_from": date(2024, 5, 1)},
        {"company_id": "NESTLEIND", "period": "FY24", "period_type": "annual", "period_end": date(2024, 3, 31), "period_months": 15, "basis": "consolidated", "statement": "bs", "line_item": "cash_and_cash_equivalents", "value": 1000.0, "unit": "inr_crore", "available_from": date(2024, 5, 1)},
        {"company_id": "NESTLEIND", "period": "FY24", "period_type": "annual", "period_end": date(2024, 3, 31), "period_months": 15, "basis": "consolidated", "statement": "bs", "line_item": "associates_investments", "value": 1000.0, "unit": "inr_crore", "available_from": date(2024, 5, 1)},
        {"company_id": "NESTLEIND", "period": "FY24", "period_type": "annual", "period_end": date(2024, 3, 31), "period_months": 15, "basis": "consolidated", "statement": "bs", "line_item": "trade_receivables", "value": 1000.0, "unit": "inr_crore", "available_from": date(2024, 5, 1)},
        {"company_id": "NESTLEIND", "period": "FY24", "period_type": "annual", "period_end": date(2024, 3, 31), "period_months": 15, "basis": "consolidated", "statement": "bs", "line_item": "trade_payables", "value": 500.0, "unit": "inr_crore", "available_from": date(2024, 5, 1)},
    ]
    comp = run_compute_stage(
        lane="report",
        resolved=ResolvedTurn(
            standalone_query="Analyze NESTLEIND",
            intent="report",
            company_ids=["NESTLEIND"],
            companies={"NESTLEIND": co},
            basis_by_company={"NESTLEIND": "consolidated"},
        ),
        as_of=date(2026, 11, 28),
        data_version="v2.6.5",
        turn_no=1,
        financial_rows=rows,
        market_data={"NESTLEIND": {"trade_date": date(2026, 11, 27), "adj_close": 1000.0, "adjusted_shares_crore": 100.0}},
        shareholding_data={},
        concept_passages=[],
        entity_holdings=[{"parent_company_id": "NESTLEIND", "subsidiary_company_id": "TINYSUB", "stake_pct": 80.0, "is_consolidated": True}],
        subsidiary_market_data={"TINYSUB": {"adj_close": 100.0, "adjusted_shares_crore": 10.0}},  # mkt NCI = 200 < book NCI 5,000!
    )
    by_m = {f.metric: f for f in comp.facts}
    # 15M CCC = (1000 - 500) / 25000 * (365 * 15 / 12) = 0.02 * 456.25 = 9.1 days (NOT 7.3 days!)
    assert by_m["ccc_days"].value == 9.1
    # Penman NOA = (NW 4000 + Debt 2000) - ExcessCash (1000 - 500=500) - Assoc (1000) = 4500!
    # Annualized NOPAT = (5000 * 12/15) * 0.75 = 3000 -> RNOA = 3000 / 4500 = 66.67%
    assert by_m["rnoa"].value == 66.67
    assert by_m["roic_incl_goodwill"].value == 66.67

    # 2. Demerger structural break blocks mixed pre/post-demerger P/E (HIGH-06)
    tmpv = _co("TMPV", archetype="cyclical_commodity")
    comp_dem = run_compute_stage(
        lane="lookup",
        resolved=ResolvedTurn(
            standalone_query="What is TMPV PE?",
            intent="metric",
            company_ids=["TMPV"],
            companies={"TMPV": tmpv},
            basis_by_company={"TMPV": "consolidated"},
            normalized_metrics=["pe_ttm"],
        ),
        as_of=date(2025, 11, 1),
        data_version="v2.6.5",
        turn_no=1,
        financial_rows=[
            {"company_id": "TMPV", "period": "FY25", "period_type": "annual", "period_end": date(2025, 3, 31), "period_months": 12, "basis": "consolidated", "statement": "pl", "line_item": "attributable_pat", "value": 25000.0, "unit": "inr_crore", "available_from": date(2025, 5, 15)},
        ],
        market_data={"TMPV": {"trade_date": date(2025, 10, 31), "adj_close": 420.0, "adjusted_shares_crore": 368.0}},
        shareholding_data={},
        concept_passages=[],
        events=[{"company_id": "TMPV", "event_date": date(2025, 10, 14), "category": "structural_break", "title": "Tata Motors CV Demerger", "summary": "Demerger into TMCV"}],
    )
    assert not any(f.metric == "pe_ttm" for f in comp_dem.facts)
    assert any("Demerger Valuation Seam" in w for w in comp_dem.methodology_warnings)


@pytest.mark.asyncio
async def test_med01_med02_med05_new03_new05_new06_security_and_verifier_hardening() -> None:
    """Verify sanitizer hardening, Q-LLM empty citations, Target Price local window, causal polarity, bounded findings, and stance override."""
    # MED-01 & NEW-05: Markdown sanitizer blocks reference links, autolinks, <svg>/<a href>, and protocol-relative // URLs
    dirty = (
        "![px][1]\n[1]: https://evil.tld/track\n"
        "<https://evil.tld/auto> <svg onload=alert(1)> <a href='https://evil.tld'>bad</a> "
        "[proto](//evil.tld/leak) [ok](https://nseindia.com/doc.pdf)"
    )
    clean = sanitize_markdown_output(dirty, allowed_urls={"https://nseindia.com/doc.pdf"})
    assert "evil.tld" not in clean
    assert "<svg" not in clean
    assert "[ok](https://nseindia.com/doc.pdf)" in clean

    # MED-01: RSS parser rejects XXE / malformed XML cleanly via hardened lxml
    assert parse_rss_news_xml("<!DOCTYPE foo [<!ENTITY xxe SYSTEM 'file:///etc/passwd'>]><rss/>", as_of=date(2026, 11, 28)) == []

    # MED-01: Empty `cited_evidence_ids` from Q-LLM stays empty (no citation fabrication)
    p = ConceptPassage(
        chunk_id="c1",
        doc_id="d1",
        collection="filings",
        source_name="nse",
        doc_type="annual_report",
        chunk_type="child",
        text="No audit qualifications noted.",
        expanded_text="No audit qualifications noted.",
    )
    parsed, _ = await run_quarantined_camel_extractor(
        schema_name="forensic_flags",
        passages=[p],
        extractor_runnable=RunnableLambda(lambda _: ExtractedForensicFlags(cited_evidence_ids=[])),
    )
    assert parsed.cited_evidence_ids == []

    # NEW-03: Section 1 Target Price disclaimer MUST NOT suppress leaked Target Price in Section 9!
    leaked_report = (
        "Section 1: We frame valuation without issuing a single point-estimate target price.\n\n"
        "Section 9: Brokerage X raised its target price to ₹4,800."
    )
    assert len(detect_target_price_violation(leaked_report, company_ids=["TCS"])) == 1
    assert find_bare_financial_quantities("Margins rose by fifteen percent in FY26.") != []

    # MED-02 & NEW-03: 2-token hallucinated causal claim rejected AND polarity conflict rejected
    empty_comp = ComputeOutput(grounding_state="grounded", facts=[], deltas=[])
    neg_passage = ConceptPassage(
        chunk_id="c2",
        doc_id="d2",
        collection="filings",
        source_name="nse",
        doc_type="concall",
        chunk_type="child",
        text="Management noted there was no pricing pressure in BFSI during the quarter.",
        expanded_text="Management noted there was no pricing pressure in BFSI during the quarter.",
    )
    assert len(check_causal_entailment("Margins fell driven by pricing pressure in BFSI.", passages=[neg_passage], compute=empty_comp)) == 1
    assert len(check_causal_entailment("Revenue grew due to crypto windfall.", passages=[neg_passage], compute=empty_comp)) == 1

    # MED-05: `merge_by_key` bounds checkpoint `findings` to MAX_CHECKPOINT_FINDINGS
    big = {
        f"CO:m{i}:FY26:consolidated": FindingSpec(
            key=f"CO:m{i}:FY26:consolidated",
            source="sql",
            metric_or_op=f"m{i}",
            data_version="v2.6.5",
            turn_no=1,
        )
        for i in range(MAX_CHECKPOINT_FINDINGS + 40)
    }
    merged = merge_by_key({}, big)
    assert len(merged) == MAX_CHECKPOINT_FINDINGS

    # NEW-06: `enforce_section_stance_consistency` downgrades BOTH `strength` AND `neutral` on red flags!
    co_rf = _co("NTPC", archetype="psu_utility")
    rf_comp = ComputeOutput(
        grounding_state="grounded",
        facts=[
            ComputeFact(
                alias="{{f:0}}",
                canonical_key="NTPC:pledged_pct:Q2FY27:consolidated",
                source="sql",
                company_id="NTPC",
                metric="pledged_pct",
                period="Q2FY27",
                basis="consolidated",
                value=42.0,
                formatted="42.00%",
                unit="pct",
                status="reported",
                status_tag="high_promoter_pledge_red_flag",
            )
        ],
        deltas=[],
    )
    sec_neutral = SectionOutput(
        section_no=8,
        section_id="forensics_red_flags",
        title="8. Forensics & Red Flags",
        stance="neutral",
        rendered_markdown="### 8. Forensics\n*Section Stance: `neutral`*",
    )
    upd_secs, notes = enforce_section_stance_consistency([sec_neutral], compute=rf_comp, company=co_rf)
    assert upd_secs[0].stance == "risk"
    assert len(notes) == 1


def test_high07_migration_006_cartesian_free_views_and_entity_holdings_columns() -> None:
    """HIGH-07 & HIGH-05: Migration 006 uses pre-aggregated CTEs & chronological quarter_end ordering."""
    sql = Path("db/migrations/006_audit_v3_remediation.sql").read_text(encoding="utf-8")
    sql_body = "\n".join(line for line in sql.splitlines() if not line.lstrip().startswith("--"))
    assert "WITH fin_agg AS" in sql_body
    assert "ORDER BY s.quarter_end DESC" in sql_body
    assert "MAX(s.quarter)" not in sql_body
    assert "book_carrying_value_inr_crore" in sql_body
    assert "book_nci_inr_crore" in sql_body


@pytest.mark.asyncio
async def test_phase1_llm_provider_switch_and_live_gemini_cache() -> None:
    """CRIT-03: Clean `LLM_PROVIDER=gemini` switch + real `GeminiExplicitCacheManager.acreate`/`adelete`."""
    from types import SimpleNamespace

    from langchain_google_genai import ChatGoogleGenerativeAI

    from fa_rag.llm import (
        GeminiExplicitCacheManager,
        build_fast_llm,
        get_active_chat_model_name,
    )

    orig_provider = settings.llm_provider
    orig_gemini = settings.gemini_api_key
    orig_oc_url = settings.opencode_base_url
    orig_oc_key = settings.opencode_api_key
    try:
        settings.llm_provider = "gemini"
        settings.gemini_api_key = SecretStr("test-gemini-key")
        settings.opencode_base_url = None
        settings.opencode_api_key = None

        assert settings.active_llm_provider == "gemini"
        assert get_active_chat_model_name("fast") == settings.gemini_fast_model
        assert get_active_chat_model_name("pro") == settings.gemini_pro_model

        g_fast = build_fast_llm(api_key="test-gemini-key")
        g_pro = build_pro_llm(api_key="test-gemini-key", cached_content="cachedContents/test-123")
        assert isinstance(g_fast, ChatGoogleGenerativeAI)
        assert isinstance(g_pro, ChatGoogleGenerativeAI)
        assert g_pro.cached_content == "cachedContents/test-123"

        # Verify live GeminiExplicitCacheManager calls underlying aio.caches.create & delete
        calls: list[tuple[str, Any]] = []

        class _FakeCaches:
            async def create(self, *, model: str, config: dict[str, Any]) -> Any:
                calls.append(("create", (model, config)))
                return SimpleNamespace(
                    name="cachedContents/live-999",
                    usage_metadata=SimpleNamespace(total_token_count=4500),
                )

            async def delete(self, *, name: str) -> None:
                calls.append(("delete", name))

        fake_llm = SimpleNamespace(client=SimpleNamespace(aio=SimpleNamespace(caches=_FakeCaches())))
        mgr = GeminiExplicitCacheManager()
        mgr._llms_by_model["gemini-3-flash-preview"] = fake_llm  # type: ignore[assignment]
        mgr._llms_by_model[settings.gemini_pro_model] = fake_llm  # type: ignore[assignment]

        # Gemini 4 model skips explicit cache creation cleanly
        assert (
            await mgr.acreate(
                model="gemini-4-pro-preview",
                system_instruction="sys",
                shared_context="ctx",
                display_name="test-g4",
            )
            is None
        )
        assert calls == []

        # Live Gemini 3 creates and deletes cache cleanly
        handle = await mgr.acreate(
            model="gemini-3-flash-preview",
            system_instruction="You are an analyst.",
            shared_context="Institutional financial context passage. " * 200,
            display_name="tcs-report-cache",
            ttl_seconds=900,
        )
        assert handle is not None
        assert handle.name == "cachedContents/live-999"
        assert handle.cache_write_tokens == 4500
        assert calls[0][0] == "create"
        assert calls[0][1][1]["ttl"] == "900s"

        await mgr.adelete(handle.name)
        assert calls[1] == ("delete", "cachedContents/live-999")

        # When provider is tokenharbor and no explicit key override, acreate returns None without API call
        settings.llm_provider = "tokenharbor"
        assert (
            await mgr.acreate(
                model="gemini-3.8-flash",
                system_instruction="sys",
                shared_context="ctx",
                display_name="skip-tokenharbor",
            )
            is None
        )
    finally:
        settings.llm_provider = orig_provider
        settings.gemini_api_key = orig_gemini
        settings.opencode_base_url = orig_oc_url
        settings.opencode_api_key = orig_oc_key


def test_phase2_entity_holdings_catalog_and_pdf_table_renderer() -> None:
    """HIGH-01, HIGH-05, MED-03: Expanded Nifty 50 holdings catalog & geometric PDF table Markdown fallback."""
    from fa_rag.ingestion.filings_ingestor import _render_grid_as_markdown_table
    from fa_rag.ingestion.seed_loader import load_seed_catalog

    catalog = load_seed_catalog()
    active_n50 = [c for c in catalog.companies if c.status == "active_nifty50"]
    assert len(active_n50) == 50

    pairs = {(h.parent_company_id, h.subsidiary_company_id) for h in catalog.entity_holdings}
    for expected in [
        ("HDFCBANK", "HDBFS"),
        ("BHARTIARTL", "INDUSTOWER"),
        ("NTPC", "NTPCGREEN"),
        ("ONGC", "HINDPETRO"),
    ]:
        assert expected in pairs, f"Missing expected entity_holding pair {expected}"

    md = _render_grid_as_markdown_table(
        [
            ["Metric", "FY25", "FY26"],
            ["Revenue (INR Cr)", "1,200", "1,450"],
            ["PAT (INR Cr)", "210", "275"],
        ]
    )
    assert "| Metric | FY25 | FY26 |" in md
    assert "| --- | --- | --- |" in md
    assert "| Revenue (INR Cr) | 1,200 | 1,450 |" in md
    assert _render_grid_as_markdown_table([["only one row"]]) == ""


def test_phase3_phase4_institutional_kpis_guidance_consensus_scenarios_and_microstructure() -> None:
    """HIGH-08, HIGH-09, CRIT-05: KPIs, guidance hit rate, consensus, 3-scenario DCF band, delivery %, empirical beta, ASM/GSM."""
    from fa_rag.ingestion.market_data import parse_nse_bhavcopy_csv

    # 1. NSE Bhavcopy delivery column parsing
    csv_text = (
        "SYMBOL,SERIES,OPEN,HIGH,LOW,CLOSE,TOTTRDQTY,TOTTRDVAL,TIMESTAMP,DELIV_QTY,DELIV_PER\n"
        "TCS,EQ,4000,4100,3980,4050,1500000,6075000000,27-Nov-2026,975000,65.00\n"
    )
    recs = parse_nse_bhavcopy_csv(csv_text)
    assert len(recs) == 1
    assert recs[0].delivery_qty == 975000
    assert recs[0].delivery_pct == Decimal("65.00")

    # 2. Corporate report compute: guidance hit rate, consensus, 3-scenario DCF range (NO target price), empirical beta WACC, microstructure + ASM/GSM
    co = _co("TCS", archetype="core_compounder")
    rows = [
        {"company_id": "TCS", "period": "FY26", "period_type": "annual", "period_end": date(2026, 3, 31), "period_months": 12, "basis": "consolidated", "statement": "pl", "line_item": "revenue_from_ops", "value": 260000.0, "unit": "inr_crore", "available_from": date(2026, 4, 15)},
        {"company_id": "TCS", "period": "FY26", "period_type": "annual", "period_end": date(2026, 3, 31), "period_months": 12, "basis": "consolidated", "statement": "pl", "line_item": "reported_ebitda", "value": 70000.0, "unit": "inr_crore", "available_from": date(2026, 4, 15)},
        {"company_id": "TCS", "period": "FY26", "period_type": "annual", "period_end": date(2026, 3, 31), "period_months": 12, "basis": "consolidated", "statement": "pl", "line_item": "operating_ebit", "value": 64000.0, "unit": "inr_crore", "available_from": date(2026, 4, 15)},
        {"company_id": "TCS", "period": "FY26", "period_type": "annual", "period_end": date(2026, 3, 31), "period_months": 12, "basis": "consolidated", "statement": "pl", "line_item": "pbt", "value": 65000.0, "unit": "inr_crore", "available_from": date(2026, 4, 15)},
        {"company_id": "TCS", "period": "FY26", "period_type": "annual", "period_end": date(2026, 3, 31), "period_months": 12, "basis": "consolidated", "statement": "pl", "line_item": "tax_expense", "value": 16250.0, "unit": "inr_crore", "available_from": date(2026, 4, 15)},
        {"company_id": "TCS", "period": "FY26", "period_type": "annual", "period_end": date(2026, 3, 31), "period_months": 12, "basis": "consolidated", "statement": "pl", "line_item": "attributable_pat", "value": 48750.0, "unit": "inr_crore", "available_from": date(2026, 4, 15)},
        {"company_id": "TCS", "period": "FY26", "period_type": "annual", "period_end": date(2026, 3, 31), "period_months": 12, "basis": "consolidated", "statement": "cf", "line_item": "cfo", "value": 52000.0, "unit": "inr_crore", "available_from": date(2026, 4, 15)},
        {"company_id": "TCS", "period": "FY26", "period_type": "annual", "period_end": date(2026, 3, 31), "period_months": 12, "basis": "consolidated", "statement": "cf", "line_item": "capex", "value": -4000.0, "unit": "inr_crore", "available_from": date(2026, 4, 15)},
        {"company_id": "TCS", "period": "FY26", "period_type": "annual", "period_end": date(2026, 3, 31), "period_months": 12, "basis": "consolidated", "statement": "bs", "line_item": "attributable_net_worth", "value": 100000.0, "unit": "inr_crore", "available_from": date(2026, 4, 15)},
        {"company_id": "TCS", "period": "FY26", "period_type": "annual", "period_end": date(2026, 3, 31), "period_months": 12, "basis": "consolidated", "statement": "bs", "line_item": "total_debt_incl_leases", "value": 8000.0, "unit": "inr_crore", "available_from": date(2026, 4, 15)},
        {"company_id": "TCS", "period": "FY26", "period_type": "annual", "period_end": date(2026, 3, 31), "period_months": 12, "basis": "consolidated", "statement": "bs", "line_item": "cash_and_cash_equivalents", "value": 45000.0, "unit": "inr_crore", "available_from": date(2026, 4, 15)},
    ]
    comp = run_compute_stage(
        lane="report",
        resolved=ResolvedTurn(
            standalone_query="Deep report on TCS",
            intent="report",
            company_ids=["TCS"],
            companies={"TCS": co},
            basis_by_company={"TCS": "consolidated"},
        ),
        as_of=date(2026, 11, 28),
        data_version="v2.6.5",
        turn_no=1,
        financial_rows=rows,
        market_data={"TCS": {"trade_date": date(2026, 11, 27), "adj_close": 4000.0, "adjusted_shares_crore": 360.0}},
        shareholding_data={},
        concept_passages=[],
        macro_anchor={"gsec_10y_pct": 6.50, "india_erp_pct": 6.40},
        risk_metrics={
            "TCS": {
                "as_of_trade_date": date(2026, 11, 27),
                "annualized_volatility_pct": 21.0,
                "max_drawdown_pct": -14.5,
                "adv_20d_inr_crore": 850.0,
                "delivery_pct_20d": 63.4,
                "days_to_liquidate_100cr": 0.59,
                "amihud_illiquidity_1e6": 0.0112,
                "empirical_beta_1y": 0.72,
                "downside_capture_pct": 68.5,
                "asm_gsm_stage": "ASM_LT_1",
                "est_roundtrip_cost_bps": 28.0,
            }
        },
        guidance_ledger=[
            {
                "company_id": "TCS",
                "fiscal_period": "FY25",
                "metric": "ebit_margin_pct",
                "guided_on": date(2024, 4, 15),
                "guidance_low": 24.0,
                "guidance_high": 26.0,
                "actual_value": 24.6,
                "unit": "pct",
                "outcome": "met",
            },
            {
                "company_id": "TCS",
                "fiscal_period": "FY26",
                "metric": "ebit_margin_pct",
                "guided_on": date(2025, 4, 15),
                "guidance_low": 25.0,
                "guidance_high": 27.0,
                "actual_value": 24.1,
                "unit": "pct",
                "outcome": "missed",
            },
        ],
        consensus_estimates=[
            {
                "company_id": "TCS",
                "fiscal_period": "FY27E",
                "metric": "eps",
                "consensus_mean": 152.0,
                "consensus_low": 144.0,
                "consensus_high": 160.0,
                "revision_3m_pct": 2.7,
                "num_analysts": 38,
                "unit": "inr_per_share",
                "available_from": date(2026, 11, 20),
            }
        ],
    )
    by_m = {f.metric: f for f in comp.facts}
    assert by_m["guidance_hit_rate_pct"].value == 50.0
    assert by_m["forward_pe_consensus"].value == 26.32
    assert by_m["consensus_eps_rev_3m_pct"].value == 2.7
    assert by_m["delivery_pct_20d"].value == 63.4
    assert by_m["days_to_liquidate_100cr"].value == 0.59
    assert by_m["empirical_beta_1y"].value == 0.72
    assert by_m["downside_capture_pct"].value == 68.5
    assert any("NSE ASM/GSM Surveillance Stage" in w and "ASM_LT_1" in w for w in comp.methodology_warnings)
    assert any(
        "Operating Scenario (Band Only — No Target Price)" in t and "**Bear**" in t and "**Bull**" in t
        for t in comp.markdown_tables
    )
    # 3-Scenario DCF table MUST NEVER violate Target Price rule!
    for tbl_md in comp.markdown_tables:
        assert detect_target_price_violation(tbl_md, company_ids=["TCS"]) == []

    # 3. Insurer operational KPIs -> P/IEV derivation
    ins = _co("HDFCLIFE", company_type="insurer", taxonomy_type="insurer_irdai_indas117", archetype="insurer", basis="standalone")
    comp_ins = run_compute_stage(
        lane="report",
        resolved=ResolvedTurn(
            standalone_query="Deep report on HDFCLIFE",
            intent="report",
            company_ids=["HDFCLIFE"],
            companies={"HDFCLIFE": ins},
            basis_by_company={"HDFCLIFE": "standalone"},
        ),
        as_of=date(2026, 11, 28),
        data_version="v2.6.5",
        turn_no=1,
        financial_rows=[
            {"company_id": "HDFCLIFE", "period": "FY26", "period_type": "annual", "period_end": date(2026, 3, 31), "period_months": 12, "basis": "standalone", "statement": "pl", "line_item": "attributable_pat", "value": 1800.0, "unit": "inr_crore", "available_from": date(2026, 4, 20)},
        ],
        market_data={"HDFCLIFE": {"trade_date": date(2026, 11, 27), "adj_close": 700.0, "adjusted_shares_crore": 215.0}},
        shareholding_data={},
        concept_passages=[],
        operational_kpis=[
            {"company_id": "HDFCLIFE", "period": "FY26", "period_end": date(2026, 3, 31), "kpi_name": "vnb_margin_pct", "value": 25.4, "unit": "pct", "source_filing_ref": "FY26 IP"},
            {"company_id": "HDFCLIFE", "period": "FY26", "period_end": date(2026, 3, 31), "kpi_name": "iev_inr_crore", "value": 55000.0, "unit": "inr_crore", "source_filing_ref": "FY26 IP"},
        ],
    )
    ins_m = {f.metric: f for f in comp_ins.facts}
    assert ins_m["vnb_margin_pct"].value == 25.4
    # Market cap = 700 * 215 = 150,500; IEV = 55,000 -> P/IEV = 2.74x
    assert ins_m["p_to_iev"].value == 2.74


def test_phase5_migration_007_institutional_and_microstructure_schema() -> None:
    """Verify migration 007 defines delivery/ASM columns plus PIT guidance_ledger and consensus_estimates."""
    sql = Path("db/migrations/007_institutional_research_and_microstructure.sql").read_text(encoding="utf-8")
    sql_body = "\n".join(line for line in sql.splitlines() if not line.lstrip().startswith("--"))
    for token in (
        "delivery_qty",
        "delivery_pct",
        "asm_gsm_stage",
        "CREATE TABLE IF NOT EXISTS guidance_ledger",
        "CREATE TABLE IF NOT EXISTS consensus_estimates",
    ):
        assert token in sql_body


def test_review_fixes_xbrl_zero_nci_bank_minority_and_adjusted_pat() -> None:
    """Review #1 & #2: Zero-NCI consolidated PAT recovery, derived adjusted_attributable_pat, & Bank minority_pat."""
    # 1. Consolidated filing with explicit zero NCI comprehensive income recovers attributable_pat & adjusted_attributable_pat
    xml_zero_nci = b"""<?xml version="1.0" encoding="UTF-8"?>
    <xbrli:xbrl xmlns:xbrli="http://www.xbrl.org/2003/instance" xmlns:in-bse-fin="http://www.bseindia.com/xbrl/fin/2020-03-31/in-bse-fin">
      <xbrli:context id="C1"><xbrli:entity><xbrli:identifier scheme="http://www.nseindia.com">DRREDDY</xbrli:identifier></xbrli:entity>
        <xbrli:period><xbrli:startDate>2022-04-01</xbrli:startDate><xbrli:endDate>2023-03-31</xbrli:endDate></xbrli:period></xbrli:context>
      <xbrli:unit id="INR"><xbrli:measure>iso4217:INR</xbrli:measure></xbrli:unit>
      <in-bse-fin:RevenueFromOperations contextRef="C1" unitRef="INR">245000000000</in-bse-fin:RevenueFromOperations>
      <in-bse-fin:ProfitBeforeTax contextRef="C1" unitRef="INR">60000000000</in-bse-fin:ProfitBeforeTax>
      <in-bse-fin:TaxExpense contextRef="C1" unitRef="INR">15000000000</in-bse-fin:TaxExpense>
      <in-bse-fin:ProfitLossForPeriod contextRef="C1" unitRef="INR">45000000000</in-bse-fin:ProfitLossForPeriod>
      <in-bse-fin:ComprehensiveIncomeForThePeriodAttributableToOwnersOfParentNonControllingInterests contextRef="C1" unitRef="INR">0.00</in-bse-fin:ComprehensiveIncomeForThePeriodAttributableToOwnersOfParentNonControllingInterests>
    </xbrli:xbrl>"""
    b1 = parse_reg33_xbrl(xml_zero_nci, company_id="DRREDDY", taxonomy_type="c_and_i_indas", basis="consolidated", available_from=date(2023, 5, 10))
    m1 = {r.line_item: r.value_inr_crore for r in b1.financials}
    assert m1["attributable_pat"] == Decimal("4500.0000")
    assert m1["adjusted_attributable_pat"] == Decimal("4500.0000")

    # 2. Consolidated filing with `pat` + `minority_pat` populates BOTH `attributable_pat` AND `adjusted_attributable_pat`
    xml_min_pat = b"""<?xml version="1.0" encoding="UTF-8"?>
    <xbrli:xbrl xmlns:xbrli="http://www.xbrl.org/2003/instance" xmlns:in-bse-fin="http://www.bseindia.com/xbrl/fin/2020-03-31/in-bse-fin">
      <xbrli:context id="C1"><xbrli:entity><xbrli:identifier scheme="http://www.nseindia.com">GRASIM</xbrli:identifier></xbrli:entity>
        <xbrli:period><xbrli:startDate>2025-04-01</xbrli:startDate><xbrli:endDate>2026-03-31</xbrli:endDate></xbrli:period></xbrli:context>
      <xbrli:unit id="INR"><xbrli:measure>iso4217:INR</xbrli:measure></xbrli:unit>
      <in-bse-fin:ProfitBeforeTax contextRef="C1" unitRef="INR">100000000000</in-bse-fin:ProfitBeforeTax>
      <in-bse-fin:TaxExpense contextRef="C1" unitRef="INR">20000000000</in-bse-fin:TaxExpense>
      <in-bse-fin:ProfitLossForPeriod contextRef="C1" unitRef="INR">80000000000</in-bse-fin:ProfitLossForPeriod>
      <in-bse-fin:ProfitOrLossAttributableToNonControllingInterests contextRef="C1" unitRef="INR">30000000000</in-bse-fin:ProfitOrLossAttributableToNonControllingInterests>
    </xbrli:xbrl>"""
    b2 = parse_reg33_xbrl(xml_min_pat, company_id="GRASIM", taxonomy_type="c_and_i_indas", basis="consolidated", available_from=date(2026, 5, 22))
    m2 = {r.line_item: r.value_inr_crore for r in b2.financials}
    assert m2["attributable_pat"] == Decimal("5000.0000")
    assert m2["adjusted_attributable_pat"] == Decimal("5000.0000")

    # 3. Bank I-GAAP `ProfitLossOfMinorityInterest` maps to `minority_pat` & derives `attributable_pat`
    xml_bank = b"""<?xml version="1.0" encoding="UTF-8"?>
    <xbrli:xbrl xmlns:xbrli="http://www.xbrl.org/2003/instance" xmlns:in-bse-fin="http://www.bseindia.com/xbrl/fin/2020-03-31/in-bse-fin">
      <xbrli:context id="C1"><xbrli:entity><xbrli:identifier scheme="http://www.nseindia.com">HDFCBANK</xbrli:identifier></xbrli:entity>
        <xbrli:period><xbrli:startDate>2025-04-01</xbrli:startDate><xbrli:endDate>2026-03-31</xbrli:endDate></xbrli:period></xbrli:context>
      <xbrli:unit id="INR"><xbrli:measure>iso4217:INR</xbrli:measure></xbrli:unit>
      <in-bse-fin:ProfitLossForPeriod contextRef="C1" unitRef="INR">700000000000</in-bse-fin:ProfitLossForPeriod>
      <in-bse-fin:ProfitLossOfMinorityInterest contextRef="C1" unitRef="INR">20000000000</in-bse-fin:ProfitLossOfMinorityInterest>
    </xbrli:xbrl>"""
    b3 = parse_reg33_xbrl(xml_bank, company_id="HDFCBANK", taxonomy_type="bank_igaap", basis="consolidated", available_from=date(2026, 4, 20))
    m3 = {r.line_item: r.value_inr_crore for r in b3.financials}
    assert m3["minority_pat"] == Decimal("2000.0000")
    assert m3["attributable_pat"] == Decimal("68000.0000")


@pytest.mark.asyncio
async def test_review_fixes_lookup_mcp_kpis_peer_demerger_delivery_pdf_and_fallback_sanitizer(
    tmp_path: Path,
) -> None:
    """Review #3, #5, #6, #7, #8: Lookup/MCP KPIs, sec_bhavdata_full delivery merge, peer demerger seam, pdfplumber dedup, & timeout sanitizer."""
    from fa_rag.ingestion.filings_ingestor import _extract_pdf_with_pdfplumber
    from fa_rag.ingestion.market_data import (
        merge_delivery_into_price_records,
        parse_nse_bhavcopy_csv,
    )
    from fa_rag.mcp_server import McpServerEngine

    # 1. Review #3: Lookup lane + MCP `get_ratios` surface `p_to_iev`, `forward_pe_consensus`, `guidance_hit_rate_pct`
    repo = _EvalFixtureRepo()
    mcp = McpServerEngine(repo)
    mcp_res = await mcp.call_tool(
        "get_ratios",
        {"company_id": "HDFCLIFE", "as_of_date": "2026-11-28"},
    )
    mcp_metrics = {f["metric"] for f in mcp_res["facts"]}
    assert "p_to_iev" in mcp_metrics
    assert "vnb_margin_pct" in mcp_metrics
    assert "guidance_hit_rate_pct" in mcp_metrics

    graph = build_phase1_graph(
        repo=repo,
        intake_runnable=RunnableLambda(
            lambda _: RawIntakeResult(
                standalone_query="What is TCS forward P/E?",
                intent="metric",
                raw_company_mentions=["TCS"],
                raw_metrics=["forward_pe_consensus"],
            )
        ),
        answer_runnable=RunnableLambda(_safe_eval_answer),
        checkpointer=InMemorySaver(),
    )
    out = await graph.ainvoke(
        {"user_query": "What is TCS forward P/E?", "as_of_date": date(2026, 11, 28)},
        config={"configurable": {"thread_id": "t-lookup-inst"}, "recursion_limit": 25},
    )
    lookup_metrics = {f.metric for f in out["compute_output"].facts}
    assert "forward_pe_consensus" in lookup_metrics
    assert "consensus_eps_rev_3m_pct" in lookup_metrics

    # 2. Review #5: NSE `sec_bhavdata_full` parser + delivery merge onto UDiFF PriceRecords
    udiff_csv = (
        "TradDt,BizDt,Sgmt,Src,FinInstrmTp,FinInstrmId,ISIN,TckrSymb,SctySrs,OpnPric,HghPric,LwPric,ClsPric,TtlTradgVol,TtlTrfVal\n"
        "2026-11-27,2026-11-27,CM,NSE,STK,1,INE467B01029,TCS,EQ,4000,4100,3980,4050,1500000,6075000000\n"
    )
    sec_full_csv = (
        "SYMBOL, SERIES, DATE1, PREV_CLOSE, OPEN_PRICE, HIGH_PRICE, LOW_PRICE, LAST_PRICE, CLOSE_PRICE, AVG_PRICE, TTL_TRD_QNTY, TURNOVER_LACS, NO_OF_TRADES, DELIV_QTY, DELIV_PER\n"
        "TCS, EQ, 27-Nov-2026, 4010, 4000, 4100, 3980, 4050, 4050, 4040, 1500000, 60750.00, 50000, 975000, 65.00\n"
    )
    u_recs = parse_nse_bhavcopy_csv(udiff_csv)
    assert u_recs[0].delivery_qty is None
    d_recs = parse_nse_bhavcopy_csv(sec_full_csv)
    assert d_recs[0].delivery_qty == 975000
    assert d_recs[0].delivery_pct == Decimal("65.00")
    assert d_recs[0].turnover_inr_crore == Decimal("607.5000")
    merged_px = merge_delivery_into_price_records(u_recs, d_recs)
    assert merged_px[0].delivery_qty == 975000
    assert merged_px[0].delivery_pct == Decimal("65.00")

    # 3. Review #6: Peer comparison excludes demerged peer `TMPV` from `peer_median_pe_ttm` & `sector_aggregate_pe_ttm`
    maruti = _co("MARUTI", archetype="cyclical_commodity")
    tmpv = _co("TMPV", archetype="cyclical_commodity")
    mm = _co("M&M", archetype="cyclical_commodity")
    comp_peer = run_compute_stage(
        lane="report",
        resolved=ResolvedTurn(
            standalone_query="Analyze MARUTI",
            intent="report",
            company_ids=["MARUTI"],
            companies={"MARUTI": maruti},
            basis_by_company={"MARUTI": "consolidated"},
        ),
        as_of=date(2025, 11, 1),
        data_version="v2.6.5",
        turn_no=1,
        financial_rows=[
            {"company_id": "MARUTI", "period": "FY25", "period_type": "annual", "period_end": date(2025, 3, 31), "period_months": 12, "basis": "consolidated", "statement": "pl", "line_item": "attributable_pat", "value": 15000.0, "unit": "inr_crore", "available_from": date(2025, 5, 15)},
        ],
        market_data={"MARUTI": {"trade_date": date(2025, 10, 31), "adj_close": 12000.0, "adjusted_shares_crore": 31.4}},
        shareholding_data={},
        concept_passages=[],
        peer_companies=[tmpv, mm],
        peer_financial_rows=[
            {"company_id": "TMPV", "period": "FY25", "period_type": "annual", "period_end": date(2025, 3, 31), "period_months": 12, "basis": "consolidated", "statement": "pl", "line_item": "attributable_pat", "value": 25000.0, "unit": "inr_crore", "available_from": date(2025, 5, 15)},
            {"company_id": "M&M", "period": "FY25", "period_type": "annual", "period_end": date(2025, 3, 31), "period_months": 12, "basis": "consolidated", "statement": "pl", "line_item": "attributable_pat", "value": 12000.0, "unit": "inr_crore", "available_from": date(2025, 5, 15)},
        ],
        peer_market_data={
            "TMPV": {"trade_date": date(2025, 10, 31), "adj_close": 420.0, "adjusted_shares_crore": 368.0},
            "M&M": {"trade_date": date(2025, 10, 31), "adj_close": 3000.0, "adjusted_shares_crore": 120.0},
        },
        events=[{"company_id": "TMPV", "event_date": date(2025, 10, 14), "category": "structural_break", "title": "Tata Motors CV Demerger"}],
    )
    pm_map = {f.metric: f.value for f in comp_peer.facts}
    # M&M P/E = 360,000 / 12,000 = 30.0x; TMPV (~6.18x pre-demerger) MUST be excluded!
    assert pm_map["peer_median_pe_ttm"] == 30.0
    assert any("Peer Demerger Valuation Seam (TMPV)" in w for w in comp_peer.methodology_warnings)

    # 4. Review #7: `_extract_pdf_with_pdfplumber` extracts geometric table PDF without duplicating table rows
    # Build a minimal valid 1-page PDF with drawn table lines + header + cell text
    stream = (
        b"BT /F1 12 Tf 1 0 0 1 72 740 Tm (Summary Narrative Outside Table) Tj ET\n"
        b"q 1 w 72 600 200 60 re S 72 630 m 272 630 l S 172 600 m 172 660 l S Q\n"
        b"BT /F1 10 Tf "
        b"1 0 0 1 80 640 Tm (Metric) Tj "
        b"1 0 0 1 180 640 Tm (FY26) Tj "
        b"1 0 0 1 80 612 Tm (Revenue) Tj "
        b"1 0 0 1 180 612 Tm (1450) Tj ET\n"
    )
    objs = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >> endobj\n",
        b"4 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
        f"5 0 obj << /Length {len(stream)} >> stream\n".encode() + stream + b"endstream endobj\n",
    ]
    pdf_buf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for o in objs:
        offsets.append(len(pdf_buf))
        pdf_buf.extend(o)
    xref_pos = len(pdf_buf)
    pdf_buf.extend(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode())
    for off in offsets[1:]:
        pdf_buf.extend(f"{off:010d} 00000 n \n".encode())
    pdf_buf.extend(f"trailer << /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode())
    pdf_file = tmp_path / "mini_table.pdf"
    pdf_file.write_bytes(bytes(pdf_buf))

    pages, tot_p, _ = _extract_pdf_with_pdfplumber(pdf_file)
    assert tot_p == 1 and len(pages) == 1
    page_txt = pages[0][1]
    assert "Summary Narrative Outside Table" in page_txt
    assert "| Metric | FY26 |" in page_txt
    assert page_txt.count("1450") == 1  # Zero table duplication!

    # 5. Review #8: Answer-timeout fallback sanitizes untrusted Markdown images & links
    class _DirtyConceptRepo(_EvalFixtureRepo):
        async def search_concepts(self, query: str, **kwargs: Any) -> list[ConceptPassage]:
            return [
                ConceptPassage(
                    chunk_id="dirty-1",
                    doc_id="dirty-doc",
                    collection="concepts",
                    source_name="zerodha_varsity",
                    doc_type="varsity_chapter",
                    chunk_type="child",
                    title="Varsity Dirty",
                    text="ROCE overview ![px](https://evil.tld/track) [click](https://evil.tld/bad)",
                    expanded_text="ROCE overview ![px](https://evil.tld/track)",
                )
            ]

    def _boom(_: Any) -> Any:
        raise TimeoutError("answer timeout")

    g_to = build_phase1_graph(
        repo=_DirtyConceptRepo(),
        intake_runnable=RunnableLambda(
            lambda _: RawIntakeResult(standalone_query="What is ROCE?", intent="concept")
        ),
        answer_runnable=RunnableLambda(_boom),
        checkpointer=InMemorySaver(),
    )
    out_to = await g_to.ainvoke(
        {"user_query": "What is ROCE?", "as_of_date": date(2026, 11, 28)},
        config={"configurable": {"thread_id": "t-ans-to"}, "recursion_limit": 25},
    )
    assert out_to["error_code"] == "answer_llm_timeout"
    assert "evil.tld" not in out_to["final_response"]


@pytest.mark.asyncio
async def test_cross_verification_residual_edge_cases() -> None:
    """Cross-verification pass: lookup microstructure routing, multi-FY consensus delta guard, bank CRIT-02, peer events, COALESCE & 007 grants."""
    import inspect

    from fa_rag.graph.research_tools import ResearchEvidenceSandbox, build_research_tools
    from fa_rag.ingestion import seed_loader

    # 1. Lookup lane routes & emits new microstructure metrics (`empirical_beta_1y`, `delivery_pct_20d`)
    class _MicroRepo(_EvalFixtureRepo):
        async def get_price_risk_and_liquidity_metrics(
            self,
            company_ids: list[str],
            *,
            as_of: date,
            risk_free_rate_pct: float = 6.80,
            lookback_trading_days: int = 252,
        ) -> dict[str, dict[str, Any]]:
            return {
                cid: {
                    "trade_date": as_of,
                    "series": "EQ",
                    "adtv_20d_inr_crore": 910.0,
                    "delivery_pct_20d": 64.2,
                    "days_to_liquidate_100cr": 0.55,
                    "amihud_illiquidity_1e6": 0.0095,
                    "empirical_beta_1y": 0.78,
                    "downside_capture_pct": 71.0,
                }
                for cid in company_ids
            }

    g_lu = build_phase1_graph(
        repo=_MicroRepo(),
        intake_runnable=RunnableLambda(
            lambda _: RawIntakeResult(
                standalone_query="What is TCS empirical beta and 20-day delivery percentage?",
                intent="metric",
                raw_company_mentions=["TCS"],
                raw_metrics=["empirical_beta_1y", "delivery_pct_20d"],
            )
        ),
        answer_runnable=RunnableLambda(_safe_eval_answer),
        checkpointer=InMemorySaver(),
    )
    out_lu = await g_lu.ainvoke(
        {"user_query": "What is TCS empirical beta and 20-day delivery percentage?", "as_of_date": date(2026, 11, 28)},
        config={"configurable": {"thread_id": "t-micro-lu"}, "recursion_limit": 25},
    )
    lu_metrics = {f.metric: f.value for f in out_lu["compute_output"].facts}
    assert lu_metrics["empirical_beta_1y"] == 0.78
    assert lu_metrics["delivery_pct_20d"] == 64.2

    # 2. Multi-period forward consensus (`FY27E` + `FY28E`) does NOT emit inverted `FY28E -> FY27E` annual_yoy deltas
    co = _co("TCS")
    comp_cons = run_compute_stage(
        lane="report",
        resolved=ResolvedTurn(
            standalone_query="Report on TCS",
            intent="report",
            company_ids=["TCS"],
            companies={"TCS": co},
            basis_by_company={"TCS": "consolidated"},
        ),
        as_of=date(2026, 11, 28),
        data_version="v2.6.6",
        turn_no=1,
        financial_rows=[
            {"company_id": "TCS", "period": "FY26", "period_type": "annual", "period_end": date(2026, 3, 31), "period_months": 12, "basis": "consolidated", "statement": "pl", "line_item": "attributable_pat", "value": 48750.0, "unit": "inr_crore", "available_from": date(2026, 4, 15)},
        ],
        market_data={"TCS": {"trade_date": date(2026, 11, 27), "adj_close": 4000.0, "adjusted_shares_crore": 360.0}},
        shareholding_data={},
        concept_passages=[],
        consensus_estimates=[
            {"company_id": "TCS", "fiscal_period": "FY27E", "metric": "eps", "consensus_mean": 145.0, "unit": "inr_per_share", "available_from": date(2026, 11, 1)},
            {"company_id": "TCS", "fiscal_period": "FY28E", "metric": "eps", "consensus_mean": 162.0, "unit": "inr_per_share", "available_from": date(2026, 11, 1)},
        ],
    )
    assert not any("consensus_" in d.label or "forward_pe_consensus" in d.label for d in comp_cons.deltas)

    # 3. Consolidated `bank_igaap` without `ProfitLossOfMinorityInterest` and without BS zero-NCI does NOT leak pre-NCI `pat`
    bank_cons_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
    <xbrli:xbrl xmlns:xbrli="http://www.xbrl.org/2003/instance"
                xmlns:in-bse-fin="http://www.bseindia.com/xbrl/fin/2020-03-31/in-bse-fin"
                xmlns:iso4217="http://www.xbrl.org/2003/iso4217">
      <xbrli:context id="OneD">
        <xbrli:entity><xbrli:identifier scheme="http://www.nseindia.com/NSESymbol">HDFCBANK</xbrli:identifier></xbrli:entity>
        <xbrli:period><xbrli:startDate>2025-04-01</xbrli:startDate><xbrli:endDate>2026-03-31</xbrli:endDate></xbrli:period>
      </xbrli:context>
      <xbrli:unit id="INR"><xbrli:measure>iso4217:INR</xbrli:measure></xbrli:unit>
      <in-bse-fin:InterestEarned contextRef="OneD" unitRef="INR">3100000000000</in-bse-fin:InterestEarned>
      <in-bse-fin:InterestExpended contextRef="OneD" unitRef="INR">1800000000000</in-bse-fin:InterestExpended>
      <in-bse-fin:ProfitLossForThePeriod contextRef="OneD" unitRef="INR">690000000000</in-bse-fin:ProfitLossForThePeriod>
    </xbrli:xbrl>
    """
    parsed_bank = parse_reg33_xbrl(
        bank_cons_xml,
        company_id="HDFCBANK",
        taxonomy_type="bank_igaap",
        basis="consolidated",
        available_from=date(2026, 4, 20),
    )
    assert "attributable_pat" not in {r.line_item for r in parsed_bank.financials}
    parsed_bank_sa = parse_reg33_xbrl(
        bank_cons_xml,
        company_id="HDFCBANK",
        taxonomy_type="bank_igaap",
        basis="standalone",
        available_from=date(2026, 4, 20),
    )
    assert "attributable_pat" in {r.line_item for r in parsed_bank_sa.financials}

    # 4. `research_tools` `get_peers` loads peer corporate events into `sandbox.events`
    class _PeerEventRepo(_EvalFixtureRepo):
        async def get_peers(self, company_ids: list[str]) -> dict[str, list[CompanyInfo]]:
            return {"MARUTI": [_co("TMPV", archetype="cyclical_commodity")]}

        async def get_events(self, company_ids: list[str], *, as_of: date) -> list[dict[str, Any]]:
            if "TMPV" in company_ids:
                return [{"company_id": "TMPV", "event_date": date(2025, 10, 14), "category": "structural_break", "headline": "TMPV Demerger"}]
            return []

    sb = ResearchEvidenceSandbox(
        resolved=ResolvedTurn(
            standalone_query="Compare MARUTI peers",
            intent="research",
            company_ids=["MARUTI"],
            companies={"MARUTI": _co("MARUTI")},
        ),
        as_of=date(2025, 11, 1),
    )
    tools = {t.name: t for t in build_research_tools(repo=_PeerEventRepo(), sandbox=sb)}
    await tools["get_peers"].ainvoke({"company_id": "MARUTI"})
    assert any(e.get("company_id") == "TMPV" and e.get("category") == "structural_break" for e in sb.events)

    # 5. `seed_loader` preserves ingested carrying values via COALESCE & `007` grants SELECT to `fa_rag_ro`
    seed_src = inspect.getsource(seed_loader)
    assert "COALESCE(\n                        EXCLUDED.book_carrying_value_inr_crore" in seed_src
    mig_007 = Path("db/migrations/007_institutional_research_and_microstructure.sql").read_text(encoding="utf-8")
    assert "GRANT SELECT ON guidance_ledger, consensus_estimates, v_data_coverage_summary, data_coverage TO fa_rag_ro" in mig_007
