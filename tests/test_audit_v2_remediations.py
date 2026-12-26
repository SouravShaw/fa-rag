"""
Regression Test Suite for Principal Technical & Institutional Financial Audit v2 Remediations
(CRITICAL-1..CRITICAL-6, HIGH-1..HIGH-8, MEDIUM-1..MEDIUM-4, LOW-1..LOW-2).
"""

from __future__ import annotations

import inspect
import json
from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableLambda
from langgraph.checkpoint.memory import InMemorySaver

from fa_rag.api import create_app
from fa_rag.domain.compute import run_compute_stage
from fa_rag.domain.external_providers import run_whitelisted_calculator
from fa_rag.domain.models import (
    CompanyInfo,
    ComputeOutput,
    ConceptPassage,
    QuotedFigure,
    RawIntakeResult,
    ResolvedTurn,
)
from fa_rag.domain.repository import DomainRepository
from fa_rag.domain.verifier import (
    check_causal_entailment,
    check_delta_basis_in_sentence,
    find_bare_financial_quantities,
    verify_quoted_figures,
)
from fa_rag.evals import (
    _EvalExplicitCacheManager,
    _EvalFixtureRepo,
    _safe_eval_answer,
    _safe_eval_exec_summary,
    _safe_eval_report_section,
)
from fa_rag.graph.report_dag import build_canonical_fact_sheet
from fa_rag.graph.research_tools import ResearchEvidenceSandbox, build_research_tools
from fa_rag.graph.runtime import ALLOWED_CHECKPOINT_TYPES, should_retry_intake_error
from fa_rag.graph.workflow import build_phase1_graph
from fa_rag.ingestion.market_data import (
    apply_corporate_action_overrides,
    parse_nse_bhavcopy_csv,
    parse_nse_corporate_action_rows,
)
from fa_rag.ingestion.xbrl_parser import parse_reg33_xbrl
from fa_rag.mcp_server import McpServerEngine, validate_mcp_http_headers


def test_c1_repository_and_eval_fixture_signature_parity() -> None:
    """CRITICAL-1: Ensure `_EvalFixtureRepo` and live `DomainRepository` share exact parameter contracts."""
    for method_name in (
        "get_alias_lookup_map",
        "get_company_coverage",
        "get_peers",
        "get_price_risk_and_liquidity_metrics",
    ):
        real_sig = inspect.signature(getattr(DomainRepository, method_name))
        mock_sig = inspect.signature(getattr(_EvalFixtureRepo, method_name))
        assert set(mock_sig.parameters.keys()) <= set(real_sig.parameters.keys()), (
            f"Signature drift on {method_name}: mock={mock_sig} vs real={real_sig}"
        )


def test_c3_m2_pre_fy24_nse_bank_xbrl_recovery_post_mi_pat_and_chronological_period() -> None:
    """CRITICAL-3 & MEDIUM-2: Recover legacy FY20-FY23 NSE Banking XBRLs, post-MI PAT, and chronological period."""
    real_xml_path = Path(
        "data/xbrl/HDFCBANK/HDFCBANK_REG33_ANNUAL_31-Mar-2022_consolidated_1130956.xml"
    )
    if real_xml_path.exists():
        bundle = parse_reg33_xbrl(
            real_xml_path.read_bytes(),
            company_id="HDFCBANK",
            taxonomy_type="bank_igaap",
            basis="consolidated",
            available_from=date(2022, 4, 18),
        )
        assert bundle.reconciliation.passed is True, bundle.reconciliation.quarantined_reasons
        assert len(bundle.financials) > 10
        fy22_map = {
            r.line_item: r.value_inr_crore
            for r in bundle.financials
            if r.period == "FY22"
        }
        # Post-MI attributable PAT (38,052.75 Cr) MUST win over pre-MI PAT (38,150.90 Cr)!
        assert fy22_map["attributable_pat"] == Decimal("38052.7500")
        assert fy22_map["pat"] == Decimal("38150.9000")
        assert fy22_map["reserves_and_surplus"] == Decimal("246771.6200")
        # Chronological selection picks FY22 (12M ended 2022-03-31) over Q4FY22 (3M)
        assert bundle.document.period == "FY22"

    # Chronological period selection: Q1FY27 (2026-06-30) MUST win over comparative Q4FY26 (2026-03-31)
    chron_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
    <xbrli:xbrl xmlns:xbrli="http://www.xbrl.org/2003/instance" xmlns:in-bse-fin="http://www.bseindia.com/xbrl/fin/2020-03-31/in-bse-fin">
      <xbrli:context id="C_Q1FY27"><xbrli:entity><xbrli:identifier scheme="http://www.nseindia.com">TCS</xbrli:identifier></xbrli:entity>
        <xbrli:period><xbrli:startDate>2026-04-01</xbrli:startDate><xbrli:endDate>2026-06-30</xbrli:endDate></xbrli:period></xbrli:context>
      <xbrli:context id="C_Q4FY26"><xbrli:entity><xbrli:identifier scheme="http://www.nseindia.com">TCS</xbrli:identifier></xbrli:entity>
        <xbrli:period><xbrli:startDate>2026-01-01</xbrli:startDate><xbrli:endDate>2026-03-31</xbrli:endDate></xbrli:period></xbrli:context>
      <xbrli:unit id="INR"><xbrli:measure>iso4217:INR</xbrli:measure></xbrli:unit>
      <in-bse-fin:RevenueFromOperations contextRef="C_Q1FY27" unitRef="INR">650000000000</in-bse-fin:RevenueFromOperations>
      <in-bse-fin:Expenses contextRef="C_Q1FY27" unitRef="INR">480000000000</in-bse-fin:Expenses>
      <in-bse-fin:ProfitBeforeTax contextRef="C_Q1FY27" unitRef="INR">170000000000</in-bse-fin:ProfitBeforeTax>
      <in-bse-fin:RevenueFromOperations contextRef="C_Q4FY26" unitRef="INR">630000000000</in-bse-fin:RevenueFromOperations>
      <in-bse-fin:Expenses contextRef="C_Q4FY26" unitRef="INR">470000000000</in-bse-fin:Expenses>
      <in-bse-fin:ProfitBeforeTax contextRef="C_Q4FY26" unitRef="INR">160000000000</in-bse-fin:ProfitBeforeTax>
    </xbrli:xbrl>"""
    b_chron = parse_reg33_xbrl(
        chron_xml,
        company_id="TCS",
        taxonomy_type="c_and_i_indas",
        basis="consolidated",
        available_from=date(2026, 7, 15),
    )
    assert b_chron.document.period == "Q1FY27"


def test_c5_h5_m2_m4_unlevered_fcff_reverse_dcf_dynamic_wacc_beta_sensitivity_and_half_yearly_yoy() -> None:
    """CRITICAL-5, HIGH-5, MEDIUM-2, MEDIUM-4: Dynamic WACC beta/spread, Unlevered FCFF, 3x3 grid, Bank credit cost, H1 YoY."""
    fmcg = CompanyInfo(
        company_id="HINDUNILVR",
        name="Hindustan Unilever Ltd.",
        nse_symbol="HINDUNILVR",
        sector="Fast Moving Consumer Goods",
        industry="FMCG",
        company_type="non_financial",
        taxonomy_type="c_and_i_indas",
        analysis_archetype="core_compounder",
        default_basis="consolidated",
    )
    metal = CompanyInfo(
        company_id="TATASTEEL",
        name="Tata Steel Ltd.",
        nse_symbol="TATASTEEL",
        sector="Metals & Mining",
        industry="Ferrous Metals",
        company_type="non_financial",
        taxonomy_type="c_and_i_indas",
        analysis_archetype="cyclical_commodity",
        default_basis="consolidated",
    )
    macro = {"gsec_10y_pct": 6.50, "india_erp_pct": 6.40}

    def _run_co(co: CompanyInfo, ic_fc: float) -> ComputeOutput:
        return run_compute_stage(
            lane="report",
            resolved=ResolvedTurn(
                standalone_query=f"Analyze {co.company_id}",
                intent="report",
                company_ids=[co.company_id],
                companies={co.company_id: co},
                basis_by_company={co.company_id: "consolidated"},
            ),
            as_of=date(2026, 11, 28),
            data_version="v2.6.5",
            turn_no=1,
            financial_rows=[
                {"company_id": co.company_id, "period": "FY26", "period_type": "annual", "period_end": date(2026, 3, 31), "period_months": 12, "basis": "consolidated", "statement": "pl", "line_item": "revenue_from_ops", "value": 100000.0, "unit": "inr_crore", "available_from": date(2026, 5, 1)},
                {"company_id": co.company_id, "period": "FY26", "period_type": "annual", "period_end": date(2026, 3, 31), "period_months": 12, "basis": "consolidated", "statement": "pl", "line_item": "reported_ebitda", "value": 25000.0, "unit": "inr_crore", "available_from": date(2026, 5, 1)},
                {"company_id": co.company_id, "period": "FY26", "period_type": "annual", "period_end": date(2026, 3, 31), "period_months": 12, "basis": "consolidated", "statement": "pl", "line_item": "operating_ebit", "value": 20000.0, "unit": "inr_crore", "available_from": date(2026, 5, 1)},
                {"company_id": co.company_id, "period": "FY26", "period_type": "annual", "period_end": date(2026, 3, 31), "period_months": 12, "basis": "consolidated", "statement": "pl", "line_item": "finance_costs", "value": ic_fc, "unit": "inr_crore", "available_from": date(2026, 5, 1)},
                {"company_id": co.company_id, "period": "FY26", "period_type": "annual", "period_end": date(2026, 3, 31), "period_months": 12, "basis": "consolidated", "statement": "pl", "line_item": "pbt", "value": 18000.0, "unit": "inr_crore", "available_from": date(2026, 5, 1)},
                {"company_id": co.company_id, "period": "FY26", "period_type": "annual", "period_end": date(2026, 3, 31), "period_months": 12, "basis": "consolidated", "statement": "pl", "line_item": "tax_expense", "value": 4500.0, "unit": "inr_crore", "available_from": date(2026, 5, 1)},
                {"company_id": co.company_id, "period": "FY26", "period_type": "annual", "period_end": date(2026, 3, 31), "period_months": 12, "basis": "consolidated", "statement": "pl", "line_item": "attributable_pat", "value": 13500.0, "unit": "inr_crore", "available_from": date(2026, 5, 1)},
                {"company_id": co.company_id, "period": "FY26", "period_type": "annual", "period_end": date(2026, 3, 31), "period_months": 12, "basis": "consolidated", "statement": "cf", "line_item": "cfo", "value": 19000.0, "unit": "inr_crore", "available_from": date(2026, 5, 1)},
                {"company_id": co.company_id, "period": "FY26", "period_type": "annual", "period_end": date(2026, 3, 31), "period_months": 12, "basis": "consolidated", "statement": "cf", "line_item": "capex", "value": -4000.0, "unit": "inr_crore", "available_from": date(2026, 5, 1)},
                {"company_id": co.company_id, "period": "FY26", "period_type": "annual", "period_end": date(2026, 3, 31), "period_months": 12, "basis": "consolidated", "statement": "bs", "line_item": "attributable_net_worth", "value": 50000.0, "unit": "inr_crore", "available_from": date(2026, 5, 1)},
                {"company_id": co.company_id, "period": "FY26", "period_type": "annual", "period_end": date(2026, 3, 31), "period_months": 12, "basis": "consolidated", "statement": "bs", "line_item": "total_debt_incl_leases", "value": 20000.0, "unit": "inr_crore", "available_from": date(2026, 5, 1)},
                # Two H1 periods -> must emit `half_yearly_yoy`, NOT `sequential_qoq`!
                {"company_id": co.company_id, "period": "H1FY27", "period_type": "half_yearly", "period_end": date(2026, 9, 30), "period_months": 6, "basis": "consolidated", "statement": "bs", "line_item": "financial_debt_ex_leases", "value": 15000.0, "unit": "inr_crore", "available_from": date(2026, 10, 20)},
                {"company_id": co.company_id, "period": "H1FY26", "period_type": "half_yearly", "period_end": date(2025, 9, 30), "period_months": 6, "basis": "consolidated", "statement": "bs", "line_item": "financial_debt_ex_leases", "value": 18000.0, "unit": "inr_crore", "available_from": date(2025, 10, 20)},
            ],
            market_data={co.company_id: {"trade_date": date(2026, 11, 27), "adj_close": 1000.0, "adjusted_shares_crore": 300.0}},
            shareholding_data={},
            concept_passages=[],
            macro_anchor=macro,
        )

    out_fmcg = _run_co(fmcg, ic_fc=500.0)
    out_metal = _run_co(metal, ic_fc=9000.0)
    coe_fmcg = next(f.value for f in out_fmcg.facts if f.metric == "cost_of_equity_pct")
    coe_metal = next(f.value for f in out_metal.facts if f.metric == "cost_of_equity_pct")
    # Dynamic beta differentiates defensive FMCG (~0.68) from cyclical Metals (~1.38)
    assert coe_fmcg is not None and coe_metal is not None and coe_metal > coe_fmcg + 3.5

    # 3x3 Reverse-DCF sensitivity matrix rendered on report lane
    assert any("Reverse-DCF Implied 10Y FCFF CAGR" in tbl for tbl in out_fmcg.markdown_tables)

    # H1FY27 vs H1FY26 emitted as `half_yearly_yoy`, NEVER `sequential_qoq`
    hy_delta = next(d for d in out_fmcg.deltas if "H1FY26 -> H1FY27" in d.label)
    assert hy_delta.comparison_basis == "half_yearly_yoy"
    assert check_delta_basis_in_sentence(f"Debt fell {hy_delta.alias} YoY.", {hy_delta.alias: hy_delta}) == []

    # Calculator Reverse-DCF Firm EV vs Equity FCFE parity
    rdcf_firm = run_whitelisted_calculator(
        "reverse_dcf",
        {"market_cap": 200000, "net_debt": 50000, "base_fcf": 10000, "after_tax_interest": 2000, "wacc_pct": 11.5},
    )
    rdcf_ev = run_whitelisted_calculator(
        "reverse_dcf",
        {"enterprise_value": 250000, "base_fcff": 12000, "wacc_pct": 11.5},
    )
    assert rdcf_firm["result"] == rdcf_ev["result"]

    # Bank Credit Cost (bps) & PPOP/Assets (%)
    bank = CompanyInfo(
        company_id="HDFCBANK",
        name="HDFC Bank Ltd.",
        nse_symbol="HDFCBANK",
        sector="Financial Services",
        industry="Bank",
        company_type="bank",
        taxonomy_type="bank_igaap",
        analysis_archetype="bank",
        default_basis="standalone",
    )
    out_bank = run_compute_stage(
        lane="report",
        resolved=ResolvedTurn(
            standalone_query="Analyze HDFC Bank",
            intent="report",
            company_ids=["HDFCBANK"],
            companies={"HDFCBANK": bank},
            basis_by_company={"HDFCBANK": "standalone"},
        ),
        as_of=date(2026, 11, 28),
        data_version="v2.6.5",
        turn_no=1,
        financial_rows=[
            {"company_id": "HDFCBANK", "period": "FY26", "period_type": "annual", "period_end": date(2026, 3, 31), "period_months": 12, "basis": "standalone", "statement": "pl", "line_item": "ppop", "value": 95000.0, "unit": "inr_crore", "available_from": date(2026, 4, 20)},
            {"company_id": "HDFCBANK", "period": "FY26", "period_type": "annual", "period_end": date(2026, 3, 31), "period_months": 12, "basis": "standalone", "statement": "pl", "line_item": "provisions_and_contingencies", "value": 15000.0, "unit": "inr_crore", "available_from": date(2026, 4, 20)},
            {"company_id": "HDFCBANK", "period": "FY26", "period_type": "annual", "period_end": date(2026, 3, 31), "period_months": 12, "basis": "standalone", "statement": "bs", "line_item": "advances", "value": 2500000.0, "unit": "inr_crore", "available_from": date(2026, 4, 20)},
            {"company_id": "HDFCBANK", "period": "FY26", "period_type": "annual", "period_end": date(2026, 3, 31), "period_months": 12, "basis": "standalone", "statement": "bs", "line_item": "total_assets", "value": 3600000.0, "unit": "inr_crore", "available_from": date(2026, 4, 20)},
        ],
        market_data={},
        shareholding_data={},
        concept_passages=[],
    )
    bmap = {f.metric: f.value for f in out_bank.facts}
    assert bmap["credit_cost_bps"] == 60.0
    assert bmap["ppop_roa_pct"] == 2.64


def test_h1_h2_c6_gemini_retry_checkpoint_types_and_hardened_verifier() -> None:
    """CRITICAL-6, HIGH-1, HIGH-2: Msgpack types, Gemini APIError retries, Causal NLI, QuotedFigure, operational ints."""
    # CRITICAL-6: SavedReportPayload & SectionOutput registered in msgpack allowlist
    registered_names = {cls_name for _, cls_name in ALLOWED_CHECKPOINT_TYPES}
    assert {"SavedReportPayload", "SectionOutput"} <= registered_names

    # HIGH-1: Fake Gemini SDK `ClientError` (code=429) & `ServerError` (code=503) trigger retries
    class ClientError(Exception):
        code = 429

    class ServerError(Exception):
        code = 503

    assert should_retry_intake_error(ClientError("RESOURCE_EXHAUSTED")) is True
    assert should_retry_intake_error(ServerError("Service Unavailable")) is True

    # HIGH-2: Bare operational integer caught
    assert find_bare_financial_quantities("Management opened 185 stores with headcount of 317000.") != []

    # HIGH-2: Causal NLI rejects fabricated operational rationale even if an unrelated alias is appended
    empty_comp = ComputeOutput(grounding_state="grounded")
    errs = check_causal_entailment(
        "Margins expanded because of unprecedented European satellite licensing subsidies ({{f:1}}).",
        passages=[],
        compute=empty_comp,
        company_ids=["TCS"],
    )
    assert errs != []

    # HIGH-2: QuotedFigure enforces doc_id, PIT published_on, entity, and auto-badges concepts chunks
    varsity_p = ConceptPassage(
        chunk_id="v_ch1",
        doc_id="varsity:fa:ch1",
        collection="concepts",
        source_name="zerodha_varsity",
        doc_type="varsity_chapter",
        chunk_type="child",
        text="Suppose Amar Raja Batteries had ROE of 24.5% in FY15.",
        expanded_text="Suppose Amar Raja Batteries had ROE of 24.5% in FY15.",
    )
    bad_doc_q = QuotedFigure(
        value_text="24.5%",
        chunk_id="v_ch1",
        doc_id="wrong:doc",
        source_type="varsity",
        page_or_chapter="Ch. 1",
        about_entity="TCS",
        about_metric="roe",
        about_period="FY26",
        is_historical_teaching_example=False,
    )
    v_ok, v_fail = verify_quoted_figures([bad_doc_q], {"v_ch1": varsity_p}, as_of=date(2026, 11, 28))
    assert v_ok == [] and any("doc_id mismatch" in r for r in v_fail)

    concept_q = QuotedFigure(
        value_text="24.5%",
        chunk_id="v_ch1",
        doc_id="varsity:fa:ch1",
        source_type="varsity",
        page_or_chapter="Ch. 1",
        about_entity="Amar Raja",
        about_metric="roe",
        about_period="FY15",
        is_historical_teaching_example=False,
    )
    v_ok2, v_fail2 = verify_quoted_figures([concept_q], {"v_ch1": varsity_p}, as_of=date(2026, 11, 28))
    assert v_fail2 == [] and len(v_ok2) == 1 and v_ok2[0].is_historical_teaching_example is True


def test_h6_dividends_singular_re_combined_subjects_and_rebrand_bhavcopy_crosswalk() -> None:
    """HIGH-6: Singular `Re 1` dividends, combined Interim+Special sum, Bonus+Dividend multi-action, and ZOMATO->ETERNAL crosswalk."""
    # Singular "Re 1"
    re1 = parse_nse_corporate_action_rows(
        {"symbol": "ITC", "exDate": "10-Jun-2025", "subject": "Final Dividend - Re 1 Per Share"}
    )
    assert len(re1) == 1 and re1[0].cash_dividend_inr == Decimal(1)

    # Combined Interim + Special in single subject
    combo_div = parse_nse_corporate_action_rows(
        {
            "symbol": "TCS",
            "exDate": "17-Jan-2025",
            "subject": "Interim Dividend - Rs 10 Per Share Special Dividend - Rs 66 Per Share",
        }
    )
    assert len(combo_div) == 1 and combo_div[0].cash_dividend_inr == Decimal(76)

    # Separate rows sharing same ex_date summed cleanly by apply_corporate_action_overrides
    sep1 = parse_nse_corporate_action_rows(
        {"symbol": "TCS", "exDate": "17-Jan-2025", "subject": "Interim Dividend - Rs 10 Per Share"}
    )
    sep2 = parse_nse_corporate_action_rows(
        {"symbol": "TCS", "exDate": "17-Jan-2025", "subject": "Special Dividend - Rs 66 Per Share"}
    )
    merged = apply_corporate_action_overrides(sep1 + sep2, allowed_symbols={"TCS"})
    tcs_div = next(a for a in merged if a.company_id == "TCS" and a.action_type == "dividend")
    assert tcs_div.cash_dividend_inr == Decimal(76)

    # Bonus + Dividend co-announced -> emits BOTH actions
    both = parse_nse_corporate_action_rows(
        {"symbol": "INFY", "exDate": "04-Sep-2018", "subject": "Bonus 1:1 And Dividend Rs 5 Per Share"}
    )
    assert {a.action_type for a in both} == {"bonus", "dividend"}

    # Pre-rebrand Bhavcopy symbols (`ZOMATO -> ETERNAL`, `TATAMOTORS -> TMPV`) mapped via crosswalk
    bhav = (
        "TckrSymb,SctySrs,TradDt,OpnPric,HghPric,LwPric,ClsPric,TtlTradgVol,TtlTrfVal\n"
        "ZOMATO,EQ,2024-11-15,260,268,255,265,1000000,265000000\n"
        "TATAMOTORS,EQ,2024-11-15,780,795,775,790,2000000,1580000000\n"
    )
    px = parse_nse_bhavcopy_csv(
        bhav,
        allowed_symbols={"ETERNAL", "TMPV"},
        symbol_crosswalk={"ZOMATO": "ETERNAL", "TATAMOTORS": "TMPV"},
    )
    assert {r.company_id for r in px} == {"ETERNAL", "TMPV"}


@pytest.mark.asyncio
async def test_h8_m1_l1_news_cache_isolation_research_tools_compaction_mcp_and_api_fail_closed() -> None:
    """HIGH-8, MEDIUM-1, LOW-1: News excluded from shared Fact Sheet, get_peers/calculator/percentiles, checkpoint compaction, MCP, API 503."""
    # HIGH-8: Untrusted news excluded from shared cached Fact Sheet
    tcs = CompanyInfo(
        company_id="TCS",
        name="TCS Ltd.",
        nse_symbol="TCS",
        sector="Information Technology",
        industry="IT Services",
        company_type="non_financial",
        taxonomy_type="c_and_i_indas",
        analysis_archetype="core_compounder",
        default_basis="consolidated",
    )
    news_p = ConceptPassage(
        chunk_id="news_1",
        doc_id="news:1",
        collection="news",
        source_name="external_news",
        doc_type="news_article",
        chunk_type="child",
        trust_tier="untrusted_news",
        text="SENSITIVE_NEWS_INJECTION_PAYLOAD",
        expanded_text="SENSITIVE_NEWS_INJECTION_PAYLOAD",
    )
    _, shared_sheet = build_canonical_fact_sheet(
        company=tcs,
        basis="consolidated",
        as_of=date(2026, 11, 28),
        data_version="v2.6.5",
        compute=ComputeOutput(grounding_state="grounded"),
        evidence={"passages": [news_p], "has_ar_pdf": False, "has_cc_pdf": False},
    )
    assert "SENSITIVE_NEWS_INJECTION_PAYLOAD" not in shared_sheet

    # CRITICAL-1 & MEDIUM-1: `research_tools` get_peers + calculator alias registration + 3-tuple percentiles
    repo = _EvalFixtureRepo()
    cos, _ = await repo.resolve_company_mentions(["TCS"])
    sandbox = ResearchEvidenceSandbox(
        resolved=ResolvedTurn(
            standalone_query="Peers and CAGR",
            intent="multi_part",
            company_ids=["TCS"],
            companies={"TCS": cos[0]},
        ),
        as_of=date(2026, 11, 28),
    )
    sandbox.universe_percentiles[("TCS", "roe", "FY26")] = 92.5
    tools = {t.name: t for t in build_research_tools(repo=repo, sandbox=sandbox, allow_live_llm=False)}
    peer_env = json.loads(await tools["get_peers"].ainvoke({"company_id": "TCS"}))
    assert peer_env["status"] == "ok" and "INFY" in peer_env["structured_payload"]["peer_ids"]
    await tools["calculator"].ainvoke(
        {"op": "cagr", "params": {"start_value": 100, "end_value": 161.051, "years": 5, "company_id": "TCS"}}
    )
    ev = sandbox.to_turn_evidence()
    assert ev["universe_percentiles"][0]["period"] == "FY26"
    assert len(ev["calculator_facts"]) == 1

    # HIGH-8: `turn_evidence` evicted & `messages` pruned via RemoveMessage at >= 10 messages
    g = build_phase1_graph(
        repo=repo,
        intake_runnable=RunnableLambda(
            lambda _: RawIntakeResult(
                standalone_query="TCS ROE",
                intent="metric",
                raw_company_mentions=["TCS"],
                raw_metrics=["roe"],
            )
        ),
        answer_runnable=RunnableLambda(_safe_eval_answer),
        checkpointer=InMemorySaver(),
    )
    seed_msgs = [
        HumanMessage(content=f"q{i}", id=f"h-{i}") if i % 2 == 0 else AIMessage(content=f"a{i}", id=f"a-{i}")
        for i in range(10)
    ]
    out = await g.ainvoke(
        {"user_query": "TCS ROE", "as_of_date": date(2026, 11, 28), "messages": seed_msgs},
        config={"configurable": {"thread_id": "t-compact"}},
    )
    # Bulky turn_evidence keys (`market_data`, `rpt_rows`, `expanded_text`) compacted & messages pruned
    assert set(out["turn_evidence"].keys()) == {"concepts", "chart_specs", "events", "financial_rows"}
    assert all("expanded_text" not in c for c in out["turn_evidence"]["concepts"])
    assert len(out["messages"]) <= 7  # Pruned old messages keeping last 6 + new AI reply

    # LOW-1: MCP case-insensitive `bearer` scheme & `get_peers` list contract
    code, err = validate_mcp_http_headers(
        {"Host": "127.0.0.1:8765", "Authorization": "bearer secret-tok"},
        expected_bearer_token="secret-tok",
    )
    assert code == 200 and err is None
    mcp = McpServerEngine(repo)
    mcp_peers = await mcp.call_tool("get_peers", {"company_id": "TCS"})
    assert len(mcp_peers["peers"]) == 1 and mcp_peers["peers"][0]["company_id"] == "INFY"

    # CRITICAL-6: FastAPI fails closed (503) on stateful chat when checkpointer is unavailable
    app_no_cp = create_app(
        repo=repo,
        checkpointer=None,
        frontend_dist=None,
        graph_kwargs={
            "intake_runnable": RunnableLambda(
                lambda _: RawIntakeResult(standalone_query="TCS ROE", intent="metric", raw_company_mentions=["TCS"])
            ),
            "answer_runnable": RunnableLambda(_safe_eval_answer),
            "report_section_runnable": RunnableLambda(_safe_eval_report_section),
            "report_exec_summary_runnable": RunnableLambda(_safe_eval_exec_summary),
            "report_cache_manager": _EvalExplicitCacheManager(),
        },
    )
    with TestClient(app_no_cp) as client:
        # Force checkpointer=None in case local `.env` had DATABASE_URL configured
        app_no_cp.state.checkpointer = None
        res_fail = client.post("/api/chat", json={"query": "TCS ROE", "stateless": False})
        assert res_fail.status_code == 503
        res_ok = client.post("/api/chat", json={"query": "TCS ROE", "stateless": True})
        assert res_ok.status_code == 200

    # Migration 005 DDL checks
    ddl5 = Path("db/migrations/005_audit_v2_remediation.sql").read_text(encoding="utf-8")
    for token in (
        "ARRAY_AGG(f.period ORDER BY f.period_end DESC",
        "idx_rpt_company_period_doc",
        "company_operational_kpis",
        "usd_inr",
        "brent_usd",
        "rbi_repo_pct",
    ):
        assert token in ddl5


@pytest.mark.asyncio
async def test_reliance_report_quality_and_verifier_regressions() -> None:
    """Regression guards for Reliance live report audit fixes:
    1. `get_company_coverage` never references nonexistent `documents.is_quarantined`.
    2. `verify_citations` accepts retrieved `chunk_id`s (e.g., `fa_lecture06_06`) while rejecting unretrieved ones.
    3. Directional sign check handles participle verbs (`expanding`, `rising`, `declining`) cleanly.
    4. Compute stage emits macro transmission anchors + conglomerate segment ROA/EBIT-share/capital-drag attribution.
    5. Report DAG injects `[Unaudited External News]` into Section 9 (`recent_events_news`), surfaces the
       3x3 Reverse-DCF sensitivity matrix & FY segment ROA in Section 6, and round-robins Executive Summary fallback.
    """
    from fa_rag.domain.models import DeltaSpec, ReportSectionDraft
    from fa_rag.domain.verifier import check_delta_direction_in_sentence, verify_citations
    from fa_rag.graph.report_dag import build_section_markdown_tables, execute_report_dag

    # 1. `get_company_coverage` SQL schema hygiene
    cov_src = inspect.getsource(DomainRepository.get_company_coverage)
    assert "is_quarantined" not in cov_src

    # 2. `verify_citations` accepts `chunk_id`
    lec_passage = ConceptPassage(
        chunk_id="fa_lecture06_06",
        doc_id="custom_lecture:lecture_06",
        collection="concepts",
        source_name="custom_lecture",
        doc_type="lecture_text",
        chunk_type="child",
        chapter_no=6,
        title="Lecture 6: Cash Flows",
        text="Free cash flow equals CFO minus capex.",
        expanded_text="Free cash flow equals CFO minus capex.",
    )
    var_passage = ConceptPassage(
        chunk_id="varsity:fundamental-analysis:15:equity-research-part-2:child:4:e34855fabea517bb",
        doc_id="varsity:fundamental-analysis:15:equity-research-part-2",
        collection="concepts",
        source_name="zerodha_varsity",
        doc_type="varsity_chapter",
        chunk_type="child",
        chapter_no=15,
        title="Equity Research (Part 2)",
        text="Cash flow validation.",
        expanded_text="Cash flow validation.",
    )
    ok_cits, bad_cits = verify_citations(
        [
            "fa_lecture06_06",
            "varsity:fundamental-analysis:15:equity-research-part-2:child:4:e34855fabea517bb",
            "fa_lecture99_99",
        ],
        compute=ComputeOutput(grounding_state="grounded"),
        passages=[lec_passage, var_passage],
    )
    assert "fa_lecture06_06" in ok_cits
    assert "varsity:fundamental-analysis:15:equity-research-part-2:child:4:e34855fabea517bb" in ok_cits
    assert any("fa_lecture99_99" in err for err in bad_cits)

    # 3. Directional sign participle handling (no false positive on mixed clause; still catches true flip)
    d_up = DeltaSpec(
        alias="{{d:1}}",
        label="RELIANCE fcf: FY25 -> FY26 (annual_yoy)",
        from_key="k0",
        to_key="k1",
        abs_delta=30461.0,
        pct_delta=78.64,
        unit="inr_crore",
        direction="up",
        formatted="+₹30,461.00 Cr (+78.64%)",
        comparison_basis="annual_yoy",
    )
    d_down = DeltaSpec(
        alias="{{d:2}}",
        label="RELIANCE capex_to_depreciation: FY25 -> FY26 (annual_yoy)",
        from_key="k2",
        to_key="k3",
        abs_delta=-0.50,
        pct_delta=-19.01,
        unit="ratio",
        direction="down",
        formatted="-0.50x (-19.01%)",
        comparison_basis="annual_yoy",
    )
    mixed_ok = check_delta_direction_in_sentence(
        "Capex intensity declined {{d:2}}, supporting FCF expanding {{d:1}} YoY.",
        {"{{d:1}}": d_up, "{{d:2}}": d_down},
    )
    assert mixed_ok == []
    before_clause_ok = check_delta_direction_in_sentence(
        "Other income was up {{d:1}} in FY26, before declining {{d:2}} in H1FY27.",
        {"{{d:1}}": d_up, "{{d:2}}": d_down},
    )
    assert before_clause_ok == []
    true_flip = check_delta_direction_in_sentence(
        "FCF was down {{d:1}} YoY.",
        {"{{d:1}}": d_up},
    )
    assert len(true_flip) == 1

    # 4. Macro anchors + conglomerate segment capital-drag attribution in `run_compute_stage`
    ril = CompanyInfo(
        company_id="RELIANCE",
        name="Reliance Industries Limited",
        nse_symbol="RELIANCE",
        sector="Oil Gas & Consumable Fuels",
        industry="Integrated Conglomerate",
        company_type="non_financial",
        taxonomy_type="c_and_i_indas",
        analysis_archetype="conglomerate_sotp",
        default_basis="consolidated",
        has_listed_subsidiaries=True,
        has_nbfc_subsidiary=False,
    )
    resolved_ril = ResolvedTurn(
        standalone_query="Should I buy Reliance share now?",
        intent="report",
        company_ids=["RELIANCE"],
        companies={"RELIANCE": ril},
        basis_by_company={"RELIANCE": "consolidated"},
    )
    fin_rows = [
        {"company_id": "RELIANCE", "period": "FY26", "period_type": "annual", "period_end": date(2026, 3, 31), "period_months": 12, "basis": "consolidated", "statement": "pl", "line_item": "revenue_from_ops", "value": 1075675.0, "unit": "inr_crore", "available_from": date(2026, 4, 27), "source_doc_id": "xbrl:fy26"},
        {"company_id": "RELIANCE", "period": "FY26", "period_type": "annual", "period_end": date(2026, 3, 31), "period_months": 12, "basis": "consolidated", "statement": "pl", "line_item": "reported_ebitda", "value": 178942.0, "unit": "inr_crore", "available_from": date(2026, 4, 27), "source_doc_id": "xbrl:fy26"},
        {"company_id": "RELIANCE", "period": "FY26", "period_type": "annual", "period_end": date(2026, 3, 31), "period_months": 12, "basis": "consolidated", "statement": "pl", "line_item": "operating_ebit", "value": 121261.0, "unit": "inr_crore", "available_from": date(2026, 4, 27), "source_doc_id": "xbrl:fy26"},
        {"company_id": "RELIANCE", "period": "FY26", "period_type": "annual", "period_end": date(2026, 3, 31), "period_months": 12, "basis": "consolidated", "statement": "pl", "line_item": "attributable_pat", "value": 80775.0, "unit": "inr_crore", "available_from": date(2026, 4, 27), "source_doc_id": "xbrl:fy26"},
        {"company_id": "RELIANCE", "period": "FY26", "period_type": "annual", "period_end": date(2026, 3, 31), "period_months": 12, "basis": "consolidated", "statement": "cf", "line_item": "cfo", "value": 192113.0, "unit": "inr_crore", "available_from": date(2026, 4, 27), "source_doc_id": "xbrl:fy26"},
        {"company_id": "RELIANCE", "period": "FY26", "period_type": "annual", "period_end": date(2026, 3, 31), "period_months": 12, "basis": "consolidated", "statement": "cf", "line_item": "capex", "value": -122916.0, "unit": "inr_crore", "available_from": date(2026, 4, 27), "source_doc_id": "xbrl:fy26"},
        {"company_id": "RELIANCE", "period": "FY26", "period_type": "annual", "period_end": date(2026, 3, 31), "period_months": 12, "basis": "consolidated", "statement": "bs", "line_item": "total_debt_incl_leases", "value": 398000.0, "unit": "inr_crore", "available_from": date(2026, 4, 27), "source_doc_id": "xbrl:fy26"},
        {"company_id": "RELIANCE", "period": "FY26", "period_type": "annual", "period_end": date(2026, 3, 31), "period_months": 12, "basis": "consolidated", "statement": "bs", "line_item": "attributable_net_worth", "value": 900000.0, "unit": "inr_crore", "available_from": date(2026, 4, 27), "source_doc_id": "xbrl:fy26"},
    ]
    segs = [
        {"company_id": "RELIANCE", "period": "FY26", "period_type": "annual", "segment_name": "Oil to Chemicals (O2C)", "revenue_inr_crore": 662401.0, "ebit_inr_crore": 50758.0, "assets_inr_crore": 518432.0},
        {"company_id": "RELIANCE", "period": "FY26", "period_type": "annual", "segment_name": "Digital Services", "revenue_inr_crore": 176164.0, "ebit_inr_crore": 48211.0, "assets_inr_crore": 633700.0},
        {"company_id": "RELIANCE", "period": "FY26", "period_type": "annual", "segment_name": "Others", "revenue_inr_crore": 80522.0, "ebit_inr_crore": 3448.0, "assets_inr_crore": 391869.0},
        {"company_id": "RELIANCE", "period": "FY25", "period_type": "annual", "segment_name": "Digital Services", "revenue_inr_crore": 154119.0, "ebit_inr_crore": 39717.0, "assets_inr_crore": 598015.0},
    ]
    comp = run_compute_stage(
        lane="report",
        resolved=resolved_ril,
        as_of=date(2026, 12, 13),
        data_version="v2.6-test",
        turn_no=1,
        financial_rows=fin_rows,
        market_data={"RELIANCE": {"adj_close": 1284.70, "adjusted_shares_crore": 1353.25, "trade_date": date(2026, 12, 11)}},
        shareholding_data={},
        concept_passages=[],
        macro_anchor={"anchor_date": date(2026, 3, 31), "gsec_10y_pct": 6.45, "india_erp_pct": 6.40, "usd_inr": 86.20, "brent_usd": 71.50, "rbi_repo_pct": 5.75},
        segments=segs,
    )
    metric_names = {f.metric for f in comp.facts}
    assert {"macro_gsec_10y_pct", "macro_rbi_repo_pct", "macro_usd_inr", "macro_brent_usd"} <= metric_names
    assert "segment_digital_services_ebit_to_assets_pct" in metric_names
    assert "segment_others_ebit_to_assets_pct" in metric_names
    assert any("segment_digital_services_ebit: FY25 -> FY26" in d.label for d in comp.deltas)
    assert any("Conglomerate Capital-Drag Attribution" in w for w in comp.methodology_warnings)

    # 5. Section 6 surfaces 3x3 Reverse-DCF matrix & FY segment ROA; Section 9 renders `[Unaudited External News]`
    news_p = ConceptPassage(
        chunk_id="news:RELIANCE:2026-12-11:1",
        doc_id="news:RELIANCE:2026-12-11:1",
        collection="news",
        source_name="external_news",
        doc_type="news_article",
        chunk_type="child",
        trust_tier="untrusted_news",
        title="[Unaudited External News] Reliance settles KG-D6 gas dispute for ₹16,371 crore",
        published_on=date(2026, 12, 11),
        text="Reliance settles KG-D6 gas dispute for ₹16,371 crore.",
        expanded_text="Reliance settles KG-D6 gas dispute for ₹16,371 crore.",
    )
    ev_stub = {"segments": segs, "entity_holdings": [], "passages": [news_p], "events": [], "recent_corporate_actions": []}
    val_tables = build_section_markdown_tables(
        section_id="valuation", company=ril, compute=comp, evidence=ev_stub, as_of=date(2026, 12, 13)
    )
    assert any("Reverse-DCF Implied 10Y FCFF CAGR" in t for t in val_tables)
    assert any("Share of Assets" in t and "EBIT / Assets" in t for t in val_tables)

    news_tables = build_section_markdown_tables(
        section_id="recent_events_news", company=ril, compute=comp, evidence=ev_stub, as_of=date(2026, 12, 13)
    )
    assert any("KG-D6 gas dispute" in t and "[Unaudited External News]" in t for t in news_tables)

    # Verify Section 9 prompt actually receives `[Unaudited External News]` while Exec Summary fallback round-robins
    seen_prompts: dict[str, str] = {}

    def _capture_section(msgs: list[object]) -> ReportSectionDraft:
        txt = str(getattr(msgs[-1], "content", "")) if msgs else ""
        for sid in (
            "snapshot_macro",
            "quality_moat",
            "financial_trends_capital_allocation",
            "earnings_quality_balance_sheet",
            "valuation",
            "peer_comparison",
            "forensics_red_flags",
            "recent_events_news",
            "varsity_lecture_concepts",
        ):
            if f"(`{sid}`)" in txt:
                seen_prompts[sid] = txt
                return ReportSectionDraft(
                    stance="watch",
                    risks_and_bear_points=[f"Risk from {sid} section."],
                    bull_and_strength_points=[f"Strength from {sid} section."],
                    sentences=[f"Analysis for {sid}."],
                )
        return ReportSectionDraft(stance="neutral", sentences=["Generic."])

    def _fail_exec(_: object) -> object:
        raise TimeoutError("simulated timeout")

    repo = _EvalFixtureRepo()
    cos, _ = await repo.resolve_company_mentions(["TCS"])
    tcs_resolved = ResolvedTurn(
        standalone_query="Should I buy TCS now?",
        intent="report",
        company_ids=["TCS"],
        companies={"TCS": cos[0]},
        basis_by_company={"TCS": "consolidated"},
    )
    dag_out = await execute_report_dag(
        repo=repo,
        resolved=tcs_resolved,
        as_of=date(2026, 11, 28),
        data_version="v2.6-test",
        turn_no=1,
        cache_manager=_EvalExplicitCacheManager(),
        report_section_runnable=RunnableLambda(_capture_section),
        report_exec_summary_runnable=RunnableLambda(_fail_exec),
        news_provider=lambda cid, q, days, as_of: [
            {
                "title": "TCS wins multi-year cloud transformation deal",
                "url": "https://www.livemint.com/companies/tcs-cloud-deal",
                "published_on": "2026-11-25",
                "snippet": "TCS announced a multi-year cloud deal.",
                "source": "Livemint",
            }
        ],
    )
    assert "SECTION-SCOPED UNAUDITED EXTERNAL NEWS (SECTION 9 ONLY)" in seen_prompts["recent_events_news"]
    assert "SECTION-SCOPED UNAUDITED EXTERNAL NEWS" not in seen_prompts["valuation"]
    exec_sec = dag_out["saved_report"].sections[0]
    # Round-robin fallback must span multiple sections (e.g. valuation + financial_trends), NOT just snapshot_macro
    assert any("valuation" in b for b in exec_sec.bear_points)
    assert any("financial_trends_capital_allocation" in b for b in exec_sec.bear_points)

    # 6. Stance consistency check must use latest period per metric (stale FY21 tag must NOT trigger `risk`)
    from fa_rag.domain.models import ComputeFact, SectionOutput
    from fa_rag.graph.report_dag import enforce_section_stance_consistency

    stale_ic_compute = ComputeOutput(
        grounding_state="grounded",
        facts=[
            ComputeFact(
                alias="{{c:1}}",
                canonical_key="RELIANCE:interest_coverage:H1FY27:consolidated",
                source="calc",
                company_id="RELIANCE",
                metric="interest_coverage",
                period="H1FY27",
                basis="consolidated",
                value=4.38,
                unit="ratio",
                formatted="4.38x",
                status="computed",
                status_tag="comfortable_interest_buffer",
            ),
            ComputeFact(
                alias="{{c:2}}",
                canonical_key="RELIANCE:interest_coverage:FY21:consolidated",
                source="calc",
                company_id="RELIANCE",
                metric="interest_coverage",
                period="FY21",
                basis="consolidated",
                value=2.56,
                unit="ratio",
                formatted="2.56x",
                status="computed",
                status_tag="below_lender_coverage_floor",
            ),
        ],
    )
    sec5 = SectionOutput(
        section_no=5,
        section_id="earnings_quality_balance_sheet",
        title="5. Earnings Quality & Balance Sheet Health (Q)",
        stance="strength",
        rendered_markdown="### 5. Earnings Quality\n*Section Stance: `strength`*",
    )
    checked_secs, notes = enforce_section_stance_consistency([sec5], compute=stale_ic_compute, company=ril)
    assert checked_secs[0].stance == "strength"
    assert notes == []
