"""
Phase 4 Comprehensive Test Suite (Zero-Cost Deterministic CI).

Covers all Spec v2.6 §6.4, §9.1, §9.3, and §9.4 Phase 4 Deliverables & Exit Gates:
1. Gemini Explicit Context Cache lifecycle (`system_instruction` inside cache config,
   single-`HumanMessage` section fan-out, >= 90% cache hit rate, `finally:` cache deletion,
   and `Executive Summary` synthesized LAST from completed `SectionOutput` structs).
2. Chaos Resilience: Single-section Report DAG timeout -> verified code-rendered SQL table
   fallback while preserving all other 9 sections and guaranteed `finally:` cache cleanup.
3. Qualitative S0 Gating on Non-PDF Tickers: Section 3 (`Quality & Moat`) abstains cleanly
   without LLM pretraining fabrication when `annual_report_pdf` & `concall_pdf` are unavailable.
4. Deterministic Stance Consistency Check: Downgrades contradictory `stance="strength"`
   on forensic/solvency red-flag sections to `stance="risk"` before Executive Summary synthesis.
5. Phase 4 Compute Math: `rnoa` negative-NOA guard, `roiic_3y`, 5Y Cash-Flow Capital Allocation
   Waterfall, split-adjusted `share_count_cagr_5y_pct`, Peer medians, and Aggregate Sector P/E
   `N/M` negative-PAT rule.
6. Offline Eval Scorers & Automated Telemetry Alerts: FinGround 6+1 Atomic Claim Audit,
   FinResearchBench Logic-Tree Scorer across C&I/Bank/NBFC/Insurer/Holdco/Cyclical/PSU reports,
   HAL 3x Outcome Consistency (`OUTC`), and all 5 `query_traces` alert thresholds.
"""

from __future__ import annotations

from datetime import date
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableLambda
from langgraph.checkpoint.memory import InMemorySaver

from fa_rag.domain.compute import run_compute_stage
from fa_rag.domain.models import (
    CompanyInfo,
    RawIntakeResult,
    ReportSectionDraft,
    ResolvedTurn,
)
from fa_rag.evals import (
    _EvalExplicitCacheManager,
    _EvalFixtureRepo,
    _safe_eval_answer,
    _safe_eval_exec_summary,
    _safe_eval_report_section,
    evaluate_hal_outcome_consistency,
    evaluate_query_trace_alerts,
    run_golden_eval_suite,
    score_finground_atomic_claims,
    score_finresearchbench_report,
)
from fa_rag.graph.workflow import build_phase1_graph


@pytest.mark.asyncio
async def test_phase4_explicit_cache_lifecycle_hit_rate_and_exec_summary_last() -> None:
    repo = _EvalFixtureRepo()
    cache_mgr = _EvalExplicitCacheManager(cache_tokens=7200)
    call_order: list[str] = []
    captured_msg_batches: list[list[Any]] = []

    def _section_fn(msgs: list[Any]) -> dict[str, Any]:
        captured_msg_batches.append(msgs)
        prompt = str(msgs[-1].content)
        call_order.append("section:" + prompt.splitlines()[0])
        return _safe_eval_report_section(msgs)

    def _exec_fn(msgs: list[Any]) -> dict[str, Any]:
        captured_msg_batches.append(msgs)
        prompt = str(msgs[-1].content)
        assert "### COMPLETED SECTION STANCES (2..10)" in prompt
        call_order.append("executive_summary")
        return _safe_eval_exec_summary(msgs)

    graph = build_phase1_graph(
        repo=repo,
        intake_runnable=RunnableLambda(
            lambda _: RawIntakeResult(
                standalone_query="Analyze TCS full QGLP report",
                intent="report",
                raw_company_mentions=["TCS"],
                needs_live_price=True,
            )
        ),
        answer_runnable=RunnableLambda(_safe_eval_answer),
        report_section_runnable=RunnableLambda(_section_fn),
        report_exec_summary_runnable=RunnableLambda(_exec_fn),
        report_cache_manager=cache_mgr,
        checkpointer=InMemorySaver(),
    )

    out = await graph.ainvoke(
        {"user_query": "Analyze TCS full QGLP report", "as_of_date": date(2026, 11, 28)},
        config={"configurable": {"thread_id": "t-p4-cache"}, "recursion_limit": 25},
    )

    saved = out["saved_report"]
    assert saved is not None
    assert len(saved.sections) == 10
    assert [s.section_no for s in saved.sections] == list(range(1, 11))

    # Executive Summary MUST execute last (after all 9 body sections 2..10 finished)
    assert len(call_order) == 10
    assert call_order[-1] == "executive_summary"

    # When `cached_content` is active, per-call requests MUST send ONLY `[HumanMessage]`
    # because `system_instruction` and the Canonical Fact Sheet live inside `CachedContent`.
    assert "MANDATORY OUTPUT & VERIFIER RULES" in cache_mgr.last_system_instruction
    assert "SHARED CANONICAL FACT SHEET" in cache_mgr.last_shared_context
    assert all(
        len(batch) == 1 and isinstance(batch[0], HumanMessage)
        for batch in captured_msg_batches
    )

    # Explicit Cache hit rate >= 90% exit gate + guaranteed `finally:` deletion
    assert saved.explicit_cache_used is True
    assert saved.explicit_cache_hit_rate == 1.0
    assert len(cache_mgr.created_caches) == 1
    assert cache_mgr.deleted_caches == cache_mgr.created_caches
    assert saved.report_id in repo.saved_reports

    # Telemetry trace recorded cache_write_tokens & cache_read_tokens
    assert len(repo.traces) == 1
    assert repo.traces[0]["lane"] == "report"
    assert repo.traces[0]["cache_write_tokens"] == 7200
    assert repo.traces[0]["cache_read_tokens"] == 6400 * 10

    rubric = score_finresearchbench_report(
        saved,
        compute=out["compute_output"],
        has_pdf_coverage=True,
        require_explicit_cache=True,
    )
    assert rubric["passed"] is True, rubric["failures"]


@pytest.mark.asyncio
async def test_phase4_single_section_timeout_degrades_to_sql_table_and_deletes_cache() -> None:
    repo = _EvalFixtureRepo()
    cache_mgr = _EvalExplicitCacheManager()

    def _flaky_section_fn(msgs: list[Any]) -> dict[str, Any]:
        prompt = str(msgs[-1].content)
        if "(`valuation`)" in prompt:
            raise TimeoutError("Simulated Gemini section deadline exceeded on valuation")
        return _safe_eval_report_section(msgs)

    graph = build_phase1_graph(
        repo=repo,
        intake_runnable=RunnableLambda(
            lambda _: RawIntakeResult(
                standalone_query="Analyze TCS full QGLP report",
                intent="report",
                raw_company_mentions=["TCS"],
                needs_live_price=True,
            )
        ),
        answer_runnable=RunnableLambda(_safe_eval_answer),
        report_section_runnable=RunnableLambda(_flaky_section_fn),
        report_exec_summary_runnable=RunnableLambda(_safe_eval_exec_summary),
        report_cache_manager=cache_mgr,
        checkpointer=InMemorySaver(),
    )

    out = await graph.ainvoke(
        {"user_query": "Analyze TCS full QGLP report", "as_of_date": date(2026, 11, 28)},
        config={"configurable": {"thread_id": "t-p4-timeout"}, "recursion_limit": 25},
    )

    saved = out["saved_report"]
    assert saved is not None
    assert out["deadline_hit"] is True
    assert out["error_code"] == "report_section_fallback"
    # Cache MUST still be deleted inside `finally:` despite section TimeoutError!
    assert cache_mgr.deleted_caches == cache_mgr.created_caches

    val_sec = next(s for s in saved.sections if s.section_id == "valuation")
    assert val_sec.degraded_sql_fallback is True
    assert "Verified Direct SQL Output" in val_sec.rendered_markdown
    assert "| Period | Basis | Metric |" in val_sec.rendered_markdown

    other_degraded = [
        s.section_id for s in saved.sections if s.section_id != "valuation" and s.degraded_sql_fallback
    ]
    assert other_degraded == []


@pytest.mark.asyncio
async def test_phase4_non_pdf_ticker_s0_gates_section3_and_stance_consistency_override() -> None:
    class _HighPledgeNonPdfRepo(_EvalFixtureRepo):
        async def get_latest_shareholding(
            self, company_ids: list[str], *, as_of: date
        ) -> dict[str, dict[str, Any]]:
            return {
                cid: {
                    "quarter": "Q2FY27",
                    "promoter_pct": 51.1,
                    "pledged_pct": 42.5,  # -> high_promoter_pledge_red_flag
                    "fii_pct": 18.0,
                    "dii_pct": 22.0,
                    "available_from": date(2026, 10, 20),
                }
                for cid in company_ids
            }

        async def get_shareholding_history(
            self, company_ids: list[str], *, as_of: date, limit_quarters: int = 13
        ) -> dict[str, list[dict[str, Any]]]:
            return {
                cid: [
                    {"quarter": "Q2FY27", "pledged_pct": 42.5},
                    {"quarter": "Q2FY24", "pledged_pct": 12.0},  # +30.5pp -> rising_promoter_pledge_red_flag
                ]
                for cid in company_ids
            }

    repo = _HighPledgeNonPdfRepo()
    cache_mgr = _EvalExplicitCacheManager()
    invoked_sections: list[str] = []

    def _optimistic_section_fn(msgs: list[Any]) -> dict[str, Any]:
        prompt = str(msgs[-1].content)
        invoked_sections.append(prompt.splitlines()[0])
        # Deliberately return `stance="strength"` even on `forensics_red_flags` to test deterministic override!
        draft = ReportSectionDraft(
            stance="strength",
            risks_and_bear_points=["Governance and pledge metrics require monitoring."],
            bull_and_strength_points=["Regulated utility generation base remains operational."],
            sentences=["Audited figures are summarized in the section table below."],
            citations=["NSE Reg-33 XBRL"],
        )
        raw_msg = AIMessage(
            content="",
            usage_metadata={
                "input_tokens": 6500,
                "output_tokens": 100,
                "total_tokens": 6600,
                "input_token_details": {"cache_read": 6400},
            },
        )
        return {"raw": raw_msg, "parsed": draft, "parsing_error": None}

    graph = build_phase1_graph(
        repo=repo,
        intake_runnable=RunnableLambda(
            lambda _: RawIntakeResult(
                standalone_query="Analyze NTPC full QGLP report",
                intent="report",
                raw_company_mentions=["NTPC"],
                needs_live_price=True,
            )
        ),
        answer_runnable=RunnableLambda(_safe_eval_answer),
        report_section_runnable=RunnableLambda(_optimistic_section_fn),
        report_exec_summary_runnable=RunnableLambda(_safe_eval_exec_summary),
        report_cache_manager=cache_mgr,
        checkpointer=InMemorySaver(),
    )

    out = await graph.ainvoke(
        {"user_query": "Analyze NTPC full QGLP report", "as_of_date": date(2026, 11, 28)},
        config={"configurable": {"thread_id": "t-p4-ntpc"}, "recursion_limit": 25},
    )

    saved = out["saved_report"]
    assert saved is not None

    # 1. Non-PDF ticker (`NTPC`) MUST S0-gate Section 3 without calling the section LLM
    assert not any("(`quality_moat`)" in hdr for hdr in invoked_sections)
    moat_sec = next(s for s in saved.sections if s.section_id == "quality_moat")
    assert moat_sec.coverage_gated_s0 is True
    assert moat_sec.stance == "coverage_gated"
    assert saved.qglp_scorecard["longevity"] == "insufficient_data"

    # 2. Deterministic Stance Consistency Check MUST downgrade Section 8 from `strength` -> `risk`
    forensic_sec = next(s for s in saved.sections if s.section_id == "forensics_red_flags")
    assert forensic_sec.stance == "risk"
    assert forensic_sec.stance_adjusted_by_consistency_check is True
    assert any("high_promoter_pledge_red_flag" in n for n in saved.stance_consistency_notes)


def test_phase4_compute_rnoa_guard_roiic_waterfall_shares_cagr_and_sector_pe_nm() -> None:
    fmcg_co = CompanyInfo(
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
    loss_peer = CompanyInfo(
        company_id="LOSSPEER",
        name="Loss Making Peer Ltd.",
        nse_symbol="LOSSPEER",
        sector="Fast Moving Consumer Goods",
        industry="FMCG",
        company_type="non_financial",
        taxonomy_type="c_and_i_indas",
        analysis_archetype="core_compounder",
        default_basis="consolidated",
        status="peer_only",
    )
    resolved = ResolvedTurn(
        standalone_query="Analyze HINDUNILVR report",
        intent="report",
        company_ids=["HINDUNILVR"],
        companies={"HINDUNILVR": fmcg_co},
        basis_by_company={"HINDUNILVR": "consolidated"},
        normalized_metrics=[],
    )

    # Negative-NOA balance sheet: Total Assets = 40,000, Cash = 15,000 -> Op Assets = 25,000;
    # Current Liabilities = 30,000 -> NOA = -5,000 (<= 0 -> must trigger negative-NOA guard!)
    rows: list[dict[str, Any]] = []
    for yr, p_end, rev, ebit, pat, cfo, capex, nw in [
        ("FY26", date(2026, 3, 31), 64000.0, 14500.0, 10800.0, 12000.0, -1800.0, 51000.0),
        ("FY25", date(2025, 3, 31), 61000.0, 13800.0, 10200.0, 11400.0, -1600.0, 49500.0),
        ("FY24", date(2024, 3, 31), 58000.0, 13000.0, 9600.0, 10800.0, -1500.0, 47000.0),
        ("FY23", date(2023, 3, 31), 54000.0, 12100.0, 8900.0, 10100.0, -1400.0, 45000.0),
    ]:
        for stmt, li, val in [
            ("pl", "revenue_from_ops", rev),
            ("pl", "operating_ebit", ebit),
            ("pl", "pbt", ebit),
            ("pl", "tax_expense", ebit * 0.25),
            ("pl", "attributable_pat", pat),
            ("cf", "cfo", cfo),
            ("cf", "capex", capex),
            ("bs", "attributable_net_worth", nw),
            ("bs", "total_debt_incl_leases", 1200.0),
            ("bs", "cash_and_cash_equivalents", 15000.0),
            ("bs", "total_assets", 40000.0),
            ("bs", "current_liabilities", 30000.0),
        ]:
            rows.append(
                {
                    "company_id": "HINDUNILVR",
                    "period": yr,
                    "period_type": "annual",
                    "period_end": p_end,
                    "period_months": 12,
                    "basis": "consolidated",
                    "statement": stmt,
                    "line_item": li,
                    "value": val,
                    "unit": "inr_crore",
                    "accounting_standard": "ind_as",
                    "source_doc_id": f"xbrl:{yr}",
                    "available_from": date(p_end.year, 5, 1),
                }
            )

    # Peer has huge loss (-25,000 Cr PAT) so Aggregate Sector PAT = 10,800 - 25,000 = -14,200 <= 0 -> `N/M`!
    peer_rows = [
        {
            "company_id": "LOSSPEER",
            "period": "FY26",
            "period_type": "annual",
            "period_end": date(2026, 3, 31),
            "period_months": 12,
            "basis": "consolidated",
            "statement": "pl",
            "line_item": "attributable_pat",
            "value": -25000.0,
            "unit": "inr_crore",
        },
        {
            "company_id": "LOSSPEER",
            "period": "FY26",
            "period_type": "annual",
            "period_end": date(2026, 3, 31),
            "period_months": 12,
            "basis": "consolidated",
            "statement": "bs",
            "line_item": "attributable_net_worth",
            "value": 20000.0,
            "unit": "inr_crore",
        },
    ]

    comp = run_compute_stage(
        lane="report",
        resolved=resolved,
        as_of=date(2026, 11, 28),
        data_version="v2.6.4",
        turn_no=1,
        financial_rows=rows,
        market_data={"HINDUNILVR": {"trade_date": date(2026, 11, 27), "adj_close": 2500.0, "adjusted_shares_crore": 235.0}},
        shareholding_data={"HINDUNILVR": {"quarter": "Q2FY27", "promoter_pct": 61.9, "pledged_pct": 0.0}},
        concept_passages=[],
        shares_history={
            "HINDUNILVR": [
                {"as_of_date": date(2026, 3, 31), "split_adj_shares_crore": 235.0},
                {"as_of_date": date(2021, 3, 31), "split_adj_shares_crore": 235.0},
            ]
        },
        peer_companies=[loss_peer],
        peer_financial_rows=peer_rows,
        peer_market_data={"LOSSPEER": {"trade_date": date(2026, 11, 27), "adj_close": 500.0, "adjusted_shares_crore": 100.0}},
    )

    by_metric = {f.metric: f for f in comp.facts}

    # 1. Negative-NOA guard emitted `N/M`
    assert by_metric["rnoa"].status == "nm_negative_denom"
    assert by_metric["rnoa"].formatted == "N/M"

    # 2. 3Y ROIIC, 5Y Cash-Flow Waterfall & 0.0% split-adjusted share-count CAGR
    assert by_metric["roiic_3y"].value is not None and by_metric["roiic_3y"].value > 0
    assert by_metric["cfo_5y_cum"].value == 44300.0
    assert by_metric["capex_5y_cum"].value == 6300.0
    assert by_metric["fcf_5y_cum"].value == 38000.0
    assert by_metric["share_count_cagr_5y_pct"].value == 0.0
    assert by_metric["share_count_cagr_5y_pct"].status_tag == "zero_or_minimal_equity_dilution"

    # 3. Aggregate Sector P/E `N/M` negative-PAT rule
    assert by_metric["sector_aggregate_pe_ttm"].status == "nm_negative_denom"
    assert by_metric["sector_aggregate_pe_ttm"].formatted == "N/M"


@pytest.mark.asyncio
async def test_phase4_golden_suite_finground_hal_outc_and_trace_alerts() -> None:
    # 1. Full 25-case Golden Eval Suite (including C&I, Holdco, Bank, NBFC, Insurer, Cyclical, PSU reports)
    suite = await run_golden_eval_suite()
    assert suite["schema_errors"] == []
    assert suite["failed"] == 0, [r for r in suite["results"] if not r["passed"]]
    assert suite["passed"] == suite["total"] >= 25

    # 2. FinGround 6+1 Atomic Claim Audit catches bare numbers & target prices
    bad_fg = score_finground_atomic_claims(
        final_response="Our 12-month target price for TCS is ₹4,800 per share.",
        compute=None,
        verification=None,
        as_of=date(2026, 11, 28),
        unsubstituted_sentences=["ROE exceeded 25% in FY26."],
    )
    assert bad_fg["passed"] is False
    assert bad_fg["dimensions"]["numerical"] is False
    assert bad_fg["dimensions"]["regulatory"] is False

    # 3. HAL 3x Multi-Run Outcome Consistency (`OUTC`) == 1.0
    async def _run_once() -> dict[str, Any]:
        repo = _EvalFixtureRepo()
        graph = build_phase1_graph(
            repo=repo,
            intake_runnable=RunnableLambda(
                lambda _: RawIntakeResult(
                    standalone_query="Analyze HDFC Bank full QGLP report.",
                    intent="report",
                    raw_company_mentions=["HDFC Bank"],
                    needs_live_price=True,
                )
            ),
            answer_runnable=RunnableLambda(_safe_eval_answer),
            report_section_runnable=RunnableLambda(_safe_eval_report_section),
            report_exec_summary_runnable=RunnableLambda(_safe_eval_exec_summary),
            report_cache_manager=_EvalExplicitCacheManager(),
            checkpointer=InMemorySaver(),
        )
        return await graph.ainvoke(
            {"user_query": "Analyze HDFC Bank full QGLP report.", "as_of_date": date(2026, 11, 28)},
            config={"configurable": {"thread_id": "t-outc"}, "recursion_limit": 25},
        )

    hal = await evaluate_hal_outcome_consistency(_run_once, runs=3)
    assert hal["consistent"] is True
    assert hal["outc_score"] == 1.0

    # 4. Automated Telemetry Alert Engine (`query_traces`, Spec §9.3)
    clean_traces = [
        {
            "lane": "report",
            "grader_outcome": "pass_threshold",
            "grader_retries": 0,
            "verifier_stripped_sentences": 0,
            "verifier_regen_count": 0,
            "cache_read_tokens": 58000,
        }
        for _ in range(10)
    ]
    assert evaluate_query_trace_alerts(clean_traces)["alerts"] == []

    bad_traces = [
        {
            "lane": "report",
            "grader_outcome": "llm_retry",
            "grader_retries": 1,
            "verifier_stripped_sentences": 1,
            "verifier_regen_count": 1,
            "cache_read_tokens": 0,
        }
        for _ in range(5)
    ]
    alert_res = evaluate_query_trace_alerts(bad_traces)
    assert len(alert_res["alerts"]) == 5


def test_verifier_multi_delta_basis_direction_lower_is_better_and_prose_polish() -> None:
    """Regression tests for multi-delta clauses, lower-is-better quality verbs, EBIT/ROCE swap, and prose polish."""
    from fa_rag.domain.models import ComputeFact, DeltaSpec
    from fa_rag.domain.verifier import (
        check_alias_metric_alignment,
        check_delta_basis_in_sentence,
        check_delta_direction_in_sentence,
    )
    from fa_rag.graph.report_dag import _polish_prose_labels

    d_hy = DeltaSpec(
        alias="{{d:42}}",
        label="RELIANCE ebitda_margin_pct: H1FY26 -> H1FY27 (half_yearly_yoy)",
        from_key="k0",
        to_key="k1",
        abs_delta=-1.34,
        pct_delta=-7.66,
        unit="pct",
        formatted="-1.34 pp (-7.66%)",
        direction="down",
        comparison_basis="half_yearly_yoy",
    )
    d_qoq = DeltaSpec(
        alias="{{d:43}}",
        label="RELIANCE ebitda_margin_pct: Q1FY27 -> Q2FY27 (sequential_qoq)",
        from_key="k2",
        to_key="k3",
        abs_delta=1.77,
        pct_delta=11.61,
        unit="pct",
        formatted="+1.77 pp (+11.61%)",
        direction="up",
        comparison_basis="sequential_qoq",
    )
    d_ccc = DeltaSpec(
        alias="{{d:19}}",
        label="RELIANCE ccc_days: FY25 -> FY26 (annual_yoy)",
        from_key="k4",
        to_key="k5",
        abs_delta=32.0,
        pct_delta=405.06,
        unit="days",
        formatted="+32.0 days (+405.06%)",
        direction="up",
        comparison_basis="annual_yoy",
    )
    d_cfo_up = DeltaSpec(
        alias="{{d:21}}",
        label="RELIANCE cfo: FY25 -> FY26 (annual_yoy)",
        from_key="k6",
        to_key="k7",
        abs_delta=13410.0,
        pct_delta=7.50,
        unit="inr_crore",
        formatted="+₹13,410.00 Cr (+7.50%)",
        direction="up",
        comparison_basis="annual_yoy",
    )
    d_cfo_dn = DeltaSpec(
        alias="{{d:22}}",
        label="RELIANCE cfo: H1FY26 -> H1FY27 (half_yearly_yoy)",
        from_key="k8",
        to_key="k9",
        abs_delta=-6055.0,
        pct_delta=-6.11,
        unit="inr_crore",
        formatted="-₹6,055.00 Cr (-6.11%)",
        direction="down",
        comparison_basis="half_yearly_yoy",
    )
    deltas = {d.alias: d for d in (d_hy, d_qoq, d_ccc, d_cfo_up, d_cfo_dn)}

    # 1. Mixed-basis multi-delta clause: half-yearly delta must not inherit sibling's 'sequentially'
    assert (
        check_delta_basis_in_sentence(
            "H1FY27 EBITDA margin moved {{d:42}} and Q2FY27 expanded {{d:43}} sequentially.",
            deltas,
        )
        == []
    )
    # Genuine mislabeling on half-yearly delta is still caught
    assert check_delta_basis_in_sentence(
        "H1FY27 EBITDA margin moved {{d:42}} sequentially.",
        deltas,
    )

    # 2. Multi-delta opposite-direction clause: 'rose' on FY26 CFO must not bleed onto H1FY27 CFO
    assert (
        check_delta_direction_in_sentence(
            "FY26 CFO rose {{d:21}} and H1FY27 CFO was {{d:22}}.",
            deltas,
        )
        == []
    )
    # Genuine single-delta sign mismatch is still caught
    assert check_delta_direction_in_sentence(
        "H1FY27 CFO rose {{d:22}}.",
        deltas,
    )

    # 3. Lower-is-better metric (CCC days UP): 'deteriorated' is valid, literal 'fell' is still caught
    assert (
        check_delta_direction_in_sentence(
            "Working capital deteriorated with CCC moving {{d:19}}.",
            deltas,
        )
        == []
    )
    assert check_delta_direction_in_sentence(
        "CCC fell {{d:19}} in FY26.",
        deltas,
    )

    # 4. Operating EBIT vs ROCE alias swap detection
    f_roce = ComputeFact(
        alias="{{f:1}}",
        canonical_key="RELIANCE:roce_ebit:FY26:consolidated",
        company_id="RELIANCE",
        metric="roce_ebit",
        period="FY26",
        basis="consolidated",
        value=8.54,
        unit="pct",
        formatted="8.54%",
        source="calc",
    )
    facts = {"{{f:1}}": f_roce}
    assert check_alias_metric_alignment(
        "This section anchors on operating EBIT of {{f:1}}.",
        facts,
    )
    assert (
        check_alias_metric_alignment(
            "ROCE on operating EBIT dipped to {{f:1}}.",
            facts,
        )
        == []
    )

    # 5. Deterministic prose polish for raw snake_case basis & metric tokens
    raw = (
        "Other income rose +6.56 pp annual_yoy, cfo_to_ebitda fell -22.26 pp half_yearly_yoy, "
        "pe_ttm is 21.17x, and `roce_ebit` stays untouched in code spans."
    )
    polished = _polish_prose_labels(raw)
    assert "annual_yoy" not in polished
    assert "half_yearly_yoy" not in polished
    assert "cfo_to_ebitda" not in polished
    assert "pe_ttm" not in polished
    assert "CFO/EBITDA" in polished
    assert "P/E (TTM)" in polished
    assert "`roce_ebit`" in polished
