"""
Unit tests for native context-efficiency optimizations:
1. Lossless compact tabular serialization for `ComputeFact` & `DeltaSpec` (`compute.py`, `workflow.py`, `report_dag.py`).
2. Per-section fact/delta/passage slicing in `report_dag.py` when Explicit Context Caching is unavailable (`cache_handle is None`).
3. Compact null-stripped JSON payloads in `mcp_server.py`.
"""

from __future__ import annotations

import json
import re
from datetime import date
from typing import Any

import pytest
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import RunnableLambda
from langgraph.checkpoint.memory import InMemorySaver

from fa_rag.domain.compute import (
    format_deltas_compact_table,
    format_facts_compact_table,
)
from fa_rag.domain.models import (
    ComputeFact,
    ConceptPassage,
    DeltaSpec,
    RawIntakeResult,
)
from fa_rag.evals import (
    _EvalExplicitCacheManager,
    _EvalFixtureRepo,
    _safe_eval_answer,
    _safe_eval_exec_summary,
    _safe_eval_report_section,
)
from fa_rag.graph.report_dag import (
    _SPECS_BY_ID,
    build_canonical_fact_sheet,
    build_section_scoped_fact_sheet,
)
from fa_rag.graph.workflow import build_phase1_graph
from fa_rag.llm import ExplicitCacheHandle
from fa_rag.mcp_server import McpServerEngine, handle_mcp_http_request


class _DisabledCacheManager:
    """ExplicitCacheManager stub returning None (simulates Gemini 4 or < min cache tokens)."""

    async def acreate(self, **kwargs: Any) -> ExplicitCacheHandle | None:
        return None

    async def adelete(self, cache_name: str) -> None:
        return None


def test_compact_fact_and_delta_tables_lossless_and_smaller_than_json() -> None:
    assert format_facts_compact_table([]) == "None"
    assert format_deltas_compact_table([]) == "None"

    facts = [
        ComputeFact(
            alias=f"{{{{f:{i}}}}}",
            canonical_key=f"RELIANCE:metric_{i}:FY26:consolidated",
            source="sql" if i % 2 == 0 else "calc",
            company_id="RELIANCE",
            metric=f"metric_{i}",
            period="FY26",
            basis="consolidated",
            value=100.0 + i,
            unit="inr_crore",
            formatted=f"₹{100 + i:,.2f} Cr",
            accounting_standard="ind_as_ci",
            status="reported" if i % 2 == 0 else "computed",
            status_tag="strong_return_on_capital" if i == 1 else None,
            peer_percentile_band="p80_p100" if i == 1 else None,
            note="Line 1\nwith | pipe" if i == 2 else None,
        )
        for i in range(12)
    ]
    deltas = [
        DeltaSpec(
            alias="{{d:0}}",
            label="RELIANCE revenue_from_ops: FY25 -> FY26",
            from_key="a",
            to_key="b",
            abs_delta=5000.0,
            pct_delta=8.5,
            unit="inr_crore",
            direction="up",
            formatted="+₹5,000.00 Cr (+8.50%)",
            comparison_basis="annual_yoy",
        ),
        DeltaSpec(
            alias="{{d:1}}",
            label="RELIANCE attributable_pat: Q2FY26 -> Q2FY27",
            from_key="c",
            to_key="d",
            abs_delta=-250.0,
            pct_delta=-3.2,
            unit="inr_crore",
            direction="down",
            formatted="-₹250.00 Cr (-3.20%)",
            comparison_basis="same_quarter_yoy",
        ),
    ]

    # Dynamic optional column omission when note/status are disabled
    compact_answer = format_facts_compact_table(facts)
    header_line = compact_answer.splitlines()[0]
    assert header_line == "[12]{alias|company|period|basis|metric|formatted|accounting_standard|status_tag|peer_percentile_band}"
    assert len(compact_answer.splitlines()) == 13
    for f in facts:
        assert f.alias in compact_answer
        assert f.formatted in compact_answer
    assert "strong_return_on_capital" in compact_answer
    assert "p80_p100" in compact_answer

    # With status + note enabled, pipe/newline escaping preserves exact column count per row
    compact_report = format_facts_compact_table(facts, include_status=True, include_note=True)
    report_lines = compact_report.splitlines()
    expected_cols = report_lines[0].count("|")
    assert all(line.count("|") == expected_cols for line in report_lines[1:])
    assert "Line 1 with / pipe" in compact_report

    # Verify substantial size savings vs pretty-printed `indent=2` JSON
    pretty_json = json.dumps(
        [
            {
                "alias": f.alias,
                "company": f.company_id,
                "period": f.period,
                "basis": f.basis,
                "metric": f.metric,
                "formatted": f.formatted,
                "accounting_standard": f.accounting_standard,
                **({"status_tag": f.status_tag} if f.status_tag else {}),
                **({"peer_percentile_band": f.peer_percentile_band} if f.peer_percentile_band else {}),
            }
            for f in facts
        ],
        indent=2,
    )
    assert len(compact_answer) < len(pretty_json) * 0.55

    # Delta compact table preserves all aliases, directions, and comparison_basis
    compact_deltas = format_deltas_compact_table(deltas)
    assert compact_deltas.splitlines()[0] == "[2]{alias|label|formatted|direction|comparison_basis}"
    assert "{{d:0}}" in compact_deltas and "annual_yoy" in compact_deltas
    assert "{{d:1}}" in compact_deltas and "same_quarter_yoy" in compact_deltas


@pytest.mark.asyncio
async def test_answer_node_uses_compact_tabular_facts_and_deltas() -> None:
    repo = _EvalFixtureRepo()
    captured_human: list[str] = []

    def _capture_answer(msgs: list[Any]) -> Any:
        captured_human.append(str(msgs[-1].content))
        return _safe_eval_answer(msgs)

    graph = build_phase1_graph(
        repo=repo,
        intake_runnable=RunnableLambda(
            lambda _: RawIntakeResult(
                standalone_query="TCS FY26 revenue and PAT",
                intent="metric",
                raw_company_mentions=["TCS"],
                raw_metrics=["revenue", "pat"],
            )
        ),
        answer_runnable=RunnableLambda(_capture_answer),
        checkpointer=InMemorySaver(),
    )
    out = await graph.ainvoke(
        {"user_query": "TCS FY26 revenue and PAT", "as_of_date": date(2026, 11, 28)},
        config={"configurable": {"thread_id": "t-compact-ans"}},
    )
    assert out["verification"].passed is True
    assert captured_human
    prompt = captured_human[0]
    assert "VERIFIED FACTS" in prompt
    assert "{alias|company|period|basis|metric|formatted" in prompt
    assert '"alias":' not in prompt


@pytest.mark.asyncio
async def test_report_dag_uncached_mode_scopes_facts_and_passages_per_section() -> None:
    repo = _EvalFixtureRepo()
    captured_by_section: dict[str, list[Any]] = {}

    def _section_capture(msgs: list[Any]) -> dict[str, Any]:
        human_txt = str(msgs[-1].content)
        m = re.search(r"## SECTION TASK:.*?\(`([a-z_]+)`\)", human_txt)
        if m:
            captured_by_section[m.group(1)] = msgs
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
        report_section_runnable=RunnableLambda(_section_capture),
        report_exec_summary_runnable=RunnableLambda(_safe_eval_exec_summary),
        report_cache_manager=_DisabledCacheManager(),
        checkpointer=InMemorySaver(),
    )

    out = await graph.ainvoke(
        {"user_query": "Analyze TCS full QGLP report", "as_of_date": date(2026, 11, 28)},
        config={"configurable": {"thread_id": "t-uncached-slice"}, "recursion_limit": 25},
    )

    saved = out["saved_report"]
    assert saved is not None
    assert saved.explicit_cache_used is False
    assert len(saved.sections) == 10
    assert len(captured_by_section) == 9

    # 1. All 9 body sections receive `[SystemMessage, HumanMessage]` with byte-identical `static_sys`
    sys_prompts = {str(msgs[0].content) for msgs in captured_by_section.values()}
    assert len(sys_prompts) == 1
    assert all(
        len(msgs) == 2 and isinstance(msgs[0], SystemMessage) and isinstance(msgs[1], HumanMessage)
        for msgs in captured_by_section.values()
    )
    static_sys = next(iter(sys_prompts))
    tag_match = re.search(r"<(untrusted_source_[0-9a-f]+)>", static_sys)
    assert tag_match is not None
    expected_tag = tag_match.group(1)

    # 2. Spotlighting XML tag in scoped passages matches `static_sys` nonce exactly
    sec10_human = str(captured_by_section["varsity_lecture_concepts"][1].content)
    assert f"<{expected_tag} " in sec10_human
    assert 'collection="concepts"' in sec10_human
    assert 'collection="filings"' not in sec10_human

    # 3. `snapshot_macro` and `peer_comparison` do NOT pay for unrelated Varsity or AR passages
    snap_human = str(captured_by_section["snapshot_macro"][1].content)
    assert "No passages retrieved." in snap_human
    assert 'collection="concepts"' not in snap_human
    assert 'collection="filings"' not in snap_human

    # 4. Compact tabular facts used (no pretty-printed JSON fact dicts)
    assert "{alias|company|period|basis|metric|formatted|status" in snap_human
    assert '"alias":' not in snap_human

    # 5. Scoped sections are materially smaller than the full uncached shared_fact_sheet
    tcs_list, _ = await repo.resolve_company_mentions(["TCS"])
    tcs = tcs_list[0]
    _, full_shared = build_canonical_fact_sheet(
        company=tcs,
        basis="consolidated",
        as_of=date(2026, 11, 28),
        data_version="v2.6",
        compute=out["compute_output"],
        evidence={
            "passages": [
                ConceptPassage(
                    chunk_id="c-varsity",
                    doc_id="d-v",
                    collection="concepts",
                    source_name="zerodha_varsity",
                    doc_type="varsity_chapter",
                    chunk_type="child",
                    title="Varsity Ch. 12: ROCE",
                    text="ROCE measures return on capital employed.",
                    expanded_text="ROCE measures return on capital employed. " * 25,
                ),
                ConceptPassage(
                    chunk_id="c-caro",
                    doc_id="d-ar",
                    collection="filings",
                    source_name="nse",
                    doc_type="annual_report",
                    chunk_type="child",
                    company_id="TCS",
                    canonical_tag="auditor_caro",
                    title="TCS AR FY26 CARO",
                    text="CARO 2020 clause 3(vii)(b) disputed tax dues.",
                    expanded_text="CARO 2020 clause 3(vii)(b) disputed tax dues. " * 25,
                ),
                ConceptPassage(
                    chunk_id="c-news",
                    doc_id="d-news",
                    collection="news",
                    source_name="external_news",
                    doc_type="news_article",
                    chunk_type="child",
                    company_id="TCS",
                    trust_tier="untrusted_news",
                    title="[Unaudited External News] Headline",
                    text="ISOLATED_NEWS_ONLY_SEC9",
                    expanded_text="ISOLATED_NEWS_ONLY_SEC9",
                ),
            ],
            "has_ar_pdf": True,
            "has_cc_pdf": False,
        },
    )
    forensics_scoped = build_section_scoped_fact_sheet(
        spec=_SPECS_BY_ID["forensics_red_flags"],
        company=tcs,
        basis="consolidated",
        as_of=date(2026, 11, 28),
        data_version="v2.6",
        compute=out["compute_output"],
        evidence={
            "passages": [
                ConceptPassage(
                    chunk_id="c-varsity",
                    doc_id="d-v",
                    collection="concepts",
                    source_name="zerodha_varsity",
                    doc_type="varsity_chapter",
                    chunk_type="child",
                    title="Varsity Ch. 12: ROCE",
                    text="ROCE measures return on capital employed.",
                    expanded_text="ROCE measures return on capital employed. " * 25,
                ),
                ConceptPassage(
                    chunk_id="c-caro",
                    doc_id="d-ar",
                    collection="filings",
                    source_name="nse",
                    doc_type="annual_report",
                    chunk_type="child",
                    company_id="TCS",
                    canonical_tag="auditor_caro",
                    title="TCS AR FY26 CARO",
                    text="CARO 2020 clause 3(vii)(b) disputed tax dues.",
                    expanded_text="CARO 2020 clause 3(vii)(b) disputed tax dues. " * 25,
                ),
                ConceptPassage(
                    chunk_id="c-news",
                    doc_id="d-news",
                    collection="news",
                    source_name="external_news",
                    doc_type="news_article",
                    chunk_type="child",
                    company_id="TCS",
                    trust_tier="untrusted_news",
                    title="[Unaudited External News] Headline",
                    text="ISOLATED_NEWS_ONLY_SEC9",
                    expanded_text="ISOLATED_NEWS_ONLY_SEC9",
                ),
            ],
            "has_ar_pdf": True,
            "has_cc_pdf": False,
        },
        untrusted_tag=expected_tag,
    )
    assert "CARO 2020" in forensics_scoped
    assert "ROCE measures return on capital employed" not in forensics_scoped
    assert "ISOLATED_NEWS_ONLY_SEC9" not in forensics_scoped
    assert len(forensics_scoped) < len(full_shared)


@pytest.mark.asyncio
async def test_report_dag_cached_mode_preserves_compact_shared_prefix() -> None:
    repo = _EvalFixtureRepo()
    cache_mgr = _EvalExplicitCacheManager(cache_tokens=4800)

    graph = build_phase1_graph(
        repo=repo,
        intake_runnable=RunnableLambda(
            lambda _: RawIntakeResult(
                standalone_query="Analyze TCS full QGLP report",
                intent="report",
                raw_company_mentions=["TCS"],
            )
        ),
        answer_runnable=RunnableLambda(_safe_eval_answer),
        report_section_runnable=RunnableLambda(_safe_eval_report_section),
        report_exec_summary_runnable=RunnableLambda(_safe_eval_exec_summary),
        report_cache_manager=cache_mgr,
        checkpointer=InMemorySaver(),
    )
    out = await graph.ainvoke(
        {"user_query": "Analyze TCS full QGLP report", "as_of_date": date(2026, 11, 28)},
        config={"configurable": {"thread_id": "t-cached-compact"}, "recursion_limit": 25},
    )
    assert out["saved_report"].explicit_cache_used is True
    assert "{alias|company|period|basis|metric|formatted|status" in cache_mgr.last_shared_context
    assert '"alias":' not in cache_mgr.last_shared_context


@pytest.mark.asyncio
async def test_mcp_server_strips_none_fields_and_uses_compact_json() -> None:
    repo = _EvalFixtureRepo()
    engine = McpServerEngine(repo)

    fin_res = await engine.call_tool(
        "get_financials",
        {"company_ids": ["TCS"], "metrics": ["revenue_from_ops", "attributable_pat"], "as_of_date": "2026-11-28"},
    )
    assert fin_res["facts"]
    assert all(v is not None for f in fin_res["facts"] for v in f.values())
    assert all(v is not None for d in fin_res["deltas"] for v in d.values())

    concepts_res = await engine.call_tool("concept_rag", {"query": "ROCE vs ROE", "as_of_date": "2026-11-28"})
    assert concepts_res["passages"]
    assert all(v is not None for p in concepts_res["passages"] for v in p.values())

    rpc_resp = await engine.handle_jsonrpc_message(
        {
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": {
                "name": "get_financials",
                "arguments": {"company_ids": ["TCS"], "as_of_date": "2026-11-28"},
            },
        }
    )
    assert rpc_resp is not None
    raw_text = rpc_resp["result"]["content"][0]["text"]
    assert '{"as_of_date":"2026-11-28",' in raw_text
    parsed = json.loads(raw_text)
    assert parsed["grounding_state"] == "grounded"

    status, _, body = await handle_mcp_http_request(
        method="POST",
        path="/mcp",
        headers={
            "Host": "127.0.0.1:8765",
            "Origin": "http://127.0.0.1:8765",
            "Authorization": "Bearer test-token",
        },
        body=json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping"}).encode("utf-8"),
        engine=engine,
        expected_bearer_token="test-token",
    )
    assert status == 200
    assert body == b'{"jsonrpc":"2.0","id":1,"result":{}}'


@pytest.mark.asyncio
async def test_report_dag_timeout_preserves_completed_sections(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio

    from fa_rag.config import settings
    from fa_rag.graph.report_dag import execute_report_dag

    repo = _EvalFixtureRepo()
    tcs_list, _ = await repo.resolve_company_mentions(["TCS"])
    tcs = tcs_list[0]
    from fa_rag.domain.models import ResolvedTurn

    resolved = ResolvedTurn(
        standalone_query="Analyze TCS full QGLP report",
        intent="report",
        company_ids=["TCS"],
        companies={"TCS": tcs},
        basis_by_company={"TCS": "consolidated"},
    )

    async def _slow_one_section(msgs: list[Any]) -> dict[str, Any]:
        human_txt = str(msgs[-1].content)
        if "(`valuation`)" in human_txt:
            await asyncio.sleep(5.0)
        return _safe_eval_report_section(msgs)

    # Trigger outer timeout quickly while fast sections finish immediately in parallel
    monkeypatch.setattr(settings, "report_section_concurrency", 9)
    monkeypatch.setattr(settings, "report_section_timeout_seconds", 5.0)
    monkeypatch.setattr(settings, "report_total_timeout_seconds", 0.25)

    # Patch asyncio.timeout in report_dag to accept sub-10s budget during this test
    orig_timeout = asyncio.timeout
    monkeypatch.setattr(
        "fa_rag.graph.report_dag.asyncio.timeout",
        lambda _delay: orig_timeout(0.25),
    )

    out = await execute_report_dag(
        repo=repo,
        resolved=resolved,
        as_of=date(2026, 11, 28),
        data_version="v2.6",
        turn_no=1,
        cache_manager=_DisabledCacheManager(),
        report_section_runnable=RunnableLambda(_slow_one_section),
        report_exec_summary_runnable=RunnableLambda(_safe_eval_exec_summary),
    )
    saved = out["saved_report"]
    assert saved is not None
    assert out["deadline_hit"] is True
    by_id = {s.section_id: s for s in saved.sections}
    assert by_id["valuation"].degraded_sql_fallback is True
    # All other 8 body sections completed before timeout and must NOT be discarded
    preserved = [
        s for sid, s in by_id.items() if sid not in ("executive_summary", "valuation")
    ]
    assert len(preserved) == 8
    assert all(not s.degraded_sql_fallback for s in preserved)


def test_api_stream_reuses_precompiled_graph(monkeypatch: pytest.MonkeyPatch) -> None:
    from fastapi.testclient import TestClient

    import fa_rag.api as api_mod

    build_calls = 0
    orig_build = api_mod.build_phase1_graph

    def _counting_build(*args: Any, **kwargs: Any) -> Any:
        nonlocal build_calls
        build_calls += 1
        return orig_build(*args, **kwargs)

    monkeypatch.setattr(api_mod, "build_phase1_graph", _counting_build)

    repo = _EvalFixtureRepo()
    app = api_mod.create_app(
        repo=repo,
        checkpointer=InMemorySaver(),
        graph_kwargs={
            "intake_runnable": RunnableLambda(
                lambda _: RawIntakeResult(
                    standalone_query="Analyze TCS full QGLP report",
                    intent="report",
                    raw_company_mentions=["TCS"],
                )
            ),
            "answer_runnable": RunnableLambda(_safe_eval_answer),
            "report_section_runnable": RunnableLambda(_safe_eval_report_section),
            "report_exec_summary_runnable": RunnableLambda(_safe_eval_exec_summary),
            "report_cache_manager": _EvalExplicitCacheManager(),
        },
    )
    with TestClient(app) as client:
        startup_builds = build_calls
        assert startup_builds == 2  # stateless + stateful graphs built once in lifespan
        r1 = client.post(
            "/api/reports/TCS/stream",
            json={"as_of_date": "2026-11-28", "stateless": True},
        )
        r2 = client.post(
            "/api/chat/stream",
            json={"query": "Analyze TCS full QGLP report", "as_of_date": "2026-11-28", "stateless": True},
        )
        assert r1.status_code == 200 and "event: section" in r1.text
        assert r2.status_code == 200 and "event: section" in r2.text
        # Zero graph rebuilds per streaming request
        assert build_calls == startup_builds


@pytest.mark.asyncio
async def test_concept_turn_skips_redundant_alias_lookup() -> None:
    class _CountingRepo(_EvalFixtureRepo):
        def __init__(self) -> None:
            super().__init__()
            self.alias_calls = 0

        async def get_alias_lookup_map(self, *, as_of: date | None = None) -> dict[str, str]:
            self.alias_calls += 1
            return await super().get_alias_lookup_map(as_of=as_of)

    repo = _CountingRepo()
    graph = build_phase1_graph(
        repo=repo,
        intake_runnable=RunnableLambda(
            lambda _: RawIntakeResult(
                standalone_query="Explain ROCE vs ROE",
                intent="concept",
                raw_company_mentions=[],
            )
        ),
        answer_runnable=RunnableLambda(_safe_eval_answer),
        checkpointer=InMemorySaver(),
    )
    out = await graph.ainvoke(
        {"user_query": "Explain ROCE vs ROE", "as_of_date": date(2026, 11, 28)},
        config={"configurable": {"thread_id": "t-concept-no-alias"}},
    )
    assert out["lane"] == "learn"
    assert repo.alias_calls == 0


def test_streaming_pdf_helpers_and_precompiled_metric_extractors(tmp_path: Any) -> None:
    import io
    import zipfile

    from fa_rag.domain.compute import extract_metrics_from_text, normalize_metric_name
    from fa_rag.ingestion.bse_downloader import is_valid_pdf_file
    from fa_rag.ingestion.nse_filings_downloader import extract_pdf_to_file

    assert normalize_metric_name("Pre-Ind-AS 116 EV/EBITDA") == "ev_to_ebitda_pre_ind_as_116"
    assert normalize_metric_name("Net Profit") == "attributable_pat"
    assert extract_metrics_from_text("Compare EBITDA margin and free cash flow") == [
        "ebitda_margin_pct",
        "fcf",
    ]

    valid_pdf = b"%PDF-1.7\n" + (b"x" * 600) + b"\n%%EOF\n"
    pdf_path = tmp_path / "good.pdf"
    pdf_path.write_bytes(valid_pdf)
    assert is_valid_pdf_file(pdf_path) is True

    bad_path = tmp_path / "trunc.pdf"
    bad_path.write_bytes(b"%PDF-1.7\n" + (b"x" * 600))
    assert is_valid_pdf_file(bad_path) is False

    # Stream ZIP -> PDF directly to disk
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("report.pdf", valid_pdf)
    out_pdf = tmp_path / "extracted.pdf"
    n_bytes = extract_pdf_to_file(buf.getvalue(), out_pdf, source_url="https://example.com/a.zip")
    assert n_bytes == len(valid_pdf)
    assert out_pdf.read_bytes() == valid_pdf
