"""Zero-cost deterministic tests for the FastAPI streaming backend (`src/fa_rag/api.py`)."""

from __future__ import annotations

import json
from typing import Any

from fastapi.testclient import TestClient
from langchain_core.runnables import RunnableLambda
from langgraph.checkpoint.memory import InMemorySaver

from fa_rag.api import create_app, split_verified_markdown_for_streaming
from fa_rag.domain.models import RawIntakeResult
from fa_rag.evals import (
    _EvalExplicitCacheManager,
    _EvalFixtureRepo,
    _safe_eval_answer,
    _safe_eval_exec_summary,
    _safe_eval_report_section,
)


def _parse_sse_stream(raw_text: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for block in raw_text.strip().split("\n\n"):
        if not block.strip():
            continue
        ev_name = "message"
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith("event:"):
                ev_name = line[len("event:") :].strip()
            elif line.startswith("data:"):
                data_lines.append(line[len("data:") :].strip())
        if data_lines:
            events.append((ev_name, json.loads("\n".join(data_lines))))
    return events


def _build_test_client(intent: str = "metric", company: str = "TCS") -> TestClient:
    repo = _EvalFixtureRepo()
    cache_mgr = _EvalExplicitCacheManager(cache_tokens=6400)
    app = create_app(
        repo=repo,
        checkpointer=InMemorySaver(),
        frontend_dist=None,
        graph_kwargs={
            "intake_runnable": RunnableLambda(
                lambda _: RawIntakeResult(
                    standalone_query=f"Analyze {company}",
                    intent=intent,  # type: ignore[arg-type]
                    raw_company_mentions=[company] if company else [],
                    raw_metrics=["roic", "roe", "revenue"] if intent == "metric" else [],
                )
            ),
            "answer_runnable": RunnableLambda(_safe_eval_answer),
            "report_section_runnable": RunnableLambda(_safe_eval_report_section),
            "report_exec_summary_runnable": RunnableLambda(_safe_eval_exec_summary),
            "report_cache_manager": cache_mgr,
        },
    )
    return TestClient(app)


def test_api_health_companies_and_csp_headers() -> None:
    with _build_test_client() as client:
        res = client.get("/api/health")
        assert res.status_code == 200
        body = res.json()
        assert body["status"] == "ok"
        assert "Content-Security-Policy" in res.headers
        assert "img-src 'self' data:" in res.headers["Content-Security-Policy"]

        cos = client.get("/api/companies", params={"search": "TCS"})
        assert cos.status_code == 200
        assert cos.json()["count"] >= 1


def test_api_chat_and_sse_sentence_streaming() -> None:
    with _build_test_client(intent="metric", company="TCS") as client:
        sync_res = client.post(
            "/api/chat",
            json={"query": "What is TCS ROE?", "as_of_date": "2026-11-28", "stateless": True},
        )
        assert sync_res.status_code == 200
        payload = sync_res.json()
        assert payload["lane"] == "lookup"
        assert payload["verification"]["passed"] is True
        assert any(b["id"] == "audited_sql" for b in payload["badges"])
        assert len(payload["audit"]["facts"]) > 0

        stream_res = client.post(
            "/api/chat/stream",
            json={"query": "What is TCS ROE?", "as_of_date": "2026-11-28", "stateless": True},
        )
        assert stream_res.status_code == 200
        assert "text/event-stream" in stream_res.headers["content-type"]
        events = _parse_sse_stream(stream_res.text)
        ev_names = [name for name, _ in events]
        assert "progress" in ev_names
        assert "sentence" in ev_names
        assert ev_names[-1] == "complete"
        complete_data = events[-1][1]
        assert complete_data["lane"] == "lookup"
        assert complete_data["final_response"]


def test_api_report_dag_live_section_streaming() -> None:
    with _build_test_client(intent="report", company="TCS") as client:
        res = client.post(
            "/api/reports/TCS/stream",
            json={"as_of_date": "2026-11-28", "stateless": True},
        )
        assert res.status_code == 200
        events = _parse_sse_stream(res.text)
        section_events = [data for name, data in events if name == "section"]
        assert len(section_events) == 10
        # Executive Summary (section_no=1) streams LAST after body sections 2..10
        assert section_events[-1]["section_no"] == 1
        assert section_events[-1]["section_id"] == "executive_summary"
        complete = [data for name, data in events if name == "complete"][-1]
        assert complete["saved_report"]["company_id"] == "TCS"
        assert complete["saved_report"]["explicit_cache_used"] is True


def test_split_verified_markdown_preserves_tables() -> None:
    md = (
        "Revenue grew strongly in FY26. Margins remained resilient.\n\n"
        "| Metric | FY26 |\n| --- | --- |\n| PAT | ₹46,000 Cr |"
    )
    units = split_verified_markdown_for_streaming(md)
    assert len(units) == 3
    assert units[0] == "Revenue grew strongly in FY26."
    assert units[1] == "Margins remained resilient."
    assert units[2].startswith("| Metric | FY26 |")
