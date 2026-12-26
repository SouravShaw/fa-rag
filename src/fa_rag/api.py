"""
FastAPI Streaming Backend for the Fundamental Analysis AI Assistant (Spec v2.6 §2.1 & §6.3).

Design invariants:
- Wraps the shared framework-agnostic `DomainRepository` and async LangGraph 1.2
  `build_phase1_graph` with zero duplicated SQL, PIT filtering, or math logic.
- Streams real-time graph node progress (`event: progress`), live Report DAG sections
  (`event: section`), and verified sentences (`event: sentence`) over Server-Sent Events
  (`text/event-stream`) before emitting the complete structured audit payload (`event: complete`).
- Enforces strict Content-Security-Policy (CSP) headers and server-side Markdown
  sanitization (`sanitize_markdown_output`), exposing explicit `allowed_urls` and
  source provenance badges (`Audited SQL`, `Quoted Filing`, `VLM-Transcribed`,
  `Varsity / Lecture`, `Illustrative Example`, `Unaudited External News`) to the React UI.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import secrets
import time
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import AsyncExitStack, asynccontextmanager
from datetime import date
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from langchain_core.messages import HumanMessage
from pydantic import BaseModel, Field

from fa_rag.config import settings
from fa_rag.domain.camel import sanitize_markdown_output
from fa_rag.domain.models import (
    ComputeOutput,
    SavedReportPayload,
    SectionOutput,
    VerificationReport,
)
from fa_rag.domain.repository import DomainRepository
from fa_rag.evals import evaluate_query_trace_alerts
from fa_rag.graph.runtime import open_postgres_checkpointer
from fa_rag.graph.workflow import build_phase1_graph
from fa_rag.llm import build_embeddings_or_none

logger = logging.getLogger(__name__)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z₹(])")
_DEFAULT_FRONTEND_DIST = Path("frontend/dist")

_NODE_PROGRESS_LABELS: dict[str, str] = {
    "turn_start": "Initializing point-in-time turn context…",
    "coupled_intake": "Classifying intent and resolving entities…",
    "resolve_and_merge": "Checking coverage matrix and accounting basis…",
    "clarify": "Preparing disambiguation options…",
    "degraded_sql": "Running zero-LLM deterministic SQL fallback…",
    "learn_retrieve": "Searching Zerodha Varsity & custom lectures…",
    "lookup_retrieve": "Fetching audited point-in-time SQL financials…",
    "research_planner": "Running CaMeL-isolated research planner…",
    "compute_stage": "Computing verified ratios, deltas & status tags…",
    "s0_abstention": "Applying S0 grounding abstention gate…",
    "answer": "Synthesizing alias-bound explanation…",
    "verifier_and_renderer": "Running Truth Verifier & provenance audit…",
    "report_dag": "Executing cached 10-section QGLP Report DAG…",
    "state_update_trace": "Recording telemetry trace and thread memory…",
}


class ChatRequest(BaseModel):
    """Incoming chat or clarification-resume request."""

    query: str = Field(..., min_length=1, max_length=4000)
    thread_id: str | None = None
    as_of_date: date | None = None
    stateless: bool = False


class ReportStreamRequest(BaseModel):
    """Incoming QGLP Report DAG streaming request."""

    as_of_date: date | None = None
    thread_id: str | None = None
    stateless: bool = True


def format_sse_event(event_name: str, payload: dict[str, Any]) -> str:
    """Format a Server-Sent Events frame (`event:` + `data:` JSON)."""
    data = json.dumps(payload, default=str, ensure_ascii=False)
    return f"event: {event_name}\ndata: {data}\n\n"


def split_verified_markdown_for_streaming(markdown_text: str) -> list[str]:
    """
    Split verified Markdown into streamable sentence/block units while keeping
    Markdown tables and fenced code blocks intact so table layout never tears.
    """
    if not markdown_text or not markdown_text.strip():
        return []
    blocks = [b for b in re.split(r"\n{2,}", markdown_text.strip()) if b.strip()]
    units: list[str] = []
    for block in blocks:
        stripped = block.strip()
        if stripped.startswith(("|", "```", "#", ">")) or "\n| " in stripped or "\n- " in stripped:
            units.append(stripped)
            continue
        sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(stripped) if s.strip()]
        units.extend(sentences if sentences else [stripped])
    return units


def extract_provenance_badges(state: dict[str, Any]) -> list[dict[str, str]]:
    """Derive Spec §2.1 visual provenance badges strictly from verified turn state."""
    badges: list[dict[str, str]] = []
    seen: set[str] = set()

    def _add(bid: str, label: str, tone: str) -> None:
        if bid not in seen:
            seen.add(bid)
            badges.append({"id": bid, "label": label, "tone": tone})

    lane = str(state.get("lane") or "")
    compute = state.get("compute_output")
    if isinstance(compute, dict):
        compute = ComputeOutput.model_validate(compute)

    if lane == "degraded_sql":
        _add("degraded_sql", "Zero-LLM SQL Fallback", "amber")
    if compute is not None:
        if compute.grounding_state == "S0":
            _add("s0_abstention", "S0 Abstention", "slate")
        if compute.facts:
            _add("audited_sql", "Audited SQL", "emerald")

    ev = state.get("turn_evidence") or {}
    passages = ev.get("concepts") or []
    for raw_p in passages:
        p = raw_p if isinstance(raw_p, dict) else raw_p.model_dump(mode="json")
        coll = str(p.get("collection") or "")
        origin = str(p.get("text_origin") or "")
        trust = str(p.get("trust_tier") or "")
        if trust == "untrusted_news" or coll == "news":
            _add("unaudited_news", "Unaudited External News", "rose")
        elif coll == "filings":
            if origin == "vlm_markdown":
                _add("vlm_transcribed", "VLM-Transcribed", "violet")
            else:
                _add("quoted_filing", "Quoted Filing", "sky")
        elif coll == "concepts":
            _add("varsity_lecture", "Varsity / Lecture", "indigo")

    draft = state.get("draft_answer")
    if draft is not None:
        illus = (
            draft.get("illustrative_example")
            if isinstance(draft, dict)
            else getattr(draft, "illustrative_example", None)
        )
        if illus:
            _add("illustrative_example", "Illustrative Example", "amber")

    return badges


def build_turn_charts(state: dict[str, Any]) -> list[dict[str, Any]]:
    """
    Assemble structural-break & `accounting_regime_break` annotated chart series
    from explicit `chart_specs` and retrieved PIT `financial_rows` + `events`.
    """
    ev = state.get("turn_evidence") or {}
    charts: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str]] = set()

    for spec in ev.get("chart_specs") or []:
        if isinstance(spec, dict) and spec.get("points"):
            key = (str(spec.get("company_id") or ""), str(spec.get("metric") or ""))
            if key not in seen_keys:
                seen_keys.add(key)
                charts.append(spec)

    events_by_co: dict[str, list[dict[str, Any]]] = {}
    for e in ev.get("events") or []:
        if isinstance(e, dict) and e.get("category") in (
            "structural_break",
            "accounting_regime_break",
        ):
            cid = str(e.get("company_id") or "")
            events_by_co.setdefault(cid, []).append(
                {
                    "date": str(e.get("event_date") or ""),
                    "category": str(e.get("category") or ""),
                    "title": str(e.get("title") or ""),
                }
            )

    preferred_items = ("revenue_from_ops", "net_interest_income", "attributable_pat", "pat")
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in ev.get("financial_rows") or []:
        if not isinstance(row, dict):
            continue
        li = str(row.get("line_item") or "")
        if li not in preferred_items:
            continue
        val = row.get("value")
        if val is None:
            continue
        cid = str(row.get("company_id") or "")
        grouped.setdefault((cid, li), []).append(
            {
                "period": str(row.get("period") or ""),
                "period_end": str(row.get("period_end") or ""),
                "period_type": str(row.get("period_type") or ""),
                "period_months": int(row.get("period_months") or 12),
                "value": float(val),
            }
        )

    for (cid, li), pts in grouped.items():
        if (cid, li) in seen_keys:
            continue
        # Prefer annual series if >= 2 points, otherwise quarterly series with >= 2 points
        annual_pts = [p for p in pts if p["period_type"] == "annual"]
        chosen = annual_pts if len(annual_pts) >= 2 else [p for p in pts if p["period_type"] == "quarterly"]
        if len(chosen) < 2:
            continue
        dedup_by_period = {p["period"]: p for p in chosen}
        ordered = sorted(dedup_by_period.values(), key=lambda p: (p["period_end"], p["period"]))
        seen_keys.add((cid, li))
        charts.append(
            {
                "company_id": cid,
                "metric": li,
                "unit": "inr_crore",
                "points": ordered,
                "regime_breaks": events_by_co.get(cid, []),
            }
        )

    return charts[:4]


def serialize_turn_result(
    state: dict[str, Any],
    *,
    thread_id: str,
    elapsed_ms: int | None = None,
) -> dict[str, Any]:
    """Serialize a completed LangGraph turn state into the structured React UI response contract."""
    compute_raw = state.get("compute_output")
    compute = (
        ComputeOutput.model_validate(compute_raw)
        if isinstance(compute_raw, dict)
        else compute_raw
    )
    ver_raw = state.get("verification")
    ver = (
        VerificationReport.model_validate(ver_raw)
        if isinstance(ver_raw, dict)
        else ver_raw
    )
    saved_raw = state.get("saved_report")
    saved = (
        SavedReportPayload.model_validate(saved_raw)
        if isinstance(saved_raw, dict)
        else saved_raw
    )
    resolved = state.get("resolved_turn")
    clarify_options: list[dict[str, str]] = []
    clarify_prompt: str | None = None
    if resolved is not None:
        clarify_options = list(
            resolved.get("clarify_options", [])
            if isinstance(resolved, dict)
            else getattr(resolved, "clarify_options", [])
        )
        clarify_prompt = (
            resolved.get("clarification_prompt")
            if isinstance(resolved, dict)
            else getattr(resolved, "clarification_prompt", None)
        )

    ev = state.get("turn_evidence") or {}
    raw_passages = ev.get("concepts") or []
    passages_out: list[dict[str, Any]] = []
    allowed_urls: list[str] = []
    seen_urls: set[str] = set()
    for raw_p in raw_passages:
        p = raw_p if isinstance(raw_p, dict) else raw_p.model_dump(mode="json")
        u = str(p.get("url") or "").strip()
        if u and u not in seen_urls:
            seen_urls.add(u)
            allowed_urls.append(u)
        passages_out.append(
            {
                "chunk_id": p.get("chunk_id"),
                "doc_id": p.get("doc_id"),
                "collection": p.get("collection"),
                "source_name": p.get("source_name"),
                "doc_type": p.get("doc_type"),
                "company_id": p.get("company_id"),
                "title": p.get("title"),
                "section": p.get("section"),
                "canonical_tag": p.get("canonical_tag"),
                "speaker": p.get("speaker"),
                "speaker_role": p.get("speaker_role"),
                "page_start": p.get("page_start"),
                "page_end": p.get("page_end"),
                "chapter_no": p.get("chapter_no"),
                "published_on": p.get("published_on"),
                "text_origin": p.get("text_origin"),
                "trust_tier": p.get("trust_tier"),
                "url": u or None,
                "rerank_score": p.get("rerank_score"),
                "excerpt": str(p.get("text") or "")[:360],
            }
        )

    raw_final = str(state.get("final_response") or "")
    sanitized_final = sanitize_markdown_output(raw_final, allowed_urls=allowed_urls)

    as_of_val = state.get("as_of_date")
    as_of_iso = as_of_val.isoformat() if isinstance(as_of_val, date) else str(as_of_val or date.today().isoformat())

    return {
        "thread_id": thread_id,
        "turn_no": int(state.get("turn_no") or 1),
        "lane": str(state.get("lane") or "lookup"),
        "as_of_date": as_of_iso,
        "data_version": str(state.get("data_version") or "v2.6"),
        "active_company": state.get("active_company"),
        "compare_with": list(state.get("compare_with") or []),
        "basis": str(state.get("basis") or "consolidated"),
        "grounding_state": compute.grounding_state if compute is not None else "grounded",
        "intake_degraded": bool(state.get("intake_degraded")),
        "escalated_from_fast_path": bool(state.get("escalated_from_fast_path")),
        "deadline_hit": bool(state.get("deadline_hit")),
        "error_code": state.get("error_code"),
        "elapsed_ms": elapsed_ms,
        "final_response": sanitized_final,
        "badges": extract_provenance_badges(state),
        "allowed_urls": allowed_urls,
        "tables": list(compute.markdown_tables) if compute is not None else [],
        "charts": build_turn_charts(state),
        "clarification": {
            "pending": state.get("pending_clarification") is not None,
            "prompt": clarify_prompt,
            "options": clarify_options,
            "clarify_count": int(state.get("clarify_count") or 0),
        },
        "verification": (
            {
                "passed": ver.passed,
                "stripped_count": ver.stripped_count,
                "reasons": list(ver.reasons),
                "unverified_quotes": list(ver.unverified_quotes),
                "temporal_leak_detected": ver.temporal_leak_detected,
                "causal_nli_flags": ver.causal_nli_flags,
                "verifier_regen_count": int(state.get("verifier_regen_count") or 0),
            }
            if ver is not None
            else None
        ),
        "audit": {
            "facts": [f.model_dump(mode="json") for f in compute.facts] if compute is not None else [],
            "deltas": [d.model_dump(mode="json") for d in compute.deltas] if compute is not None else [],
            "blocked_notices": list(compute.blocked_notices) if compute is not None else [],
            "methodology_warnings": list(compute.methodology_warnings) if compute is not None else [],
            "coverage_gaps": dict(compute.coverage_gaps) if compute is not None else {},
            "tool_calls": list(state.get("tool_calls") or []),
            "node_timings": dict(state.get("node_timings") or {}),
            "usage_telemetry": dict(state.get("usage_telemetry") or {}),
            "rerank_ms": int(state.get("rerank_ms") or 0),
            "rerank_top_score": state.get("rerank_top_score"),
            "grader_outcome": state.get("grader_outcome"),
            "grader_retries": int(state.get("grader_retries") or 0),
            "passages": passages_out,
        },
        "saved_report": saved.model_dump(mode="json") if saved is not None else None,
    }


def create_app(
    *,
    repo: Any | None = None,
    checkpointer: Any | None = None,
    graph_kwargs: dict[str, Any] | None = None,
    frontend_dist: Path | None = _DEFAULT_FRONTEND_DIST,
    news_provider: Callable[..., Any] | None = None,
    quote_provider: Callable[..., Any] | None = None,
) -> FastAPI:
    """
    Construct the FastAPI application wired to the shared `DomainRepository` and
    async LangGraph `StateGraph`.

    Passing `repo` + `graph_kwargs` (with fake LLM runnables) enables deterministic
    zero-cost API and SSE streaming tests via `starlette.testclient.TestClient`.
    """
    extra_graph_kwargs = dict(graph_kwargs or {})
    if news_provider is not None:
        extra_graph_kwargs["news_provider"] = news_provider
    if quote_provider is not None:
        extra_graph_kwargs["quote_provider"] = quote_provider

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        async with AsyncExitStack() as stack:
            if repo is not None:
                app.state.repo = repo
            else:
                emb = build_embeddings_or_none()
                owned_repo = DomainRepository(embeddings=emb)
                await owned_repo.__aenter__()
                stack.push_async_callback(owned_repo.aclose)
                app.state.repo = owned_repo

            # Initialize ONE shared PostgreSQL checkpointer pool & compiled graphs in lifespan
            # instead of thrashing AsyncConnectionPool per HTTP request ([CRITICAL-6]).
            if checkpointer is not None:
                app.state.checkpointer = checkpointer
            elif settings.database_url:
                try:
                    pg_cp = await stack.enter_async_context(
                        open_postgres_checkpointer(run_setup=False)
                    )
                    app.state.checkpointer = pg_cp
                except Exception as exc:  # noqa: BLE001 - API still boots for stateless/health calls
                    logger.warning("PostgreSQL checkpointer unavailable at startup: %s", exc)
                    app.state.checkpointer = None
            else:
                app.state.checkpointer = None

            app.state.stateless_graph = build_phase1_graph(
                repo=app.state.repo, checkpointer=None, **extra_graph_kwargs
            )
            app.state.stateful_graph = (
                build_phase1_graph(
                    repo=app.state.repo, checkpointer=app.state.checkpointer, **extra_graph_kwargs
                )
                if app.state.checkpointer is not None
                else None
            )
            app.state.report_semaphore = asyncio.Semaphore(2)
            yield

    app = FastAPI(
        title="Fundamental Analysis AI Assistant (v2.6)",
        version="2.6.5",
        description="Grounded Indian Equity Fundamental Analysis API (PostgreSQL 16 + LangGraph 1.2 + Gemini)",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:8000",
            "http://127.0.0.1:8000",
        ],
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "Authorization"],
    )

    @app.middleware("http")
    async def add_security_headers(request: Request, call_next: Callable[..., Any]) -> Any:
        # Optional API bearer auth when `FA_RAG_API_TOKEN` is configured ([LOW-1])
        expected_api_token = os.environ.get("FA_RAG_API_TOKEN", "").strip()
        if (
            expected_api_token
            and request.url.path.startswith("/api/")
            and request.url.path != "/api/health"
            and request.method != "OPTIONS"
        ):
            auth_val = request.headers.get("authorization", "")
            parts = auth_val.split(None, 1)
            provided = parts[1].strip() if len(parts) == 2 and parts[0].lower() == "bearer" else ""
            if not provided or not secrets.compare_digest(
                provided.encode("utf-8"), expected_api_token.encode("utf-8")
            ):
                from fastapi.responses import JSONResponse

                return JSONResponse(status_code=401, content={"detail": "Unauthorized"})
        response = await call_next(request)
        response.headers.setdefault(
            "Content-Security-Policy",
            (
                "default-src 'self'; "
                "img-src 'self' data:; "
                "style-src 'self' 'unsafe-inline'; "
                "script-src 'self'; "
                "connect-src 'self' http://127.0.0.1:8000 http://localhost:8000 "
                "http://127.0.0.1:5173 http://localhost:5173; "
                "frame-ancestors 'none'"
            ),
        )
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        return response

    def _get_repo() -> Any:
        r = getattr(app.state, "repo", None)
        if r is None:
            raise HTTPException(status_code=503, detail="DomainRepository not initialized.")
        return r

    def _build_payload(
        query: str,
        *,
        as_of_dt: date | None,
        thread_id: str,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        payload: dict[str, Any] = {
            "user_query": query,
            "messages": [HumanMessage(content=query)],
        }
        if as_of_dt is not None:
            payload["as_of_date"] = as_of_dt
        cfg: dict[str, Any] = {
            "configurable": {"thread_id": thread_id},
            "recursion_limit": 25,
        }
        return payload, cfg

    async def _run_graph_once(
        query: str,
        *,
        thread_id: str,
        as_of_dt: date | None,
        stateless: bool,
        on_report_section: Callable[[SectionOutput], Any] | None = None,
    ) -> dict[str, Any]:
        active_repo = _get_repo()
        payload, cfg = _build_payload(query, as_of_dt=as_of_dt, thread_id=thread_id)
        if on_report_section is not None:
            cfg["configurable"]["on_report_section"] = on_report_section

        if stateless:
            graph = (
                app.state.stateless_graph
                if getattr(app.state, "stateless_graph", None) is not None
                else build_phase1_graph(repo=active_repo, checkpointer=None, **extra_graph_kwargs)
            )
            return dict(await graph.ainvoke(payload, config=cfg))

        # Fail closed on stateful requests if checkpointer is unavailable rather than silently
        # wiping multi-turn memory & pinned historical `as_of_date` ([CRITICAL-6]).
        if app.state.checkpointer is None:
            raise HTTPException(
                status_code=503,
                detail="Stateful PostgreSQL checkpointer is unavailable; retry with stateless=true or restore DB.",
            )
        graph = (
            app.state.stateful_graph
            if getattr(app.state, "stateful_graph", None) is not None
            else build_phase1_graph(
                repo=active_repo, checkpointer=app.state.checkpointer, **extra_graph_kwargs
            )
        )
        return dict(await graph.ainvoke(payload, config=cfg, durability="sync"))

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        active_repo = _get_repo()
        async def _list_cos() -> list[Any]:
            return await active_repo.list_all_companies() if hasattr(active_repo, "list_all_companies") else []
        (data_version, loaded_at), companies = await asyncio.gather(
            active_repo.get_latest_data_version(),
            _list_cos(),
        )
        active_n50 = sum(1 for c in companies if getattr(c, "status", "") == "active_nifty50")
        return {
            "status": "ok",
            "version": "2.6.5",
            "data_version": data_version,
            "loaded_at": loaded_at,
            "total_companies": len(companies),
            "active_nifty50": active_n50,
            "reranker_provider": settings.reranker_provider,
            "gemini_configured": settings.gemini_api_key is not None,
        }

    @app.get("/api/companies")
    async def list_companies(
        status: Annotated[str | None, Query()] = None,
        search: Annotated[str | None, Query()] = None,
    ) -> dict[str, Any]:
        active_repo = _get_repo()
        companies = await active_repo.list_all_companies() if hasattr(active_repo, "list_all_companies") else []
        filtered = []
        q_low = search.strip().lower() if search else ""
        for c in companies:
            if status and c.status != status:
                continue
            if q_low and q_low not in c.company_id.lower() and q_low not in c.name.lower() and q_low not in c.sector.lower():
                continue
            filtered.append(c)

        cids = [c.company_id for c in filtered]
        cov_map = await active_repo.get_company_coverage(cids) if cids and hasattr(active_repo, "get_company_coverage") else {}
        return {
            "count": len(filtered),
            "companies": [
                {
                    **c.model_dump(mode="json"),
                    "coverage": cov_map.get(c.company_id, {}),
                }
                for c in filtered
            ],
        }

    @app.get("/api/companies/{company_id}/chart")
    async def company_chart(
        company_id: str,
        as_of_date: Annotated[date | None, Query()] = None,
    ) -> dict[str, Any]:
        active_repo = _get_repo()
        cid = company_id.strip().upper()
        as_of = as_of_date or date.today()
        found, _ = await active_repo.resolve_company_mentions([cid])
        if not found:
            raise HTTPException(status_code=404, detail=f"Company {cid!r} not found.")
        co = found[0]
        basis_map = {co.company_id: co.default_basis}
        items = (
            ["net_interest_income", "attributable_pat", "pat"]
            if co.company_type == "bank"
            else ["revenue_from_ops", "attributable_pat", "pat"]
        )
        async def _get_ev() -> list[dict[str, Any]]:
            return await active_repo.get_events([co.company_id], as_of=as_of) if hasattr(active_repo, "get_events") else []

        rows, events = await asyncio.gather(
            active_repo.get_financials(
                [co.company_id],
                items,
                basis_by_company=basis_map,
                as_of=as_of,
                limit_periods_per_company=8,
            ),
            _get_ev(),
        )
        charts = build_turn_charts({"turn_evidence": {"financial_rows": rows, "events": events}})
        return {
            "company": co.model_dump(mode="json"),
            "as_of_date": as_of.isoformat(),
            "charts": charts,
            "events": events,
        }

    @app.post("/api/chat")
    async def chat_turn(req: ChatRequest) -> dict[str, Any]:
        tid = (req.thread_id or f"web-{uuid.uuid4().hex[:10]}").strip()
        t0 = time.perf_counter()
        out = await _run_graph_once(
            req.query,
            thread_id=tid,
            as_of_dt=req.as_of_date,
            stateless=req.stateless,
        )
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        return serialize_turn_result(out, thread_id=tid, elapsed_ms=elapsed_ms)

    async def _stream_turn_events(
        query: str,
        *,
        thread_id: str,
        as_of_dt: date | None,
        stateless: bool,
        use_report_semaphore: bool = False,
    ) -> AsyncIterator[str]:
        active_repo = _get_repo()
        payload, cfg = _build_payload(query, as_of_dt=as_of_dt, thread_id=thread_id)
        t0 = time.perf_counter()
        event_queue: asyncio.Queue[tuple[str, dict[str, Any]] | None] = asyncio.Queue()

        async def _on_section(sec: SectionOutput) -> None:
            await event_queue.put(
                (
                    "section",
                    {
                        "section_no": sec.section_no,
                        "section_id": sec.section_id,
                        "title": sec.title,
                        "stance": sec.stance,
                        "coverage_gated_s0": sec.coverage_gated_s0,
                        "degraded_sql_fallback": sec.degraded_sql_fallback,
                        "rendered_markdown": sec.rendered_markdown,
                        "elapsed_ms": int((time.perf_counter() - t0) * 1000),
                    },
                )
            )

        cfg["configurable"]["on_report_section"] = _on_section

        async def _producer() -> None:
            merged_state: dict[str, Any] = dict(payload)
            try:
                await event_queue.put(
                    (
                        "progress",
                        {
                            "node": "start",
                            "message": "Starting grounded analysis…",
                            "thread_id": thread_id,
                            "elapsed_ms": 0,
                        },
                    )
                )

                async def _drive_stream(graph: Any, *, durability_async: bool) -> None:
                    stream_kwargs: dict[str, Any] = {"config": cfg, "stream_mode": "updates"}
                    if durability_async:
                        stream_kwargs["durability"] = "async"
                    async for chunk in graph.astream(payload, **stream_kwargs):
                        if not isinstance(chunk, dict):
                            continue
                        for node_name, delta in chunk.items():
                            if isinstance(delta, dict):
                                merged_state.update(delta)
                            await event_queue.put(
                                (
                                    "progress",
                                    {
                                        "node": node_name,
                                        "lane": merged_state.get("lane"),
                                        "message": _NODE_PROGRESS_LABELS.get(
                                            node_name, f"Completed {node_name}…"
                                        ),
                                        "elapsed_ms": int((time.perf_counter() - t0) * 1000),
                                    },
                                )
                            )

                if stateless:
                    graph = (
                        app.state.stateless_graph
                        if getattr(app.state, "stateless_graph", None) is not None
                        else build_phase1_graph(
                            repo=active_repo, checkpointer=None, **extra_graph_kwargs
                        )
                    )
                    await _drive_stream(graph, durability_async=False)
                else:
                    if app.state.checkpointer is None:
                        raise RuntimeError(
                            "Stateful PostgreSQL checkpointer unavailable; pass stateless=true or restore DB."
                        )
                    graph = (
                        app.state.stateful_graph
                        if getattr(app.state, "stateful_graph", None) is not None
                        else build_phase1_graph(
                            repo=active_repo,
                            checkpointer=app.state.checkpointer,
                            **extra_graph_kwargs,
                        )
                    )
                    # Always commit synchronously so checkpoint writes never race pool shutdown ([CRITICAL-6])
                    await _drive_stream(graph, durability_async=False)

                elapsed_ms = int((time.perf_counter() - t0) * 1000)
                serialized = serialize_turn_result(
                    merged_state, thread_id=thread_id, elapsed_ms=elapsed_ms
                )
                # Flush verified sentences immediately (for non-report turns where sections weren't streamed)
                if serialized["lane"] != "report":
                    for idx, unit in enumerate(
                        split_verified_markdown_for_streaming(serialized["final_response"])
                    ):
                        await event_queue.put(
                            ("sentence", {"index": idx, "text": unit})
                        )
                await event_queue.put(("complete", serialized))
            except Exception as exc:
                logger.exception("SSE stream failed")
                await event_queue.put(
                    ("error", {"message": f"{type(exc).__name__}: {exc}", "thread_id": thread_id})
                )
            finally:
                await event_queue.put(None)

        sem = getattr(app.state, "report_semaphore", None) if use_report_semaphore else None
        if sem is not None:
            await sem.acquire()
        task = asyncio.create_task(_producer())
        try:
            while True:
                item = await event_queue.get()
                if item is None:
                    break
                ev_name, ev_payload = item
                yield format_sse_event(ev_name, ev_payload)
        finally:
            if not task.done():
                task.cancel()
            if sem is not None:
                sem.release()

    @app.post("/api/chat/stream")
    async def chat_stream(req: ChatRequest) -> StreamingResponse:
        tid = (req.thread_id or f"web-{uuid.uuid4().hex[:10]}").strip()
        return StreamingResponse(
            _stream_turn_events(
                req.query,
                thread_id=tid,
                as_of_dt=req.as_of_date,
                stateless=req.stateless,
            ),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.post("/api/reports/{company_id}/stream")
    async def report_stream(company_id: str, req: ReportStreamRequest) -> StreamingResponse:
        cid = company_id.strip().upper()
        tid = (req.thread_id or f"report-{cid.lower()}-{uuid.uuid4().hex[:8]}").strip()
        return StreamingResponse(
            _stream_turn_events(
                f"Analyze {cid} full QGLP report",
                thread_id=tid,
                as_of_dt=req.as_of_date,
                stateless=req.stateless,
                use_report_semaphore=True,
            ),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.get("/api/reports")
    async def list_reports(
        company_id: Annotated[str | None, Query()] = None,
        limit: Annotated[int, Query(ge=1, le=100)] = 25,
    ) -> dict[str, Any]:
        active_repo = _get_repo()
        if not hasattr(active_repo, "list_saved_reports"):
            return {"count": 0, "reports": []}
        rows = await active_repo.list_saved_reports(company_id=company_id, limit=limit)
        return {"count": len(rows), "reports": rows}

    @app.get("/api/reports/{report_id}")
    async def get_report(report_id: str) -> dict[str, Any]:
        active_repo = _get_repo()
        if not hasattr(active_repo, "get_saved_report"):
            raise HTTPException(status_code=404, detail="Saved reports store unavailable.")
        row = await active_repo.get_saved_report(report_id)
        if row is None:
            raise HTTPException(status_code=404, detail=f"Report {report_id!r} not found.")
        return row

    @app.get("/api/traces")
    async def get_traces(
        limit: Annotated[int, Query(ge=1, le=200)] = 50,
    ) -> dict[str, Any]:
        active_repo = _get_repo()
        traces = (
            await active_repo.get_recent_query_traces(limit=limit)
            if hasattr(active_repo, "get_recent_query_traces")
            else []
        )
        alerts = evaluate_query_trace_alerts(traces)
        return {
            "count": len(traces),
            "alerts": alerts,
            "traces": traces,
        }

    # Serve built React SPA if `frontend/dist` exists
    if frontend_dist is not None and frontend_dist.exists():
        assets_dir = frontend_dist / "assets"
        if assets_dir.exists():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        index_html = frontend_dist / "index.html"
        if index_html.exists():

            dist_root = frontend_dist.resolve()

            @app.get("/{full_path:path}", include_in_schema=False)
            async def spa_fallback(full_path: str) -> FileResponse:
                if full_path.startswith("api/"):
                    raise HTTPException(status_code=404, detail="API endpoint not found.")
                # Strict path-traversal containment including Windows backslash `%5c` ([CRIT-04])
                if "\\" in full_path or "\x00" in full_path:
                    raise HTTPException(status_code=400, detail="Invalid asset path.")
                if full_path:
                    candidate = (dist_root / full_path).resolve()
                    if not candidate.is_relative_to(dist_root):
                        raise HTTPException(status_code=400, detail="Invalid asset path.")
                    if candidate.is_file():
                        return FileResponse(str(candidate))
                return FileResponse(str(index_html))

    return app


app = create_app()
