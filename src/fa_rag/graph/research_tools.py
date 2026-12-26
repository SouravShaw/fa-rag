"""
Phase 3 Poka-Yoke Research Tool Suite, Score-Gated CRAG Grader, and Self-Route Escalation.

Design invariants (v2.6):
- Every tool writes raw passages / SQL rows into the turn-scoped `ResearchEvidenceSandbox`
  and returns ONLY a JSON-serialized `ResultEnvelope` back to the `Planner` LLM (CaMeL isolation).
- Poka-yoke guards prevent wasted tool budget:
  - Calling `filings_rag`, `list_sections`, or `read_section` when `annual_report_pdf` and
    `concall_pdf` are `unavailable_in_poc` returns an immediate `unavailable_in_poc` envelope.
  - Requesting blocked archetype metrics (Bank EBITDA, Holdco `has_nbfc_subsidiary=True`
    consolidated EV/EBITDA) returns actionable SOTP / Standalone Core P/ABV hints.
- Score-gated CRAG Grader (`grade_and_escalate_filings`) skips LLM calls on strong scores,
  uses zero-thinking Gemini Flash on borderline hits, relaxes filters once, and escalates
  to **Self-Route** `read_document_section` (`grader_outcome='self_route_lc'`) before honest S0.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Literal

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel

from fa_rag.config import settings
from fa_rag.domain.camel import (
    ResultEnvelope,
    filter_trusted_news_items,
    run_quarantined_camel_extractor,
)
from fa_rag.domain.compute import (
    expand_sql_line_items_for_metrics,
    normalize_metric_name,
)
from fa_rag.domain.external_providers import (
    CalculatorOp,
    fetch_trusted_indian_news,
    run_whitelisted_calculator,
)
from fa_rag.domain.models import CompanyInfo, ConceptPassage, ResolvedTurn
from fa_rag.domain.skills import get_blocked_metrics_for_company


class GraderDecision(BaseModel):
    """Zero-thinking borderline CRAG grader structured output."""

    is_relevant: bool
    needs_full_section_escalation: bool = False


NewsProviderFn = Callable[[str, str, int, date], list[dict[str, Any]]]


@dataclass
class ResearchEvidenceSandbox:
    """
    Side-channel turn-scoped evidence accumulator for the `research` (`Planner`) lane.

    Holds raw SQL rows and untrusted `ConceptPassage` chunks out-of-band so the `Planner`
    context contains ONLY compact `ResultEnvelope` metadata, while `compute_stage` and
    the tool-less `Answer` node receive the full grounded evidence after planning finishes.
    """

    resolved: ResolvedTurn
    as_of: date
    financial_rows: list[dict[str, Any]] = field(default_factory=list)
    market_data: dict[str, dict[str, Any]] = field(default_factory=dict)
    shareholding_data: dict[str, dict[str, Any]] = field(default_factory=dict)
    subsidiary_market_data: dict[str, dict[str, Any]] = field(default_factory=dict)
    entity_holdings: list[dict[str, Any]] = field(default_factory=list)
    segments: list[dict[str, Any]] = field(default_factory=list)
    rpt_rows: list[dict[str, Any]] = field(default_factory=list)
    events: list[dict[str, Any]] = field(default_factory=list)
    peers: list[dict[str, Any]] = field(default_factory=list)
    screen_rows: list[dict[str, Any]] = field(default_factory=list)
    methodology_seams: list[dict[str, Any]] = field(default_factory=list)
    macro_anchor: dict[str, Any] | None = None
    risk_metrics: dict[str, dict[str, Any]] = field(default_factory=dict)
    universe_percentiles: dict[tuple[str, str, str], float] = field(default_factory=dict)
    passages_by_id: dict[str, ConceptPassage] = field(default_factory=dict)
    chart_specs: list[dict[str, Any]] = field(default_factory=list)
    calculator_facts: list[dict[str, Any]] = field(default_factory=list)
    operational_kpis: list[dict[str, Any]] = field(default_factory=list)
    guidance_ledger: list[dict[str, Any]] = field(default_factory=list)
    consensus_estimates: list[dict[str, Any]] = field(default_factory=list)
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    rerank_ms: int = 0
    rerank_top_score: float | None = None
    grader_outcome: str | None = None
    grader_retries: int = 0

    def add_passages(self, items: list[ConceptPassage]) -> list[str]:
        ids: list[str] = []
        for p in items:
            self.passages_by_id[p.chunk_id] = p
            ids.append(p.chunk_id)
            if p.rerank_score is not None and (
                self.rerank_top_score is None or p.rerank_score > self.rerank_top_score
            ):
                self.rerank_top_score = p.rerank_score
        return ids

    def all_passages(self) -> list[ConceptPassage]:
        return list(self.passages_by_id.values())

    def to_turn_evidence(self) -> dict[str, Any]:
        pct_serialized = [
            {
                "company_id": k[0],
                "metric": k[1],
                "period": k[2] if len(k) >= 3 else "",
                "pct_rank": v,
            }
            for k, v in self.universe_percentiles.items()
        ]
        return {
            "financial_rows": self.financial_rows,
            "market_data": [self.market_data],
            "shareholding_data": [self.shareholding_data],
            "screen_rows": self.screen_rows,
            "concepts": [p.model_dump(mode="json") for p in self.all_passages()],
            "methodology_seams": self.methodology_seams,
            "rpt_rows": self.rpt_rows,
            "entity_holdings": self.entity_holdings,
            "subsidiary_market_data": [self.subsidiary_market_data],
            "segments": self.segments,
            "events": self.events,
            "macro_anchor": [self.macro_anchor] if self.macro_anchor else [],
            "risk_metrics": [self.risk_metrics],
            "universe_percentiles": pct_serialized,
            "peers": self.peers,
            "chart_specs": self.chart_specs,
            "calculator_facts": self.calculator_facts,
            "operational_kpis": self.operational_kpis,
            "guidance_ledger": self.guidance_ledger,
            "consensus_estimates": self.consensus_estimates,
        }


async def grade_and_escalate_filings(
    *,
    repo: Any,
    sandbox: ResearchEvidenceSandbox,
    queries: list[str],
    company_ids: list[str],
    section_tags: list[str] | None = None,
    fiscal_years: list[str] | None = None,
    fiscal_quarters: list[str] | None = None,
    doc_type: Literal["annual_report", "concall"] | None = None,
    section: str | None = None,
    grader_runnable: Runnable[Any, Any] | None = None,
) -> tuple[list[ConceptPassage], str]:
    """
    Score-gated CRAG retrieval with filter-relaxation retry & Self-Route `read_section` escalation.

    Returns `(accepted_passages, grader_outcome)`.
    """
    t0 = time.perf_counter()
    hits = (
        await repo.search_filings(
            queries,
            company_ids=company_ids,
            as_of=sandbox.as_of,
            section_tags=section_tags,
            fiscal_years=fiscal_years,
            fiscal_quarters=fiscal_quarters,
            doc_type=doc_type,
            section=section,
        )
        if hasattr(repo, "search_filings")
        else []
    )
    sandbox.rerank_ms += int((time.perf_counter() - t0) * 1000)

    top_score = max((p.rerank_score or 0.0 for p in hits), default=0.0)
    if hits and top_score >= settings.grader_pass_threshold:
        sandbox.grader_outcome = "pass_threshold"
        return hits, "pass_threshold"

    # Borderline score check via optional zero-thinking Flash grader
    need_escalation = not hits or top_score < settings.grader_borderline_threshold
    if hits and not need_escalation and grader_runnable is not None:
        try:
            preview = "\n---\n".join(p.text[:280] for p in hits[:3])
            g_res = await grader_runnable.ainvoke(
                [
                    SystemMessage(content="Grade whether excerpts answer the query or need full section."),
                    HumanMessage(content=f"Query: {queries[0]}\nExcerpts:\n{preview}"),
                ]
            )
            dec = (
                g_res
                if isinstance(g_res, GraderDecision)
                else GraderDecision.model_validate(g_res)
            )
            if dec.is_relevant and not dec.needs_full_section_escalation:
                sandbox.grader_outcome = "llm_pass"
                return hits, "llm_pass"
            need_escalation = True
        except Exception:  # noqa: BLE001
            sandbox.grader_outcome = "pass_threshold"
            return hits, "pass_threshold"
    elif hits and not need_escalation:
        sandbox.grader_outcome = "pass_threshold"
        return hits, "pass_threshold"

    # Retry 1: Relax strict year/quarter/doc_type filters
    if (fiscal_years or fiscal_quarters or doc_type or section) and hasattr(repo, "search_filings"):
        sandbox.grader_retries += 1
        t1 = time.perf_counter()
        relaxed_hits = await repo.search_filings(
            queries,
            company_ids=company_ids,
            as_of=sandbox.as_of,
            section_tags=section_tags,
        )
        sandbox.rerank_ms += int((time.perf_counter() - t1) * 1000)
        rel_top = max((p.rerank_score or 0.0 for p in relaxed_hits), default=0.0)
        if relaxed_hits and rel_top >= settings.grader_borderline_threshold:
            sandbox.grader_outcome = "llm_retry"
            return relaxed_hits, "llm_retry"

    # Retry 2: DeepMind Self-Route long-context escalation (`list_document_sections` -> `read_document_section`)
    if hasattr(repo, "list_document_sections") and hasattr(repo, "read_document_section"):
        sandbox.grader_retries += 1
        escalated: list[ConceptPassage] = []
        tag_pref = {t.lower() for t in (section_tags or [])}
        q_words = set(queries[0].lower().split())
        async def _escalate_co(cid: str) -> ConceptPassage | None:
            toc = await repo.list_document_sections(
                cid, as_of=sandbox.as_of, doc_type=doc_type
            )
            if not toc:
                return None
            best_sec = max(
                toc,
                key=lambda s: (
                    2 if str(s.get("canonical_tag") or "").lower() in tag_pref else 0,
                    sum(1 for w in q_words if len(w) >= 4 and w in str(s.get("title") or "").lower()),
                ),
            )
            return await repo.read_document_section(
                str(best_sec["section_id"]), as_of=sandbox.as_of
            )

        esc_results = await asyncio.gather(*(_escalate_co(cid) for cid in company_ids[:2]))
        escalated = [p for p in esc_results if p is not None]
        if escalated:
            sandbox.grader_outcome = "self_route_lc"
            return escalated, "self_route_lc"

    sandbox.grader_outcome = "fail_threshold"
    return hits, "fail_threshold"


def _has_pdf_coverage(company_id: str, coverage_gaps: dict[str, str], doc_kind: str = "any") -> bool:
    """Check `metric_coverage_matrix` gaps before calling PDF/filings RAG tools (Step 0 Gate)."""
    ar_missing = coverage_gaps.get(f"{company_id}:annual_report_pdf") == "unavailable_in_poc"
    cc_missing = coverage_gaps.get(f"{company_id}:concall_pdf") == "unavailable_in_poc"
    if doc_kind == "annual_report":
        return not ar_missing
    if doc_kind == "concall":
        return not cc_missing
    return not (ar_missing and cc_missing)


def build_research_tools(
    *,
    repo: Any,
    sandbox: ResearchEvidenceSandbox,
    camel_extractor_runnable: Runnable[Any, Any] | None = None,
    grader_runnable: Runnable[Any, Any] | None = None,
    news_provider: NewsProviderFn | None = None,
    allow_live_llm: bool = True,
) -> list[BaseTool]:
    """
    Construct the Spec §6.5 poka-yoke LangChain tool catalogue bound to `sandbox`.

    Every tool returns a JSON `ResultEnvelope` string so the `Planner` never ingests
    raw untrusted document or news prose.
    """
    resolved = sandbox.resolved
    as_of = sandbox.as_of
    live_coverage_gaps: dict[str, str] = dict(resolved.coverage_gaps)
    checked_cov_cids: set[str] = set(resolved.company_ids)

    async def _ensure_coverage(cids: list[str]) -> None:
        unchecked = [c for c in cids if c not in checked_cov_cids]
        if unchecked and hasattr(repo, "get_company_coverage"):
            cov = await repo.get_company_coverage(unchecked)
            for cid, groups in cov.items():
                checked_cov_cids.add(cid)
                for grp, st in groups.items():
                    if st == "unavailable_in_poc":
                        live_coverage_gaps[f"{cid}:{grp}"] = st

    async def _resolve_cids(cids: list[str] | None) -> tuple[list[str], dict[str, CompanyInfo]]:
        targets = [c.strip().upper() for c in (cids or resolved.company_ids) if c.strip()]
        co_map = dict(resolved.companies)
        missing = [c for c in targets if c not in co_map]
        if missing:
            found, _ = await repo.resolve_company_mentions(missing)
            for c in found:
                co_map[c.company_id] = c
        valid = [c for c in targets if c in co_map] or list(resolved.company_ids)
        await _ensure_coverage(valid)
        return valid, co_map

    async def concept_rag(
        query: str,
        source_filter: Literal["all", "zerodha_varsity", "custom_lecture"] = "all",
    ) -> str:
        """Retrieve Varsity FA chapters and custom lecture passages into turn_evidence."""
        t0 = time.perf_counter()
        try:
            passages = await repo.search_concepts(
                query, source_filter=source_filter, top_k=4, as_of=as_of
            )
        except TypeError:
            passages = await repo.search_concepts(query, source_filter=source_filter, top_k=4)
        ev_ids = sandbox.add_passages(passages)
        sandbox.tool_calls.append(
            {"tool": "concept_rag", "rows": len(passages), "ms": int((time.perf_counter() - t0) * 1000)}
        )
        return ResultEnvelope(
            tool_name="concept_rag",
            status="ok" if passages else "empty",
            row_count=len(passages),
            evidence_ids=ev_ids,
        ).model_dump_json()

    async def filings_rag(
        query: str,
        company_ids: list[str] | None = None,
        section_tags: list[str] | None = None,
        fiscal_years: list[str] | None = None,
        fiscal_quarters: list[str] | None = None,
        doc_type: Literal["annual_report", "concall"] | None = None,
        section: str | None = None,
    ) -> str:
        """Search Annual Reports and Concalls with soft TOC RRF boost, LATERAL multi-co, and Self-Route escalation."""
        t0 = time.perf_counter()
        cids, _ = await _resolve_cids(company_ids)
        eligible = [
            cid
            for cid in cids
            if _has_pdf_coverage(cid, live_coverage_gaps, doc_type or "any")
        ]
        if not eligible:
            sandbox.tool_calls.append({"tool": "filings_rag", "status": "unavailable_in_poc", "ms": 0})
            return ResultEnvelope(
                tool_name="filings_rag",
                status="unavailable_in_poc",
                company_ids=cids,
                poka_yoke_hint=(
                    f"Annual Report and Concall PDFs are marked `unavailable_in_poc` for {cids} "
                    "in `metric_coverage_matrix`. Do NOT retry PDF tools; use `get_financials`, "
                    "`get_rpt`, `get_segments_and_holdings`, and `get_events`."
                ),
            ).model_dump_json()

        hits, g_out = await grade_and_escalate_filings(
            repo=repo,
            sandbox=sandbox,
            queries=[query],
            company_ids=eligible,
            section_tags=section_tags,
            fiscal_years=fiscal_years,
            fiscal_quarters=fiscal_quarters,
            doc_type=doc_type,
            section=section,
            grader_runnable=grader_runnable,
        )
        ev_ids = sandbox.add_passages(hits)
        tags_found = sorted({p.canonical_tag for p in hits if p.canonical_tag})
        top_sc = max((p.rerank_score or 0.0 for p in hits), default=None)
        sandbox.tool_calls.append(
            {
                "tool": "filings_rag",
                "companies": eligible,
                "rows": len(hits),
                "grader_outcome": g_out,
                "ms": int((time.perf_counter() - t0) * 1000),
            }
        )
        return ResultEnvelope(
            tool_name="filings_rag",
            status="ok" if hits else "empty",
            company_ids=eligible,
            row_count=len(hits),
            evidence_ids=ev_ids,
            canonical_tags=tags_found,
            top_rerank_score=top_sc,
            grader_outcome=g_out,
        ).model_dump_json()

    async def list_sections(
        company_id: str,
        doc_type: Literal["annual_report", "concall"] | None = None,
        fiscal_year: str | None = None,
    ) -> str:
        """List TOC `document_sections` (`section_id`, `canonical_tag`, `page_start/end`) for Self-Route navigation."""
        cid = company_id.strip().upper()
        await _ensure_coverage([cid])
        if not _has_pdf_coverage(cid, live_coverage_gaps, doc_type or "any"):
            return ResultEnvelope(
                tool_name="list_sections",
                status="unavailable_in_poc",
                company_ids=[cid],
                poka_yoke_hint=f"No PDF sections indexed for {cid} (`unavailable_in_poc`).",
            ).model_dump_json()
        secs = (
            await repo.list_document_sections(
                cid, as_of=as_of, doc_type=doc_type, fiscal_year=fiscal_year
            )
            if hasattr(repo, "list_document_sections")
            else []
        )
        sec_ids = [str(s["section_id"]) for s in secs]
        tags = sorted({str(s["canonical_tag"]) for s in secs if s.get("canonical_tag")})
        sandbox.tool_calls.append({"tool": "list_sections", "company_id": cid, "rows": len(secs)})
        return ResultEnvelope(
            tool_name="list_sections",
            status="ok" if secs else "empty",
            company_ids=[cid],
            row_count=len(secs),
            section_ids=sec_ids,
            canonical_tags=tags,
            structured_payload={
                "sections": [
                    {
                        "section_id": s["section_id"],
                        "title": s.get("title"),
                        "canonical_tag": s.get("canonical_tag"),
                        "page_start": s.get("page_start"),
                        "page_end": s.get("page_end"),
                    }
                    for s in secs[:25]
                ]
            },
        ).model_dump_json()

    async def read_section(section_id: str) -> str:
        """Self-Route long-context reader: load an entire TOC section (`published_on <= :as_of`) into turn_evidence."""
        passage = (
            await repo.read_document_section(section_id, as_of=as_of)
            if hasattr(repo, "read_document_section")
            else None
        )
        if passage is None:
            return ResultEnvelope(
                tool_name="read_section",
                status="empty",
                section_ids=[section_id],
                poka_yoke_hint=f"Section {section_id!r} not found or published after {as_of.isoformat()}.",
            ).model_dump_json()
        ev_ids = sandbox.add_passages([passage])
        sandbox.grader_outcome = "self_route_lc"
        sandbox.tool_calls.append({"tool": "read_section", "section_id": section_id, "rows": 1})
        return ResultEnvelope(
            tool_name="read_section",
            status="ok",
            company_ids=[passage.company_id] if passage.company_id else [],
            row_count=1,
            evidence_ids=ev_ids,
            section_ids=[section_id],
            canonical_tags=[passage.canonical_tag] if passage.canonical_tag else [],
            grader_outcome="self_route_lc",
        ).model_dump_json()

    async def extract_structured_facts(
        evidence_ids: list[str],
        schema_name: Literal["forensic_flags", "guidance_signals", "moat_audit"],
    ) -> str:
        """Run CaMeL Quarantined Gemini Flash over retrieved `evidence_ids` returning constrained enum/boolean schemas."""
        selected = [
            sandbox.passages_by_id[eid]
            for eid in evidence_ids
            if eid in sandbox.passages_by_id
        ]
        extracted, _ = await run_quarantined_camel_extractor(
            schema_name,
            selected,
            extractor_runnable=camel_extractor_runnable,
            use_llm=bool(allow_live_llm and settings.has_chat_llm),
        )
        sandbox.tool_calls.append(
            {"tool": "extract_structured_facts", "schema": schema_name, "inputs": len(selected)}
        )
        return ResultEnvelope(
            tool_name="extract_structured_facts",
            status="ok" if selected else "empty",
            row_count=len(selected),
            evidence_ids=[p.chunk_id for p in selected],
            structured_payload=extracted.model_dump(mode="json"),
        ).model_dump_json()

    async def get_financials(
        company_ids: list[str] | None = None,
        metrics: list[str] | None = None,
        periods: list[str] | None = None,
    ) -> str:
        """Fetch PIT-safe canonical ₹ Cr financials & prices into Compute Stage inputs with poka-yoke archetype checks."""
        t0 = time.perf_counter()
        cids, co_map = await _resolve_cids(company_ids)
        norm_m = [
            nm
            for rm in (metrics or resolved.normalized_metrics)
            if (nm := normalize_metric_name(rm)) is not None
        ]
        basis_map: dict[str, Literal["consolidated", "standalone"]] = {
            cid: resolved.basis_by_company.get(cid, co_map[cid].default_basis) for cid in cids
        }

        # Poka-yoke archetype block hints
        hints: list[str] = []
        for cid in cids:
            co = co_map[cid]
            blocked = get_blocked_metrics_for_company(co, basis_map[cid])
            bad = sorted(set(norm_m) & blocked)
            if bad:
                if co.has_nbfc_subsidiary and basis_map[cid] == "consolidated":
                    hints.append(
                        f"Consolidated {bad} is disabled for {cid} because it consolidates an NBFC "
                        "subsidiary (`has_nbfc_subsidiary=TRUE`); call `get_segments_and_holdings` for SOTP."
                    )
                elif co.company_type == "bank":
                    hints.append(
                        f"{bad} is invalid for Bank {cid} (`bank_igaap`); use Standalone NII, PPOP, GNPA/NNPA, and Core P/ABV."
                    )

        line_items = expand_sql_line_items_for_metrics(norm_m, co_map, lane="research")
        missing_mkt_cids = [cid for cid in cids if cid not in sandbox.market_data]
        missing_shp_cids = [cid for cid in cids if cid not in sandbox.shareholding_data]
        need_macro = hasattr(repo, "get_macro_anchor") and sandbox.macro_anchor is None

        from fa_rag.domain.repository import gather_institutional_supplemental_inputs

        rows, mkt, shp, macro, supp_tuple = await asyncio.gather(
            repo.get_financials(
                cids,
                line_items,
                basis_by_company=basis_map,
                as_of=as_of,
                periods=periods or None,
                limit_periods_per_company=6,
            ),
            repo.get_latest_price_and_shares(missing_mkt_cids, as_of=as_of)
            if missing_mkt_cids
            else asyncio.sleep(0, result={}),
            repo.get_latest_shareholding(missing_shp_cids, as_of=as_of)
            if missing_shp_cids
            else asyncio.sleep(0, result={}),
            repo.get_macro_anchor(as_of=as_of) if need_macro else asyncio.sleep(0, result=None),
            gather_institutional_supplemental_inputs(
                repo, cids, basis_by_company=basis_map, as_of=as_of
            ),
        )
        op_kpis, guid_rows, cons_rows = supp_tuple
        if op_kpis:
            seen_k = {(r.get("company_id"), r.get("period"), r.get("kpi_name")) for r in sandbox.operational_kpis}
            for r in op_kpis:
                kk = (r.get("company_id"), r.get("period"), r.get("kpi_name"))
                if kk not in seen_k:
                    seen_k.add(kk)
                    sandbox.operational_kpis.append(r)
        if guid_rows:
            seen_g = {(r.get("company_id"), r.get("guidance_period"), r.get("metric"), r.get("guided_on")) for r in sandbox.guidance_ledger}
            for r in guid_rows:
                gk = (r.get("company_id"), r.get("guidance_period"), r.get("metric"), r.get("guided_on"))
                if gk not in seen_g:
                    seen_g.add(gk)
                    sandbox.guidance_ledger.append(r)
        if cons_rows:
            seen_c = {(r.get("company_id"), r.get("fiscal_period"), r.get("metric")) for r in sandbox.consensus_estimates}
            for r in cons_rows:
                ck = (r.get("company_id"), r.get("fiscal_period"), r.get("metric"))
                if ck not in seen_c:
                    seen_c.add(ck)
                    sandbox.consensus_estimates.append(r)
        seen = {(r["company_id"], r["period"], r["basis"], r["line_item"]) for r in sandbox.financial_rows}
        for r in rows:
            k = (r["company_id"], r["period"], r["basis"], r["line_item"])
            if k not in seen:
                seen.add(k)
                sandbox.financial_rows.append(r)

        if mkt:
            sandbox.market_data.update(mkt)
        if shp:
            sandbox.shareholding_data.update(shp)
        if need_macro and macro is not None:
            sandbox.macro_anchor = macro

        found_periods = sorted({str(r["period"]) for r in rows})
        sandbox.tool_calls.append(
            {"tool": "get_financials", "companies": cids, "rows": len(rows), "ms": int((time.perf_counter() - t0) * 1000)}
        )
        return ResultEnvelope(
            tool_name="get_financials",
            status="ok" if rows else ("blocked_poka_yoke" if hints else "empty"),
            company_ids=cids,
            periods=found_periods,
            row_count=len(rows),
            poka_yoke_hint=" ".join(hints) if hints else None,
        ).model_dump_json()

    async def get_ratios(company_ids: list[str] | None = None) -> str:
        """Fetch Nifty-50/200 Ambit-style universe percentiles and risk/liquidity metrics for target companies."""
        cids, co_map = await _resolve_cids(company_ids)
        # Ensure underlying financials exist for Compute Stage ratio derivation
        if not any(r["company_id"] in cids for r in sandbox.financial_rows):
            await get_financials(company_ids=cids)
        rf = float((sandbox.macro_anchor or {}).get("gsec_10y_pct") or 6.80)
        pcts, rm = await asyncio.gather(
            repo.get_ratios_universe_percentiles(cids, as_of=as_of)
            if hasattr(repo, "get_ratios_universe_percentiles")
            else asyncio.sleep(0, result={}),
            repo.get_price_risk_and_liquidity_metrics(cids, as_of=as_of, risk_free_rate_pct=rf)
            if hasattr(repo, "get_price_risk_and_liquidity_metrics")
            else asyncio.sleep(0, result={}),
        )
        pct_count = len(pcts)
        if pcts:
            sandbox.universe_percentiles.update(pcts)
        if rm:
            sandbox.risk_metrics.update(rm)
        sandbox.tool_calls.append({"tool": "get_ratios", "companies": cids, "percentiles": pct_count})
        return ResultEnvelope(
            tool_name="get_ratios",
            status="ok",
            company_ids=cids,
            row_count=pct_count + len(co_map),
        ).model_dump_json()

    async def get_segments_and_holdings(company_id: str) -> str:
        """Fetch reportable segment revenue/EBIT/assets and listed subsidiary SOTP stakes + live prices."""
        cid = company_id.strip().upper()
        segs, holds = await asyncio.gather(
            repo.get_segments([cid], as_of=as_of)
            if hasattr(repo, "get_segments")
            else asyncio.sleep(0, result=[]),
            repo.get_entity_holdings([cid], as_of=as_of)
            if hasattr(repo, "get_entity_holdings")
            else asyncio.sleep(0, result=[]),
        )
        sandbox.segments.extend(segs)
        sandbox.entity_holdings.extend(holds)
        sub_ids = sorted(
            {str(h["subsidiary_company_id"]) for h in holds if h.get("subsidiary_company_id")}
        )
        if sub_ids:
            sub_mkt = await repo.get_latest_price_and_shares(sub_ids, as_of=as_of)
            sandbox.subsidiary_market_data.update(sub_mkt)
        sandbox.tool_calls.append(
            {"tool": "get_segments_and_holdings", "company_id": cid, "segments": len(segs), "holdings": len(holds)}
        )
        return ResultEnvelope(
            tool_name="get_segments_and_holdings",
            status="ok" if (segs or holds) else "empty",
            company_ids=[cid, *sub_ids],
            row_count=len(segs) + len(holds),
        ).model_dump_json()

    async def get_rpt(company_id: str) -> str:
        """Fetch structured SEBI LODR Reg-23(9) half-yearly Related Party Transactions (loans, royalties, guarantees)."""
        cid = company_id.strip().upper()
        rows = (
            await repo.get_rpt_transactions([cid], as_of=as_of)
            if hasattr(repo, "get_rpt_transactions")
            else []
        )
        sandbox.rpt_rows.extend(rows)
        sandbox.tool_calls.append({"tool": "get_rpt", "company_id": cid, "rows": len(rows)})
        return ResultEnvelope(
            tool_name="get_rpt",
            status="ok" if rows else "empty",
            company_ids=[cid],
            periods=sorted({str(r.get("half_year_period")) for r in rows if r.get("half_year_period")}),
            row_count=len(rows),
        ).model_dump_json()

    async def get_peers(company_id: str) -> str:
        """Fetch direct sector/archetype peers from `peers` table."""
        cid = company_id.strip().upper()
        peer_items: list[dict[str, Any]] = []
        if hasattr(repo, "get_peers"):
            # `DomainRepository.get_peers(company_ids: list[str]) -> dict[str, list[CompanyInfo]]` ([CRITICAL-1])
            raw_peers = await repo.get_peers([cid])
            if isinstance(raw_peers, dict):
                for co_obj in raw_peers.get(cid, []):
                    if isinstance(co_obj, CompanyInfo):
                        peer_items.append(co_obj.model_dump(mode="json"))
                    elif isinstance(co_obj, dict):
                        peer_items.append(co_obj)
            elif isinstance(raw_peers, list):
                for item in raw_peers:
                    if isinstance(item, CompanyInfo):
                        peer_items.append(item.model_dump(mode="json"))
                    elif isinstance(item, dict):
                        peer_items.append(item)
        sandbox.peers.extend(peer_items)
        peer_ids = [
            str(p.get("peer_id") or p.get("company_id"))
            for p in peer_items
            if p.get("peer_id") or p.get("company_id")
        ]
        if peer_ids and hasattr(repo, "get_events"):
            peer_evs = await repo.get_events(peer_ids[:5], as_of=as_of)
            existing_ev_keys = {
                (e.get("company_id"), e.get("event_date"), e.get("category"), e.get("headline"))
                for e in sandbox.events
            }
            for pev in peer_evs:
                ekey = (
                    pev.get("company_id"),
                    pev.get("event_date"),
                    pev.get("category"),
                    pev.get("headline"),
                )
                if ekey not in existing_ev_keys:
                    sandbox.events.append(pev)
                    existing_ev_keys.add(ekey)
        sandbox.tool_calls.append({"tool": "get_peers", "company_id": cid, "peers": peer_ids})
        return ResultEnvelope(
            tool_name="get_peers",
            status="ok" if peer_ids else "empty",
            company_ids=[cid, *peer_ids[:4]],
            row_count=len(peer_ids),
            structured_payload={"peer_ids": peer_ids[:5]},
        ).model_dump_json()

    async def get_events(company_id: str) -> str:
        """Fetch PIT corporate events (`structural_break`, `accounting_regime_break`, `forensic_audit`, `pledge_sast`)."""
        cid = company_id.strip().upper()
        evs = await repo.get_events([cid], as_of=as_of) if hasattr(repo, "get_events") else []
        sandbox.events.extend(evs)
        sandbox.tool_calls.append({"tool": "get_events", "company_id": cid, "rows": len(evs)})
        return ResultEnvelope(
            tool_name="get_events",
            status="ok" if evs else "empty",
            company_ids=[cid],
            row_count=len(evs),
            structured_payload={
                "categories": sorted({str(e.get("category")) for e in evs if e.get("category")})
            },
        ).model_dump_json()

    async def search_news(company_id: str, topic: str = "material risks", days: int = 90) -> str:
        """Search trusted Indian financial news domains (`[Unaudited External News]`, quarantined out of Planner)."""
        cid = company_id.strip().upper()
        effective_provider = (
            news_provider
            if news_provider is not None
            else (
                fetch_trusted_indian_news
                if (allow_live_llm and settings.enable_live_news)
                else None
            )
        )
        if effective_provider is not None:
            # Offload synchronous httpx RSS fetch off the asyncio event loop ([MEDIUM-1])
            raw_items = await asyncio.to_thread(
                effective_provider, cid, topic, min(max(days, 7), 90), as_of
            )
        else:
            raw_items = []
        trusted_passages = filter_trusted_news_items(raw_items, company_id=cid, as_of=as_of)
        ev_ids = sandbox.add_passages(trusted_passages)
        sandbox.tool_calls.append(
            {"tool": "search_news", "company_id": cid, "raw": len(raw_items), "trusted": len(trusted_passages)}
        )
        return ResultEnvelope(
            tool_name="search_news",
            status="ok" if trusted_passages else "empty",
            company_ids=[cid],
            row_count=len(trusted_passages),
            evidence_ids=ev_ids,
        ).model_dump_json()

    async def calculator(op: CalculatorOp, params: dict[str, Any]) -> str:
        """Deterministic whitelisted financial calculator (`cagr`, `pct_change`, `delta`, `dupont`, `reverse_dcf`, `bank_core_pabv`, `sotp`)."""
        try:
            calc_out = run_whitelisted_calculator(op, params)
            if calc_out.get("status") == "computed" and isinstance(calc_out.get("result"), (int, float)):
                # Register into sandbox so Compute Stage assigns a citable `{{c:n}}` alias ([MEDIUM-1])
                sandbox.calculator_facts.append(
                    {
                        "op": op,
                        "company_id": str(
                            params.get("company_id")
                            or (sandbox.resolved.company_ids[0] if sandbox.resolved.company_ids else "PORTFOLIO")
                        ),
                        "period": str(params.get("period") or as_of.isoformat()),
                        "result": float(calc_out["result"]),
                        "unit": str(calc_out.get("unit") or "ratio"),
                        "working": str(calc_out.get("working") or ""),
                    }
                )
            sandbox.tool_calls.append({"tool": "calculator", "op": op, "status": calc_out["status"]})
            return ResultEnvelope(
                tool_name="calculator",
                status="ok" if calc_out["status"] == "computed" else "empty",
                row_count=1 if calc_out["result"] is not None else 0,
                structured_payload=calc_out,
            ).model_dump_json()
        except (KeyError, TypeError, ValueError, ZeroDivisionError) as exc:
            sandbox.tool_calls.append({"tool": "calculator", "op": op, "status": "error"})
            return ResultEnvelope(
                tool_name="calculator",
                status="empty",
                poka_yoke_hint=f"Calculator error for op={op!r}: {exc}",
            ).model_dump_json()

    async def chart_data(company_id: str, metric: str) -> str:
        """Build structural-break & `accounting_regime_break` annotated Chart JSON metadata from PIT SQL rows."""
        cid = company_id.strip().upper()
        canon_m = normalize_metric_name(metric) or metric
        series_pts = [
            {
                "period": r["period"],
                "period_end": str(r.get("period_end") or ""),
                "period_type": str(r.get("period_type") or ""),
                "value": float(r["value"]),
                "period_months": r.get("period_months", 12),
            }
            for r in sandbox.financial_rows
            if r["company_id"] == cid and r["line_item"] == canon_m and r.get("value") is not None
        ]
        breaks = [
            {"date": str(e.get("event_date")), "category": e.get("category"), "title": e.get("title")}
            for e in sandbox.events
            if e.get("company_id") == cid and e.get("category") in ("structural_break", "accounting_regime_break")
        ]
        spec = {"company_id": cid, "metric": canon_m, "points": series_pts, "regime_breaks": breaks}
        sandbox.chart_specs.append(spec)
        sandbox.tool_calls.append({"tool": "chart_data", "company_id": cid, "metric": canon_m, "points": len(series_pts)})
        return ResultEnvelope(
            tool_name="chart_data",
            status="ok" if series_pts else "empty",
            company_ids=[cid],
            row_count=len(series_pts),
            structured_payload={"break_count": len(breaks)},
        ).model_dump_json()

    return [
        StructuredTool.from_function(coroutine=concept_rag, name="concept_rag", description=concept_rag.__doc__ or ""),
        StructuredTool.from_function(coroutine=filings_rag, name="filings_rag", description=filings_rag.__doc__ or ""),
        StructuredTool.from_function(coroutine=list_sections, name="list_sections", description=list_sections.__doc__ or ""),
        StructuredTool.from_function(coroutine=read_section, name="read_section", description=read_section.__doc__ or ""),
        StructuredTool.from_function(coroutine=extract_structured_facts, name="extract_structured_facts", description=extract_structured_facts.__doc__ or ""),
        StructuredTool.from_function(coroutine=get_financials, name="get_financials", description=get_financials.__doc__ or ""),
        StructuredTool.from_function(coroutine=get_ratios, name="get_ratios", description=get_ratios.__doc__ or ""),
        StructuredTool.from_function(coroutine=get_segments_and_holdings, name="get_segments_and_holdings", description=get_segments_and_holdings.__doc__ or ""),
        StructuredTool.from_function(coroutine=get_rpt, name="get_rpt", description=get_rpt.__doc__ or ""),
        StructuredTool.from_function(coroutine=get_peers, name="get_peers", description=get_peers.__doc__ or ""),
        StructuredTool.from_function(coroutine=get_events, name="get_events", description=get_events.__doc__ or ""),
        StructuredTool.from_function(coroutine=search_news, name="search_news", description=search_news.__doc__ or ""),
        StructuredTool.from_function(coroutine=calculator, name="calculator", description=calculator.__doc__ or ""),
        StructuredTool.from_function(coroutine=chart_data, name="chart_data", description=chart_data.__doc__ or ""),
    ]
