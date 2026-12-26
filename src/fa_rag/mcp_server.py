"""
Phase 3 Secure Local Model Context Protocol (MCP) Server (`stdio` JSON-RPC 2.0 + Loopback HTTP).

Security & Architectural Invariants (Spec v2.6 §3, §6.5, §9.3, §9.4):
1. **Default `stdio` JSON-RPC 2.0 Transport:** Immune to browser DNS-rebinding and network
   exposure; recommended for local desktop clients (Claude Desktop, Cursor, Antigravity).
2. **Hardened Loopback-Only Streamable HTTP Transport (`127.0.0.1` / `::1`):**
   - Refuses to bind to `0.0.0.0` or any non-loopback interface (`validate_loopback_bind`).
   - Refuses to start without a non-empty `MCP_BEARER_TOKEN`.
   - Enforces strict `Host` header allowlist (`421 Misdirected Request` DNS-rebinding defense).
   - Enforces strict `Origin` header allowlist (`403 Forbidden` CSRF/cross-origin defense).
   - Enforces constant-time `Authorization: Bearer <token>` (`401 Unauthorized`).
3. **Least-Privilege Read-Only Data Boundary:** Operates exclusively over read-only repository
   methods (`strict_readonly=True`, `default_transaction_read_only=on`) with mandatory `:as_of`
   point-in-time filtering on every SQL and pgvector query.
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import logging
import re
import secrets
import sys
from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import date
from typing import Any, Literal

from fa_rag.config import settings
from fa_rag.domain.camel import filter_trusted_news_items
from fa_rag.domain.compute import (
    expand_sql_line_items_for_metrics,
    format_deltas_compact_table,
    format_facts_compact_table,
    normalize_metric_name,
    run_compute_stage,
)
from fa_rag.domain.external_providers import (
    fetch_nse_live_quote,
    fetch_trusted_indian_news,
    run_whitelisted_calculator,
)
from fa_rag.domain.models import (
    ComputeOutput,
    ConceptPassage,
    QuotedFigure,
    ResolvedTurn,
    StructuredAnswer,
)
from fa_rag.domain.skills import format_archetype_skill_slice
from fa_rag.domain.verifier import verify_and_render_answer

MCP_PROTOCOL_VERSION = "2025-03-26"
_MAX_CACHED_COMPUTES = 64
_MAX_CACHED_PASSAGES = 256
_UNTRUSTED_TAG_RE = re.compile(r"</?\s*untrusted_source[^>]*>", re.IGNORECASE)
logger = logging.getLogger(__name__)

_LOOPBACK_BIND_HOSTS = frozenset({"127.0.0.1", "localhost", "::1", "[::1]"})
_VALID_LOOPBACK_HOST_HEADER_RE = re.compile(
    r"^(?:127\.0\.0\.1|localhost|\[::1\])(?::\d{1,5})?$",
    re.IGNORECASE,
)
_VALID_LOOPBACK_ORIGIN_RE = re.compile(
    r"^https?://(?:127\.0\.0\.1|localhost|\[::1\])(?::\d{1,5})?$",
    re.IGNORECASE,
)


def validate_loopback_bind(host: str) -> str:
    """
    Ensure the MCP HTTP server never binds to `0.0.0.0`, `::`, or a non-loopback interface.
    """
    cleaned = host.strip().lower()
    if cleaned not in _LOOPBACK_BIND_HOSTS:
        raise ValueError(
            f"Refusing non-loopback MCP HTTP bind host={host!r}; "
            "only 127.0.0.1, localhost, or ::1 are permitted."
        )
    return "::1" if cleaned in ("::1", "[::1]") else cleaned


def validate_mcp_http_headers(
    headers: Mapping[str, str],
    *,
    expected_bearer_token: str,
) -> tuple[int, str | None]:
    """
    Validate incoming HTTP request headers against Spec §9.3 MCP security controls:
      - `421 Misdirected Request` on missing or non-loopback `Host` (DNS rebinding guard).
      - `403 Forbidden` on non-loopback `Origin` header.
      - `401 Unauthorized` on missing or mismatched `Authorization: Bearer <token>`.
    """
    if not expected_bearer_token or not expected_bearer_token.strip():
        raise ValueError("MCP HTTP transport requires a non-empty expected_bearer_token.")

    lower_headers = {k.strip().lower(): v.strip() for k, v in headers.items()}

    host_hdr = lower_headers.get("host", "")
    if not host_hdr or not _VALID_LOOPBACK_HOST_HEADER_RE.match(host_hdr):
        return (421, "Misdirected Request: invalid Host header (DNS rebinding guard).")

    origin_hdr = lower_headers.get("origin")
    if origin_hdr is not None and (
        not origin_hdr or not _VALID_LOOPBACK_ORIGIN_RE.match(origin_hdr)
    ):
        return (403, "Forbidden: untrusted Origin header.")

    auth_hdr = lower_headers.get("authorization", "")
    auth_parts = auth_hdr.split(None, 1)
    if len(auth_parts) != 2 or auth_parts[0].lower() != "bearer":
        return (401, "Unauthorized: missing Bearer token.")
    provided = auth_parts[1].strip()
    if not provided or not secrets.compare_digest(
        provided.encode("utf-8"),
        expected_bearer_token.strip().encode("utf-8"),
    ):
        return (401, "Unauthorized: invalid Bearer token.")

    return (200, None)


MCP_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "get_financials",
        "description": (
            "Fetch point-in-time (`<= as_of_date`) audited INR Crore financials, valuation ratios, "
            "status tags, and archetype notices from PostgreSQL."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "company_ids": {"type": "array", "items": {"type": "string"}},
                "metrics": {"type": "array", "items": {"type": "string"}},
                "periods": {"type": "array", "items": {"type": "string"}},
                "basis": {"type": "string", "enum": ["consolidated", "standalone", "default"]},
                "as_of_date": {"type": "string", "description": "YYYY-MM-DD point-in-time date."},
            },
            "required": ["company_ids"],
        },
    },
    {
        "name": "get_ratios",
        "description": "Compute archetype-aware QGLP ratios, forensic M-Score, WACC, and peer percentiles.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "company_id": {"type": "string"},
                "as_of_date": {"type": "string"},
            },
            "required": ["company_id"],
        },
    },
    {
        "name": "get_segments_and_holdings",
        "description": "Fetch reportable segment revenue/EBIT mix and listed subsidiary holdings (SOTP / Core P/ABV).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "company_id": {"type": "string"},
                "as_of_date": {"type": "string"},
            },
            "required": ["company_id"],
        },
    },
    {
        "name": "get_rpt",
        "description": "Fetch SEBI LODR Reg-23(9) half-yearly Related-Party Transactions (`available_from <= as_of_date`).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "company_id": {"type": "string"},
                "as_of_date": {"type": "string"},
            },
            "required": ["company_id"],
        },
    },
    {
        "name": "get_peers",
        "description": "List direct Nifty 50 sector and archetype peers for a company.",
        "inputSchema": {
            "type": "object",
            "properties": {"company_id": {"type": "string"}},
            "required": ["company_id"],
        },
    },
    {
        "name": "screen_nifty50",
        "description": "Screen Nifty 50 companies by a canonical SQL line item as of `as_of_date`.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "line_item": {"type": "string"},
                "op": {"type": "string", "enum": [">", ">=", "<", "<="]},
                "threshold": {"type": "number"},
                "period_type": {"type": "string", "enum": ["quarterly", "half_yearly", "annual"]},
                "as_of_date": {"type": "string"},
            },
            "required": ["line_item", "op", "threshold"],
        },
    },
    {
        "name": "filings_rag",
        "description": "Hybrid pgvector + FTS search over Annual Reports and Earnings Concalls (`published_on <= as_of_date`).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "company_ids": {"type": "array", "items": {"type": "string"}},
                "section_tags": {"type": "array", "items": {"type": "string"}},
                "fiscal_years": {"type": "array", "items": {"type": "string"}},
                "doc_type": {"type": "string", "enum": ["annual_report", "concall"]},
                "as_of_date": {"type": "string"},
            },
            "required": ["query", "company_ids"],
        },
    },
    {
        "name": "list_sections",
        "description": "List canonical TOC `document_sections` for Self-Route navigation (`published_on <= as_of_date`).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "company_id": {"type": "string"},
                "doc_type": {"type": "string", "enum": ["annual_report", "concall"]},
                "fiscal_year": {"type": "string"},
                "as_of_date": {"type": "string"},
            },
            "required": ["company_id"],
        },
    },
    {
        "name": "read_section",
        "description": "Read a full TOC section (`<= 20,000` tokens) from an Annual Report or Concall (`published_on <= as_of_date`).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "section_id": {"type": "string"},
                "as_of_date": {"type": "string"},
            },
            "required": ["section_id"],
        },
    },
    {
        "name": "concept_rag",
        "description": "Search Zerodha Varsity FA chapters and custom valuation lectures (`published_on <= as_of_date`).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "source_filter": {
                    "type": "string",
                    "enum": ["all", "zerodha_varsity", "custom_lecture"],
                },
                "as_of_date": {"type": "string"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "data_coverage",
        "description": "Inspect `data_versions` and `metric_coverage_matrix` status for Nifty 50 tickers.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "company_ids": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["company_ids"],
        },
    },
    {
        "name": "calculator",
        "description": "Execute deterministic whitelisted financial calculations (`cagr`, `pct_change`, `delta`, `dupont`, `reverse_dcf`, `bank_core_pabv`, `sotp`).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "op": {
                    "type": "string",
                    "enum": ["cagr", "pct_change", "delta", "dupont", "reverse_dcf", "bank_core_pabv", "sotp"],
                },
                "params": {"type": "object"},
            },
            "required": ["op", "params"],
        },
    },
    {
        "name": "get_events",
        "description": (
            "Fetch point-in-time (`<= as_of_date`) corporate actions, promoter pledges (`pledge_sast`), "
            "auditor changes, regulatory orders, credit ratings, and accounting/structural breaks."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "company_ids": {"type": "array", "items": {"type": "string"}},
                "event_types": {"type": "array", "items": {"type": "string"}},
                "as_of_date": {"type": "string", "description": "YYYY-MM-DD point-in-time date."},
            },
            "required": ["company_ids"],
        },
    },
    {
        "name": "get_live_quote",
        "description": (
            "Fetch point-in-time adjusted price & share count from PostgreSQL Bhavcopy, enriched with "
            "live NSE quote ONLY when `as_of_date >= today` and `enable_live_quotes` is active."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "company_ids": {"type": "array", "items": {"type": "string"}},
                "as_of_date": {"type": "string", "description": "YYYY-MM-DD point-in-time date."},
            },
            "required": ["company_ids"],
        },
    },
    {
        "name": "search_news",
        "description": (
            "Search allowlisted trusted Indian financial news RSS feeds (`published_on <= as_of_date`). "
            "Returned items are quarantined (`trust_tier='untrusted_news'`) passive data."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "company_id": {"type": "string"},
                "topic": {"type": "string"},
                "days": {"type": "integer", "minimum": 1, "maximum": 90},
                "as_of_date": {"type": "string", "description": "YYYY-MM-DD point-in-time date."},
            },
            "required": ["company_id"],
        },
    },
    {
        "name": "get_company_dossier",
        "description": (
            "One-shot zero-LLM parallel QGLP report & deep-research fan-out for a Nifty 50 company. "
            "Returns `compute_id`, compact verified `facts_table` (`{{f:n}}`/`{{c:n}}`), signed "
            "`deltas_table` (`{{d:n}}`), archetype rules, coverage gaps, peers, segments, listed "
            "holdings, top Reg-23(9) RPTs, events, institutional KPIs/guidance/consensus, and "
            "coverage-gated filing/concept passages."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "company_id": {"type": "string"},
                "basis": {"type": "string", "enum": ["consolidated", "standalone", "default"]},
                "periods": {"type": "array", "items": {"type": "string"}},
                "include_news": {"type": "boolean"},
                "as_of_date": {"type": "string", "description": "YYYY-MM-DD point-in-time date."},
            },
            "required": ["company_id"],
        },
    },
    {
        "name": "verify_answer",
        "description": (
            "Run the deterministic v2.6 Multi-Layer Truth Verifier & Markdown Renderer on a draft "
            "response against a `compute_id` from `get_financials`, `get_ratios`, or `get_company_dossier`. "
            "Checks alias fidelity (`{{f:n}}`, `{{c:n}}`, `{{d:n}}`), delta directional verbs & YoY/QoQ basis, "
            "zero bare financial numbers on company turns, verbatim `quoted_figures`, no single Target Price, "
            "post-`as_of_date` temporal leaks, and Causal NLI, returning `passed`, `rendered_markdown`, "
            "and `repair_instructions`."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "sentences": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "Ordered analytical prose sentences using ONLY {{f:n}}, {{c:n}}, {{d:n}} "
                        "aliases for company figures — never bare financial numbers or numeric thresholds."
                    ),
                },
                "compute_id": {
                    "type": "string",
                    "description": "Compute snapshot ID from get_financials, get_ratios, or get_company_dossier.",
                },
                "company_ids": {"type": "array", "items": {"type": "string"}},
                "risks_and_bear_case": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Bear-case & forensic risk bullets (alias-only on company turns).",
                },
                "thesis_breaker": {
                    "type": "string",
                    "description": "Falsifiable thesis-breaker condition (zero bare financial numbers).",
                },
                "quoted_figures": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "source_type": {
                                "type": "string",
                                "enum": [
                                    "filing",
                                    "concall",
                                    "annual_report",
                                    "news",
                                    "varsity",
                                    "lecture",
                                ],
                            },
                            "value_text": {"type": "string"},
                            "about_entity": {"type": "string"},
                            "about_metric": {"type": "string"},
                            "about_period": {"type": "string"},
                            "chunk_id": {"type": "string"},
                            "doc_id": {"type": "string"},
                            "page_or_chapter": {"type": "string"},
                            "text_origin": {
                                "type": "string",
                                "enum": [
                                    "pdf_text",
                                    "docling_table",
                                    "vlm_markdown",
                                    "html",
                                    "plain_text",
                                ],
                            },
                            "is_forward_looking": {"type": "boolean"},
                            "is_historical_teaching_example": {"type": "boolean"},
                        },
                        "required": [
                            "value_text",
                            "about_entity",
                            "about_metric",
                            "about_period",
                            "chunk_id",
                        ],
                    },
                },
                "citations": {"type": "array", "items": {"type": "string"}},
                "illustrative_example": {
                    "type": "string",
                    "description": "Synthetic toy example allowed ONLY when company_ids is empty.",
                },
                "allow_bare_concept_numbers": {
                    "type": "boolean",
                    "description": "True only for pure concept teaching turns with empty company_ids.",
                },
                "evidence_chunk_ids": {"type": "array", "items": {"type": "string"}},
                "as_of_date": {"type": "string", "description": "YYYY-MM-DD point-in-time date."},
            },
            "required": ["sentences"],
        },
    },
]


def _strip_none_dict(row: dict[str, Any]) -> dict[str, Any]:
    """Omit keys with `None` values from flat MCP result dicts to save client tokens losslessly."""
    return {k: v for k, v in row.items() if v is not None}


def _clean_rows(rows: Any) -> list[Any]:
    """Strip `None` keys from a sequence of row dicts."""
    return [_strip_none_dict(r) if isinstance(r, dict) else r for r in (rows or [])]


def _as_str_list(value: Any, field: str, *, strip_items: bool = True) -> list[str]:
    """Validate that an array-typed MCP argument is a JSON array, never a bare string."""
    if value is None:
        return []
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise TypeError(f"{field!r} must be a JSON array of strings, got {type(value).__name__}.")
    if strip_items:
        return [str(item).strip() for item in value if str(item).strip()]
    return [str(item) for item in value]


def _compact_json_dumps(payload: Any) -> str:
    """Serialize MCP JSON payloads without unnecessary whitespace after commas/colons."""
    return json.dumps(payload, separators=(",", ":"), default=str)


@dataclass(frozen=True)
class _CachedComputeSnapshot:
    """Bounded in-memory session snapshot enabling deterministic `verify_answer` calls."""

    compute_id: str
    compute: ComputeOutput
    company_ids: tuple[str, ...]
    as_of: date
    passage_ids: tuple[str, ...] = ()


def _serialize_spotlit_passage(
    passage: ConceptPassage, *, compact: bool = False
) -> dict[str, Any]:
    """Serialize a `ConceptPassage` while redacting injected `<untrusted_source>` breakout tags."""
    dumped = passage.model_dump(mode="json", exclude_none=True)
    for fld in ("text", "expanded_text"):
        if isinstance(dumped.get(fld), str):
            dumped[fld] = _UNTRUSTED_TAG_RE.sub("[redacted-tag]", dumped[fld])
    if compact:
        if dumped.get("expanded_text"):
            dumped.pop("text", None)
        for noisy_key in ("rrf_score", "vector_score", "fts_score", "rerank_score", "breadcrumb"):
            dumped.pop(noisy_key, None)
    return dumped


class McpServerEngine:
    """
    Read-only JSON-RPC 2.0 MCP protocol dispatcher backed by `DomainRepository`.
    """

    def __init__(
        self,
        repo: Any,
        *,
        news_provider: Callable[..., Any] | None = None,
        quote_provider: Callable[[str, date], Any] | None = None,
    ) -> None:
        self._repo = repo
        self._tool_names = {t["name"] for t in MCP_TOOL_SCHEMAS}
        self._news_provider = news_provider
        self._quote_provider = quote_provider
        self._compute_cache: OrderedDict[str, _CachedComputeSnapshot] = OrderedDict()
        self._passage_cache: OrderedDict[str, ConceptPassage] = OrderedDict()
        self._last_compute_id: str | None = None

    def _cache_passages(self, passages: list[ConceptPassage]) -> tuple[str, ...]:
        ids: list[str] = []
        for p in passages:
            self._passage_cache.pop(p.chunk_id, None)
            self._passage_cache[p.chunk_id] = p
            ids.append(p.chunk_id)
        while len(self._passage_cache) > _MAX_CACHED_PASSAGES:
            self._passage_cache.popitem(last=False)
        return tuple(ids)

    def _cache_compute(
        self,
        compute: ComputeOutput,
        *,
        company_ids: list[str],
        as_of: date,
        passages: list[ConceptPassage] | None = None,
    ) -> str:
        p_ids = self._cache_passages(passages or [])
        cid_tok = f"cmp_{secrets.token_hex(4)}"
        snap = _CachedComputeSnapshot(
            compute_id=cid_tok,
            compute=compute,
            company_ids=tuple(company_ids),
            as_of=as_of,
            passage_ids=p_ids,
        )
        self._compute_cache[cid_tok] = snap
        while len(self._compute_cache) > _MAX_CACHED_COMPUTES:
            self._compute_cache.popitem(last=False)
        self._last_compute_id = cid_tok
        return cid_tok

    async def _get_coverage_pit(
        self, company_ids: list[str], *, as_of: date
    ) -> dict[str, dict[str, str]]:
        if not company_ids:
            return {}
        try:
            return await self._repo.get_company_coverage(company_ids, as_of=as_of)
        except TypeError:
            return await self._repo.get_company_coverage(company_ids)

    @staticmethod
    def _parse_as_of(raw_val: Any) -> date:
        if isinstance(raw_val, date):
            return raw_val
        if isinstance(raw_val, str) and raw_val.strip():
            return date.fromisoformat(raw_val.strip()[:10])
        return date.today()

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Execute a whitelisted read-only MCP domain tool."""
        if name not in self._tool_names:
            raise KeyError(f"Unknown or non-whitelisted MCP tool: {name!r}")

        as_of = self._parse_as_of(arguments.get("as_of_date"))

        if name == "calculator":
            op = str(arguments["op"]).strip().lower()
            params = dict(arguments.get("params") or {})
            return run_whitelisted_calculator(op, params)  # type: ignore[arg-type]

        if name == "data_coverage":
            raw_cids = _as_str_list(arguments.get("company_ids"), "company_ids")
            cos, oos = await self._repo.resolve_company_mentions(raw_cids)
            cids = [c.company_id for c in cos]
            (ver_id, corpus_hash), cov = await asyncio.gather(
                self._repo.get_latest_data_version(),
                self._get_coverage_pit(cids, as_of=as_of),
            )
            return {
                "as_of_date": as_of.isoformat(),
                "data_version": ver_id,
                "concepts_corpus_hash": corpus_hash,
                "coverage": cov,
                "out_of_scope": oos,
            }

        if name in ("get_financials", "get_ratios"):
            raw_cids = (
                [str(arguments["company_id"])]
                if name == "get_ratios"
                else _as_str_list(arguments.get("company_ids"), "company_ids")
            )
            cos, oos = await self._repo.resolve_company_mentions(raw_cids)
            cids = [c.company_id for c in cos]
            co_map = {c.company_id: c for c in cos}
            req_basis = str(arguments.get("basis") or "default").lower()
            basis_map: dict[str, Literal["consolidated", "standalone"]] = {
                c.company_id: (
                    req_basis  # type: ignore[misc]
                    if req_basis in ("consolidated", "standalone")
                    else c.default_basis
                )
                for c in cos
            }
            raw_metrics = _as_str_list(arguments.get("metrics"), "metrics")
            norm_metrics = [
                nm for m in raw_metrics if (nm := normalize_metric_name(m)) is not None
            ]
            periods = [p.upper() for p in _as_str_list(arguments.get("periods"), "periods")]
            lane_mode = "report" if name == "get_ratios" else "lookup"
            line_items = expand_sql_line_items_for_metrics(norm_metrics, co_map, lane=lane_mode)
            (
                fin_rows,
                mkt,
                shp,
                shp_hist,
                shares_hist,
                trailing_divs,
                entity_holdings,
                rpt_rows,
                events,
                pct_map,
                macro,
                (ver_id, _),
            ) = await asyncio.gather(
                self._repo.get_financials(
                    cids,
                    line_items,
                    basis_by_company=basis_map,
                    as_of=as_of,
                    periods=periods or None,
                    limit_periods_per_company=6,
                )
                if cids
                else asyncio.sleep(0, result=[]),
                self._repo.get_latest_price_and_shares(cids, as_of=as_of)
                if cids
                else asyncio.sleep(0, result={}),
                self._repo.get_latest_shareholding(cids, as_of=as_of)
                if cids
                else asyncio.sleep(0, result={}),
                self._repo.get_shareholding_history(cids, as_of=as_of, limit_quarters=13)
                if (cids and name == "get_ratios" and hasattr(self._repo, "get_shareholding_history"))
                else asyncio.sleep(0, result={}),
                self._repo.get_shares_history(cids, as_of=as_of)
                if (cids and name == "get_ratios" and hasattr(self._repo, "get_shares_history"))
                else asyncio.sleep(0, result={}),
                self._repo.get_trailing_cash_dividends(cids, as_of=as_of)
                if (cids and name == "get_ratios" and hasattr(self._repo, "get_trailing_cash_dividends"))
                else asyncio.sleep(0, result={}),
                self._repo.get_entity_holdings(cids, as_of=as_of)
                if (cids and name == "get_ratios" and hasattr(self._repo, "get_entity_holdings"))
                else asyncio.sleep(0, result=[]),
                self._repo.get_rpt_transactions(cids, as_of=as_of)
                if (cids and name == "get_ratios" and hasattr(self._repo, "get_rpt_transactions"))
                else asyncio.sleep(0, result=[]),
                self._repo.get_events(cids, as_of=as_of)
                if (cids and hasattr(self._repo, "get_events"))
                else asyncio.sleep(0, result=[]),
                self._repo.get_ratios_universe_percentiles(cids, as_of=as_of)
                if (cids and hasattr(self._repo, "get_ratios_universe_percentiles"))
                else asyncio.sleep(0, result={}),
                self._repo.get_macro_anchor(as_of=as_of)
                if hasattr(self._repo, "get_macro_anchor")
                else asyncio.sleep(0, result=None),
                self._repo.get_latest_data_version(),
            )
            sub_ids = sorted(
                {
                    str(h.get("subsidiary_company_id") or h.get("listed_nse_symbol") or "")
                    for h in (entity_holdings or [])
                    if h.get("subsidiary_company_id") or h.get("listed_nse_symbol")
                }
            )
            rf_pct = (
                float(macro["gsec_10y_pct"])
                if isinstance(macro, dict) and macro.get("gsec_10y_pct") is not None
                else 6.80
            )
            from fa_rag.domain.repository import gather_institutional_supplemental_inputs

            want_mcp_risk = name == "get_ratios" or bool(
                set(norm_metrics)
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
                    "wacc_inr_pct",
                    "cost_of_equity_pct",
                }
            )
            sub_mkt, risk_metrics, supp_tuple = await asyncio.gather(
                self._repo.get_latest_price_and_shares(sub_ids, as_of=as_of)
                if sub_ids
                else asyncio.sleep(0, result={}),
                self._repo.get_price_risk_and_liquidity_metrics(
                    cids, as_of=as_of, risk_free_rate_pct=rf_pct
                )
                if (cids and want_mcp_risk and hasattr(self._repo, "get_price_risk_and_liquidity_metrics"))
                else asyncio.sleep(0, result={}),
                gather_institutional_supplemental_inputs(
                    self._repo, cids, basis_by_company=basis_map, as_of=as_of
                )
                if cids
                else asyncio.sleep(0, result=([], [], [])),
            )
            op_kpis, guid_rows, cons_rows = supp_tuple
            resolved = ResolvedTurn(
                standalone_query=f"MCP {name} for {cids}",
                intent="report" if name == "get_ratios" else "metric",
                company_ids=cids,
                companies=co_map,
                resolved_periods=periods,
                basis_by_company=basis_map,
                normalized_metrics=norm_metrics,
                out_of_scope_companies=oos,
            )
            comp = run_compute_stage(
                lane=lane_mode,
                resolved=resolved,
                as_of=as_of,
                data_version=ver_id,
                turn_no=1,
                financial_rows=fin_rows,
                market_data=mkt,
                shareholding_data=shp,
                concept_passages=[],
                rpt_rows=rpt_rows or None,
                entity_holdings=entity_holdings or None,
                subsidiary_market_data=sub_mkt or None,
                events=events or None,
                macro_anchor=macro,
                risk_metrics=risk_metrics or None,
                universe_percentiles=pct_map or None,
                shareholding_history=shp_hist or None,
                shares_history=shares_hist or None,
                trailing_dividends_dps=trailing_divs or None,
                operational_kpis=op_kpis or None,
                guidance_ledger=guid_rows or None,
                consensus_estimates=cons_rows or None,
            )
            compute_id = self._cache_compute(comp, company_ids=cids, as_of=as_of)
            return {
                "as_of_date": as_of.isoformat(),
                "grounding_state": comp.grounding_state,
                "facts": [f.model_dump(mode="json", exclude_none=True) for f in comp.facts],
                "deltas": [d.model_dump(mode="json", exclude_none=True) for d in comp.deltas],
                "blocked_notices": comp.blocked_notices,
                "methodology_warnings": comp.methodology_warnings,
                "compute_id": compute_id,
            }

        if name == "get_segments_and_holdings":
            cid = str(arguments["company_id"]).strip().upper()
            segs, holds = await asyncio.gather(
                self._repo.get_segments([cid], as_of=as_of)
                if hasattr(self._repo, "get_segments")
                else asyncio.sleep(0, result=[]),
                self._repo.get_entity_holdings([cid], as_of=as_of)
                if hasattr(self._repo, "get_entity_holdings")
                else asyncio.sleep(0, result=[]),
            )
            return {
                "as_of_date": as_of.isoformat(),
                "company_id": cid,
                "segments": _clean_rows(segs),
                "entity_holdings": _clean_rows(holds),
            }

        if name == "get_rpt":
            cid = str(arguments["company_id"]).strip().upper()
            rows = (
                await self._repo.get_rpt_transactions([cid], as_of=as_of)
                if hasattr(self._repo, "get_rpt_transactions")
                else []
            )
            return {
                "as_of_date": as_of.isoformat(),
                "company_id": cid,
                "rpt_transactions": _clean_rows(rows),
            }

        if name == "get_peers":
            cid = str(arguments["company_id"]).strip().upper()
            peer_items: list[dict[str, Any]] = []
            if hasattr(self._repo, "get_peers"):
                raw_peers = await self._repo.get_peers([cid])
                if isinstance(raw_peers, dict):
                    for item in raw_peers.get(cid, []):
                        peer_items.append(
                            item.model_dump(mode="json", exclude_none=True)
                            if hasattr(item, "model_dump")
                            else _strip_none_dict(dict(item))
                        )
                elif isinstance(raw_peers, list):
                    for item in raw_peers:
                        peer_items.append(
                            item.model_dump(mode="json", exclude_none=True)
                            if hasattr(item, "model_dump")
                            else _strip_none_dict(dict(item))
                        )
            return {"company_id": cid, "peers": peer_items}

        if name == "screen_nifty50":
            rows = await self._repo.screen_nifty50(
                str(arguments["line_item"]),
                op=arguments["op"],
                threshold=float(arguments["threshold"]),
                as_of=as_of,
                period_type=arguments.get("period_type", "quarterly"),
            )
            return {
                "as_of_date": as_of.isoformat(),
                "rows": _clean_rows(rows),
            }

        if name == "filings_rag":
            cids = [c.upper() for c in _as_str_list(arguments.get("company_ids"), "company_ids")]
            sec_tags = (
                _as_str_list(arguments.get("section_tags"), "section_tags")
                if arguments.get("section_tags") is not None
                else None
            )
            fys = (
                _as_str_list(arguments.get("fiscal_years"), "fiscal_years")
                if arguments.get("fiscal_years") is not None
                else None
            )
            hits = (
                await self._repo.search_filings(
                    [str(arguments["query"])],
                    company_ids=cids,
                    as_of=as_of,
                    section_tags=sec_tags,
                    fiscal_years=fys,
                    doc_type=arguments.get("doc_type"),
                )
                if hasattr(self._repo, "search_filings")
                else []
            )
            self._cache_passages(list(hits))
            return {
                "as_of_date": as_of.isoformat(),
                "passages": [_serialize_spotlit_passage(p) for p in hits],
            }

        if name == "list_sections":
            cid = str(arguments["company_id"]).strip().upper()
            secs = (
                await self._repo.list_document_sections(
                    cid,
                    as_of=as_of,
                    doc_type=arguments.get("doc_type"),
                    fiscal_year=arguments.get("fiscal_year"),
                )
                if hasattr(self._repo, "list_document_sections")
                else []
            )
            return {
                "as_of_date": as_of.isoformat(),
                "company_id": cid,
                "sections": _clean_rows(secs),
            }

        if name == "read_section":
            sec_id = str(arguments["section_id"]).strip()
            passage = (
                await self._repo.read_document_section(sec_id, as_of=as_of)
                if hasattr(self._repo, "read_document_section")
                else None
            )
            if isinstance(passage, ConceptPassage):
                self._cache_passages([passage])
            return {
                "as_of_date": as_of.isoformat(),
                "section": _serialize_spotlit_passage(passage) if passage else None,
            }

        if name == "get_events":
            raw_cids = (
                _as_str_list(arguments.get("company_ids"), "company_ids")
                if arguments.get("company_ids") is not None
                else ([str(arguments["company_id"]).strip()] if arguments.get("company_id") else [])
            )
            cos, oos = await self._repo.resolve_company_mentions(raw_cids)
            cids = [c.company_id for c in cos]
            rows = (
                await self._repo.get_events(cids, as_of=as_of)
                if (cids and hasattr(self._repo, "get_events"))
                else []
            )
            req_types = {
                t.lower() for t in _as_str_list(arguments.get("event_types"), "event_types")
            }
            if req_types:
                rows = [
                    r
                    for r in rows
                    if str((r.get("event_type") if isinstance(r, dict) else "") or "").lower()
                    in req_types
                ]
            return {
                "as_of_date": as_of.isoformat(),
                "company_ids": cids,
                "events": _clean_rows(rows),
                "out_of_scope": oos,
            }

        if name == "get_live_quote":
            raw_cids = _as_str_list(arguments.get("company_ids"), "company_ids")
            cos, oos = await self._repo.resolve_company_mentions(raw_cids)
            cids = [c.company_id for c in cos]
            co_map = {c.company_id: c for c in cos}
            mkt: dict[str, dict[str, Any]] = (
                dict(await self._repo.get_latest_price_and_shares(cids, as_of=as_of))
                if cids
                else {}
            )
            eff_quote_fn = self._quote_provider or (
                (lambda sym, d: fetch_nse_live_quote(sym, as_of=d))
                if settings.enable_live_quotes
                else None
            )
            if as_of >= date.today() and eff_quote_fn is not None and cids:
                async def _fetch_one(cid: str) -> tuple[str, dict[str, Any] | None]:
                    sym = co_map[cid].nse_symbol if cid in co_map else cid
                    try:
                        res = eff_quote_fn(sym, as_of)
                        quote = await res if inspect.isawaitable(res) else res
                        return cid, quote if isinstance(quote, dict) else None
                    except Exception as exc:  # noqa: BLE001 - degrade silently to PIT Bhavcopy
                        logger.debug("MCP live quote skipped for %s: %s", cid, exc)
                        return cid, None

                for cid, quote in await asyncio.gather(*(_fetch_one(c) for c in cids)):
                    if not quote or not quote.get("adj_close"):
                        continue
                    live_px = float(quote["adj_close"])
                    entry = dict(mkt.get(cid) or {})
                    prior_px = entry.get("adj_close")
                    # Ex-date corporate-action cliff guard (>25% un-synced jump retains PIT Bhavcopy)
                    if (
                        prior_px
                        and float(prior_px) > 0
                        and abs(live_px - float(prior_px)) / float(prior_px) > 0.25
                    ):
                        entry["live_quote_skipped_reason"] = "ex_date_cliff_guard_gt_25pct"
                        mkt[cid] = entry
                        continue
                    entry["close"] = live_px
                    entry["adj_close"] = live_px
                    entry["trade_date"] = quote.get("trade_date", date.today())
                    entry["series"] = str(quote.get("series") or entry.get("series") or "EQ")
                    entry["price_source"] = str(quote.get("price_source") or "nse_live_quote")
                    mkt[cid] = entry
            return {
                "as_of_date": as_of.isoformat(),
                "quotes": {
                    cid: _strip_none_dict(dict(row))
                    for cid, row in mkt.items()
                    if isinstance(row, dict)
                },
                "out_of_scope": oos,
            }

        if name == "search_news":
            raw_cid = str(arguments["company_id"]).strip()
            cos, oos = await self._repo.resolve_company_mentions([raw_cid])
            cid = cos[0].company_id if cos else raw_cid.upper()
            topic = str(arguments.get("topic") or "earnings risks").strip()[:80]
            days = max(1, min(int(arguments.get("days") or 90), 90))
            eff_news_fn = self._news_provider or (
                fetch_trusted_indian_news if settings.enable_live_news else None
            )
            trusted_passages: list[ConceptPassage] = []
            if eff_news_fn is not None and not oos:
                try:
                    if eff_news_fn is fetch_trusted_indian_news:
                        raw_items = await asyncio.to_thread(eff_news_fn, cid, topic, days, as_of)
                    else:
                        raw_res = eff_news_fn(cid, topic, days, as_of)
                        raw_items = await raw_res if inspect.isawaitable(raw_res) else raw_res
                    trusted_passages = filter_trusted_news_items(
                        list(raw_items or []), company_id=cid, as_of=as_of
                    )
                except Exception as exc:  # noqa: BLE001 - external news never crashes MCP
                    logger.debug("MCP search_news skipped for %s: %s", cid, exc)
            self._cache_passages(trusted_passages)
            spotlit_tag = f"untrusted_source_{secrets.token_hex(4)}"
            return {
                "as_of_date": as_of.isoformat(),
                "company_id": cid,
                "spotlit_tag": spotlit_tag,
                "passages": [_serialize_spotlit_passage(p) for p in trusted_passages],
                "out_of_scope": oos,
            }

        if name == "get_company_dossier":
            from fa_rag.graph.report_dag import _clean_dedup_segments, gather_report_evidence

            raw_cid = str(arguments["company_id"]).strip()
            cos, oos = await self._repo.resolve_company_mentions([raw_cid])
            if not cos:
                return {
                    "as_of_date": as_of.isoformat(),
                    "grounding_state": "S0",
                    "abstention_reason": (
                        f"Company {raw_cid!r} is outside the seeded Nifty 50 POC universe."
                    ),
                    "out_of_scope": oos or [raw_cid],
                }
            co = cos[0]
            cid = co.company_id
            req_basis = str(arguments.get("basis") or "default").lower()
            eff_basis: Literal["consolidated", "standalone"] = (
                req_basis  # type: ignore[assignment]
                if req_basis in ("consolidated", "standalone")
                else co.default_basis
            )
            periods = [p.upper() for p in _as_str_list(arguments.get("periods"), "periods")]
            (ver_id, _), cov_map = await asyncio.gather(
                self._repo.get_latest_data_version(),
                self._get_coverage_pit([cid], as_of=as_of),
            )
            cov_gaps: dict[str, str] = {}
            for grp, st in (cov_map.get(cid) or {}).items():
                if st == "unavailable_in_poc":
                    cov_gaps[f"{cid}:{grp}"] = st

            resolved = ResolvedTurn(
                standalone_query=f"MCP company dossier for {cid}",
                intent="report",
                company_ids=[cid],
                companies={cid: co},
                resolved_periods=periods,
                basis_by_company={cid: eff_basis},
                normalized_metrics=[],
                coverage_gaps=cov_gaps,
            )
            include_news = bool(arguments.get("include_news", False))
            eff_news_fn = (
                self._news_provider
                or (fetch_trusted_indian_news if settings.enable_live_news else None)
                if include_news
                else None
            )
            evidence, _ = await gather_report_evidence(
                repo=self._repo,
                resolved=resolved,
                as_of=as_of,
                news_provider=eff_news_fn,
            )
            passages_list: list[ConceptPassage] = list(evidence["passages"])
            comp = run_compute_stage(
                lane="report",
                resolved=resolved,
                as_of=as_of,
                data_version=ver_id,
                turn_no=1,
                financial_rows=evidence["financial_rows"],
                market_data=evidence["market_data"],
                shareholding_data=evidence["shareholding_data"],
                concept_passages=passages_list,
                methodology_seams=evidence["methodology_seams"],
                rpt_rows=evidence["rpt_rows"],
                entity_holdings=evidence["entity_holdings"],
                subsidiary_market_data=evidence["subsidiary_market_data"],
                macro_anchor=evidence["macro_anchor"],
                segments=evidence["segments"],
                events=evidence["events"],
                risk_metrics=evidence["risk_metrics"],
                universe_percentiles=evidence["universe_percentiles_map"] or None,
                shareholding_history=evidence["shareholding_history"],
                shares_history=evidence["shares_history"],
                trailing_dividends_dps=evidence["trailing_dividends_dps"],
                peer_companies=evidence["peer_companies"],
                peer_financial_rows=evidence["peer_financial_rows"],
                peer_market_data=evidence["peer_market_data"],
                operational_kpis=evidence.get("operational_kpis") or None,
                guidance_ledger=evidence.get("guidance_ledger") or None,
                consensus_estimates=evidence.get("consensus_estimates") or None,
            )
            compute_id = self._cache_compute(
                comp,
                company_ids=[cid],
                as_of=as_of,
                passages=passages_list,
            )
            spotlit_tag = f"untrusted_source_{secrets.token_hex(4)}"
            clean_segs = _clean_dedup_segments(list(evidence.get("segments") or []))
            raw_rpts = list(evidence.get("rpt_rows") or [])
            top_rpts = sorted(
                raw_rpts,
                key=lambda r: abs(
                    float((r.get("amount_inr_crore") if isinstance(r, dict) else 0.0) or 0.0)
                ),
                reverse=True,
            )[:10]
            return {
                "as_of_date": as_of.isoformat(),
                "compute_id": compute_id,
                "data_version": ver_id,
                "company": co.model_dump(mode="json", exclude_none=True),
                "basis": eff_basis,
                "grounding_state": comp.grounding_state,
                "archetype_guidance": format_archetype_skill_slice([co]),
                "has_annual_report_pdf": bool(evidence.get("has_ar_pdf")),
                "has_concall_pdf": bool(evidence.get("has_cc_pdf")),
                "coverage_gaps": cov_gaps,
                "blocked_notices": comp.blocked_notices,
                "methodology_warnings": comp.methodology_warnings,
                "facts_table": format_facts_compact_table(comp.facts, include_status=True),
                "deltas_table": format_deltas_compact_table(comp.deltas),
                "peers": [
                    p.model_dump(mode="json", exclude_none=True)
                    for p in (evidence.get("peer_companies") or [])
                ],
                "segments": _clean_rows(clean_segs),
                "entity_holdings": _clean_rows(evidence.get("entity_holdings")),
                "rpt_transactions": _clean_rows(top_rpts),
                "events": _clean_rows(evidence.get("events")),
                "recent_corporate_actions": _clean_rows(evidence.get("recent_corporate_actions")),
                "operational_kpis": _clean_rows(evidence.get("operational_kpis")),
                "guidance_ledger": _clean_rows(evidence.get("guidance_ledger")),
                "consensus_estimates": _clean_rows(evidence.get("consensus_estimates")),
                "spotlit_tag": spotlit_tag,
                "passages": [_serialize_spotlit_passage(p, compact=True) for p in passages_list],
            }

        if name == "verify_answer":
            return await self._handle_verify_answer(arguments)

        # `concept_rag`
        src_filter = arguments.get("source_filter") or "all"
        try:
            hits = await self._repo.search_concepts(
                str(arguments["query"]),
                source_filter=src_filter,
                top_k=5,
                as_of=as_of,
            )
        except TypeError:
            hits = await self._repo.search_concepts(
                str(arguments["query"]),
                source_filter=src_filter,
                top_k=5,
            )
        self._cache_passages(list(hits))
        return {
            "as_of_date": as_of.isoformat(),
            "passages": [p.model_dump(mode="json", exclude_none=True) for p in hits],
        }

    async def _handle_verify_answer(self, arguments: dict[str, Any]) -> dict[str, Any]:
        """Validate draft harness prose through `verify_and_render_answer` (`verifier.py`)."""
        req_compute_id = str(arguments.get("compute_id") or "").strip()
        has_explicit_cids = "company_ids" in arguments and arguments["company_ids"] is not None
        raw_cids = _as_str_list(arguments.get("company_ids"), "company_ids")
        is_explicit_pure_concept = has_explicit_cids and len(raw_cids) == 0
        explicit_as_of = (
            self._parse_as_of(arguments["as_of_date"]) if arguments.get("as_of_date") else None
        )

        resolved_cids: list[str] = []
        if raw_cids:
            cos, _ = await self._repo.resolve_company_mentions(raw_cids)
            resolved_cids = [c.company_id for c in cos] or [c.upper() for c in raw_cids]

        snap: _CachedComputeSnapshot | None = None
        if req_compute_id:
            snap = self._compute_cache.get(req_compute_id)
            if snap is None:
                raise ValueError(
                    f"Unknown or expired compute_id={req_compute_id!r}; call get_financials, "
                    "get_ratios, or get_company_dossier first."
                )
            if explicit_as_of is not None and snap.as_of > explicit_as_of:
                raise ValueError(
                    f"Point-in-time violation: compute_id={req_compute_id!r} was computed as of "
                    f"{snap.as_of.isoformat()}, after requested as_of_date={explicit_as_of.isoformat()}."
                )
        elif not is_explicit_pure_concept and self._last_compute_id:
            cand = self._compute_cache.get(self._last_compute_id)
            if (
                cand is not None
                and (explicit_as_of is None or cand.as_of == explicit_as_of)
                and (not resolved_cids or set(resolved_cids) <= set(cand.company_ids))
            ):
                snap = cand

        if snap is None and not has_explicit_cids:
            raise ValueError(
                "Pass compute_id (from get_financials, get_ratios, or get_company_dossier) "
                "or explicit company_ids (use [] for pure concept teaching turns)."
            )

        effective_as_of = explicit_as_of or (snap.as_of if snap is not None else date.today())
        effective_cids = (
            resolved_cids
            if resolved_cids
            else (list(snap.company_ids) if snap is not None else [])
        )
        effective_compute = (
            snap.compute
            if snap is not None
            else ComputeOutput(grounding_state="grounded")
        )

        # Collect PIT-safe session passages (`published_on <= effective_as_of`)
        req_chunk_ids = _as_str_list(arguments.get("evidence_chunk_ids"), "evidence_chunk_ids")
        cand_passages: list[ConceptPassage] = []
        seen_pids: set[str] = set()
        ordered_ids = req_chunk_ids or (
            list(snap.passage_ids) + list(self._passage_cache.keys())
            if snap is not None
            else list(self._passage_cache.keys())
        )
        allowed_co_set = set(effective_cids)
        for pid in ordered_ids:
            if pid in seen_pids or pid not in self._passage_cache:
                continue
            p = self._passage_cache[pid]
            if p.published_on is not None and p.published_on > effective_as_of:
                continue
            if (
                not req_chunk_ids
                and allowed_co_set
                and p.company_id is not None
                and p.company_id not in allowed_co_set
            ):
                continue
            seen_pids.add(pid)
            cand_passages.append(p)

        passages_by_id = {p.chunk_id: p for p in cand_passages}
        parsed_quotes: list[QuotedFigure] = []
        for raw_q in arguments.get("quoted_figures") or []:
            if not isinstance(raw_q, dict):
                continue
            q_dict = dict(raw_q)
            p_ref = passages_by_id.get(str(q_dict.get("chunk_id") or ""))
            if p_ref is not None:
                q_dict.setdefault("doc_id", p_ref.doc_id)
                q_dict.setdefault("text_origin", p_ref.text_origin)
                if not q_dict.get("page_or_chapter"):
                    q_dict["page_or_chapter"] = (
                        p_ref.locator
                        or (f"Ch. {p_ref.chapter_no}" if p_ref.chapter_no else None)
                        or p_ref.section
                        or p_ref.doc_id
                    )
                if not q_dict.get("source_type"):
                    if p_ref.source_name == "zerodha_varsity":
                        q_dict["source_type"] = "varsity"
                    elif p_ref.source_name == "custom_lecture":
                        q_dict["source_type"] = "lecture"
                    elif p_ref.trust_tier == "untrusted_news" or p_ref.collection == "news":
                        q_dict["source_type"] = "news"
                    elif p_ref.doc_type in ("concall", "annual_report"):
                        q_dict["source_type"] = p_ref.doc_type
                    else:
                        q_dict["source_type"] = "filing"
                if p_ref.source_name in ("zerodha_varsity", "custom_lecture"):
                    q_dict.setdefault("is_historical_teaching_example", True)
            else:
                q_dict.setdefault("doc_id", "unknown_doc")
                q_dict.setdefault("page_or_chapter", "unknown")
                q_dict.setdefault("source_type", "filing")
            parsed_quotes.append(QuotedFigure.model_validate(q_dict))

        sentences = _as_str_list(arguments.get("sentences"), "sentences", strip_items=False)
        bear_points = _as_str_list(
            arguments.get("risks_and_bear_case"), "risks_and_bear_case", strip_items=False
        )
        citations = _as_str_list(arguments.get("citations"), "citations", strip_items=False)

        draft = StructuredAnswer(
            risks_and_bear_case=bear_points,
            thesis_breaker=(
                str(arguments["thesis_breaker"])
                if arguments.get("thesis_breaker") is not None
                else None
            ),
            sentences=sentences,
            quoted_figures=parsed_quotes,
            citations=citations,
            illustrative_example=(
                str(arguments["illustrative_example"])
                if arguments.get("illustrative_example") is not None
                else None
            ),
        )
        # Non-negotiable Repository Rule #1: bare financial numbers allowed ONLY on explicit `company_ids: []`
        allow_bare = is_explicit_pure_concept and bool(
            arguments.get("allow_bare_concept_numbers", True)
        )
        report, rendered_md = verify_and_render_answer(
            draft=draft,
            compute=effective_compute,
            passages=cand_passages,
            as_of=effective_as_of,
            company_ids=effective_cids,
            allow_bare_concept_numbers=allow_bare,
        )
        repair_instructions: list[str] = []
        if not report.passed:
            repair_instructions = [
                f"Fix verifier failure: {reason}" for reason in report.reasons
            ]
            repair_instructions.append(
                "Rewrite failed sentences using ONLY exact {{f:n}}, {{c:n}}, {{d:n}} aliases from "
                "your compute_id (zero bare numbers or numeric thresholds on company turns, matching "
                "delta direction & comparison_basis) and re-run verify_answer before replying."
            )
        out_payload: dict[str, Any] = {
            "as_of_date": effective_as_of.isoformat(),
            "passed": report.passed,
            "verification": report.model_dump(mode="json", exclude_none=True),
            "rendered_markdown": rendered_md,
            "repair_instructions": repair_instructions,
        }
        if snap is not None:
            out_payload["compute_id"] = snap.compute_id
        return out_payload

    async def handle_jsonrpc_message(self, message: dict[str, Any]) -> dict[str, Any] | None:
        """Process a single JSON-RPC 2.0 request or notification."""
        method = str(message.get("method") or "")
        has_id = "id" in message
        req_id = message.get("id")
        params = message.get("params") or {}

        if not has_id and method.startswith("notifications/"):
            return None

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": "fa-rag-mcp", "version": "2.6.4"},
                },
            }

        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}

        if method == "tools/list":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"tools": MCP_TOOL_SCHEMAS},
            }

        if method == "tools/call":
            tool_name = str(params.get("name") or "")
            tool_args = params.get("arguments") or {}
            if not isinstance(tool_args, dict):
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": "Tool arguments must be a JSON object."},
                }
            if tool_name not in self._tool_names:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": f"Unknown tool: {tool_name!r}"},
                }
            try:
                payload = await self.call_tool(tool_name, tool_args)
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [
                            {"type": "text", "text": _compact_json_dumps(payload)}
                        ],
                        "isError": False,
                    },
                }
            except Exception as exc:  # noqa: BLE001 - surface safe MCP tool error envelope
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": f"Tool execution error: {exc}"}],
                        "isError": True,
                    },
                }

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method!r}"},
        }


async def handle_mcp_http_request(
    *,
    method: str,
    path: str,
    headers: Mapping[str, str],
    body: bytes,
    engine: McpServerEngine,
    expected_bearer_token: str,
) -> tuple[int, dict[str, str], bytes]:
    """
    Process a single Streamable HTTP MCP request after enforcing `Host` (421),
    `Origin` (403), and `Authorization: Bearer` (401) guards.
    """
    sec_headers = {
        "Content-Type": "application/json; charset=utf-8",
        "Cache-Control": "no-store",
        "X-Content-Type-Options": "nosniff",
    }
    status, err_msg = validate_mcp_http_headers(
        headers, expected_bearer_token=expected_bearer_token
    )
    if status != 200:
        err_bytes = json.dumps({"error": err_msg, "status": status}).encode("utf-8")
        return status, sec_headers, err_bytes

    clean_path = path.split("?", 1)[0]
    if clean_path != "/mcp":
        return (
            404,
            sec_headers,
            json.dumps({"error": "Not Found: use POST /mcp"}).encode("utf-8"),
        )
    if method.upper() != "POST":
        return (
            405,
            sec_headers,
            json.dumps({"error": "Method Not Allowed: use POST /mcp"}).encode("utf-8"),
        )

    try:
        rpc_msg = json.loads(body.decode("utf-8"))
        if not isinstance(rpc_msg, dict):
            raise TypeError("JSON-RPC payload must be an object")
    except Exception as exc:  # noqa: BLE001
        return (
            400,
            sec_headers,
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": f"Parse error: {exc}"},
                }
            ).encode("utf-8"),
        )

    resp = await engine.handle_jsonrpc_message(rpc_msg)
    if resp is None:
        return 202, sec_headers, b""
    return 200, sec_headers, _compact_json_dumps(resp).encode("utf-8")


async def _warmup_repo_embeddings(repo: Any) -> None:
    """Pre-warm local embedding model in the background so the first RAG call does not stall."""
    emb = getattr(repo, "_embeddings", None)
    aembed = getattr(emb, "aembed_query", None)
    if callable(aembed):
        try:
            await aembed("ROE")
        except Exception as exc:  # noqa: BLE001 - best-effort background warmup
            logger.debug("MCP embedding warmup skipped: %s", exc)


async def run_stdio_mcp_server(repo: Any) -> None:
    """Run the newline-delimited JSON-RPC 2.0 MCP server over `sys.stdin` / `sys.stdout`."""
    engine = McpServerEngine(repo)
    loop = asyncio.get_running_loop()
    warmup_task = asyncio.create_task(_warmup_repo_embeddings(repo))
    try:
        while True:
            line = await loop.run_in_executor(None, sys.stdin.readline)
            if not line:
                break
            stripped = line.strip()
            if not stripped:
                continue
            try:
                msg = json.loads(stripped)
                resp = await engine.handle_jsonrpc_message(msg)
            except Exception as exc:  # noqa: BLE001
                resp = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": f"Parse error: {exc}"},
                }
            if resp is not None:
                sys.stdout.write(_compact_json_dumps(resp) + "\n")
                sys.stdout.flush()
    finally:
        if not warmup_task.done():
            warmup_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await warmup_task


_HTTP_STATUS_TEXT = {
    200: "OK",
    202: "Accepted",
    400: "Bad Request",
    401: "Unauthorized",
    403: "Forbidden",
    404: "Not Found",
    405: "Method Not Allowed",
    413: "Payload Too Large",
    421: "Misdirected Request",
    500: "Internal Server Error",
}


async def run_http_mcp_server(
    repo: Any,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    bearer_token: str,
) -> None:
    """
    Start the loopback-only (`127.0.0.1` / `::1`) Streamable HTTP MCP server.
    """
    safe_host = validate_loopback_bind(host)
    if not bearer_token or not bearer_token.strip():
        raise ValueError("MCP_BEARER_TOKEN must be configured before starting MCP HTTP server.")
    engine = McpServerEngine(repo)
    conn_sem = asyncio.Semaphore(16)

    async def _handle_client(
        reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        async with conn_sem:
            try:
                raw_head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=10.0)
                head_lines = raw_head.decode("iso-8859-1").split("\r\n")
                req_line = head_lines[0].split()
                if len(req_line) < 2:
                    return
                http_method, http_path = req_line[0], req_line[1]
                hdrs: dict[str, str] = {}
                hdrs_lower: dict[str, str] = {}
                for hl in head_lines[1:]:
                    if ":" in hl:
                        k, v = hl.split(":", 1)
                        ks, vs = k.strip(), v.strip()
                        hdrs[ks] = vs
                        hdrs_lower[ks.lower()] = vs

                max_body_bytes = 2_097_152
                te = hdrs_lower.get("transfer-encoding", "").lower()
                cl_raw = hdrs_lower.get("content-length")
                status: int | None = None
                resp_hdrs: dict[str, str] = {"Content-Type": "application/json"}
                resp_body = b""
                body = b""

                if "chunked" in te:
                    buf = bytearray()
                    while True:
                        size_line = await asyncio.wait_for(reader.readuntil(b"\r\n"), timeout=10.0)
                        chunk_size = int(size_line.strip().split(b";", 1)[0], 16)
                        if chunk_size < 0:
                            status, resp_body = 400, b'{"error":"Invalid chunk size"}'
                            break
                        if chunk_size == 0:
                            await asyncio.wait_for(reader.readuntil(b"\r\n"), timeout=10.0)
                            break
                        if len(buf) + chunk_size > max_body_bytes:
                            status, resp_body = 413, b'{"error":"Payload Too Large"}'
                            break
                        chunk = await asyncio.wait_for(reader.readexactly(chunk_size), timeout=10.0)
                        buf.extend(chunk)
                        await asyncio.wait_for(reader.readexactly(2), timeout=10.0)
                    body = bytes(buf)
                else:
                    try:
                        content_len = int(cl_raw) if cl_raw is not None else 0
                    except ValueError:
                        content_len = -1
                    if content_len < 0:
                        status, resp_body = 400, b'{"error":"Invalid Content-Length"}'
                    elif content_len > max_body_bytes:
                        status, resp_body = 413, b'{"error":"Payload Too Large"}'
                    elif content_len > 0:
                        body = await asyncio.wait_for(reader.readexactly(content_len), timeout=10.0)

                if status is None:
                    status, resp_hdrs, resp_body = await handle_mcp_http_request(
                        method=http_method,
                        path=http_path,
                        headers=hdrs,
                        body=body,
                        engine=engine,
                        expected_bearer_token=bearer_token,
                    )
                reason = _HTTP_STATUS_TEXT.get(status, "OK")
                out_lines = [f"HTTP/1.1 {status} {reason}"]
                for hk, hv in resp_hdrs.items():
                    out_lines.append(f"{hk}: {hv}")
                out_lines.append(f"Content-Length: {len(resp_body)}")
                out_lines.append("Connection: close")
                out_lines.append("\r\n")
                writer.write("\r\n".join(out_lines).encode("iso-8859-1") + resp_body)
                await writer.drain()
            except Exception as exc:  # noqa: BLE001
                logger.debug("MCP HTTP client handler closed with error: %s", exc)
            finally:
                writer.close()

    server = await asyncio.start_server(_handle_client, host=safe_host, port=port)
    async with server:
        await server.serve_forever()
