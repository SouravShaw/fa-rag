"""
Shared async PostgreSQL 16 domain repository and hybrid `concepts` retriever (Phase 1).

Design invariants (v2.6):
- **Single source of truth for SQL:** Every query enforces point-in-time safety
  (`available_from <= :as_of`, `trade_date <= :as_of`, `published_on <= :as_of`).
- **Mutable-identifier crosswalk:** `resolve_company_mentions` searches `companies`,
  `company_aliases`, and `entity_identifier_crosswalk` (so `"Zomato"` resolves to
  `ETERNAL` and `"Tata Motors"` / `"TATAMOTORS"` resolves to `TMPV`).
- **Hybrid `concepts` RAG (`search_concepts`):** Combines version-guarded `pgvector`
  cosine search (`chunk_embeddings` locked to `embedding_model` +
  `embedding_version`) with weighted `search_tsv` FTS via Reciprocal Rank
  Fusion (RRF), deduplicates by `COALESCE(parent_id, chunk_id)`, expands narrative hits
  to `[child-1, child, child+1]` via `chunk_seq` (full parent for `table` chunks), and
  caches results in-memory keyed by `(normalized_query, concepts_corpus_hash, source_filter)`.
"""

from __future__ import annotations

import asyncio
import json
import math
import re
import time
from collections import OrderedDict, defaultdict
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import date, timedelta
from typing import Any, Literal, Self

import psycopg
from langchain_core.embeddings import Embeddings
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from fa_rag.config import settings
from fa_rag.domain.models import CompanyInfo, ConceptPassage
from fa_rag.domain.reranker import HttpApiCrossEncoder, RerankerProtocol, build_reranker
from fa_rag.ingestion.chunking import estimate_tokens, extract_kw_tokens
from fa_rag.ingestion.embedder import embed_query_text

_FTS_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "between", "by", "can", "compare",
        "define", "describe", "detail", "details", "difference", "do", "does", "explain",
        "for", "from", "how", "i", "in", "is", "it", "its", "me", "meaning", "of", "on",
        "or", "please", "should", "show", "tell", "that", "the", "this", "to", "vs",
        "versus", "was", "what", "when", "where", "which", "who", "why", "with", "you",
    }
)


def _build_relaxed_or_tsquery(query: str) -> str:
    """
    Build a safe PostgreSQL `to_tsquery` OR string from meaningful content words so
    conversational phrasings (e.g. 'Explain the DuPont model in detail') still match
    chunks even when implicit-AND `websearch_to_tsquery` misses filler words.

    Caps at 10 deduplicated non-stopword tokens (`>= 2` chars) to keep `ts_rank_cd` fast.

    Example:
        >>> _build_relaxed_or_tsquery("Explain the DuPont model in detail")
        'dupont | model'
    """
    tokens = re.findall(r"[a-zA-Z0-9]+", query.lower())
    meaningful: list[str] = []
    seen: set[str] = set()
    for t in tokens:
        if len(t) >= 2 and t not in _FTS_STOPWORDS and t not in seen:
            seen.add(t)
            meaningful.append(t)
    return " | ".join(meaningful[:10])


class DomainRepository:
    """
    Async PostgreSQL 16 domain repository serving LangGraph, CLI, FastAPI & MCP.

    Supports shared `psycopg_pool.AsyncConnectionPool` injection (recommended for FastAPI
    and multi-query turns) with least-privilege read-only DSN separation for read paths.
    """

    def __init__(
        self,
        dsn: str | None = None,
        *,
        embeddings: Embeddings | None = None,
        reranker: RerankerProtocol | None = None,
        strict_readonly: bool = False,
        read_pool: AsyncConnectionPool[Any] | None = None,
        write_pool: AsyncConnectionPool[Any] | None = None,
    ) -> None:
        self._dsn = dsn
        self._embeddings = embeddings
        self._reranker = reranker or build_reranker()
        self._strict_readonly = strict_readonly
        self._read_pool = read_pool
        self._write_pool = write_pool
        self._owns_pools = False
        # Bounded LRU hash-invalidated cache for `Learn` concept retrieval
        self._concepts_cache: OrderedDict[tuple[str, str, str, str], list[ConceptPassage]] = OrderedDict()
        # Cached alias lookup map keyed by `data_version`
        self._alias_cache: tuple[str, dict[str, str]] | None = None
        # Short monotonic TTL cache for `data_versions` so cache hits avoid live DB round-trips
        self._version_cache: tuple[float, tuple[str, str]] | None = None

    def _get_dsn(self, *, readonly: bool = False) -> str:
        """
        Resolve the PostgreSQL DSN: explicit `dsn` override -> least-privilege
        `database_readonly_url` when `readonly=True` -> primary `database_url`.
        """
        if self._dsn:
            return self._dsn
        if readonly and settings.database_readonly_url is not None:
            return settings.require_database_url(readonly=True)
        return settings.require_database_url(readonly=False)

    @property
    def is_strict_readonly(self) -> bool:
        """Whether this repository enforces engine-level and application-level read-only access."""
        return self._strict_readonly

    async def __aenter__(self) -> Self:
        read_dsn = self._get_dsn(readonly=True)
        read_kwargs: dict[str, Any] = {"autocommit": True, "row_factory": dict_row}
        if "connect_timeout" not in read_dsn:
            read_kwargs["connect_timeout"] = 5
        if self._strict_readonly:
            read_kwargs["options"] = "-c default_transaction_read_only=on"
        if self._read_pool is None:
            self._read_pool = AsyncConnectionPool(
                conninfo=read_dsn,
                min_size=1,
                max_size=16,
                kwargs=read_kwargs,
                open=False,
            )
            try:
                await self._read_pool.open(wait=True, timeout=8.0)
            except Exception as exc:
                await self._read_pool.close()
                self._read_pool = None
                raise RuntimeError(
                    f"Failed to open PostgreSQL read pool ({type(exc).__name__}). "
                    "If using `DATABASE_READONLY_URL` (`fa_rag_ro`), run `uv run fa-rag init-db` "
                    "to sync the read-only role password and grants (and verify `docker compose up -d`)."
                ) from exc
            self._owns_pools = True
        if self._write_pool is None and not self._strict_readonly:
            write_dsn = self._get_dsn(readonly=False)
            if read_dsn == write_dsn:
                self._write_pool = self._read_pool
            else:
                write_kwargs: dict[str, Any] = {"autocommit": True, "row_factory": dict_row}
                if "connect_timeout" not in write_dsn:
                    write_kwargs["connect_timeout"] = 5
                self._write_pool = AsyncConnectionPool(
                    conninfo=write_dsn,
                    min_size=1,
                    max_size=4,
                    kwargs=write_kwargs,
                    open=False,
                )
                await self._write_pool.open(wait=True, timeout=8.0)
        return self

    async def aclose(self) -> None:
        """Close internally managed connection pools cleanly."""
        if self._owns_pools:
            if self._write_pool is not None and self._write_pool is not self._read_pool:
                await self._write_pool.close()
            if self._read_pool is not None:
                await self._read_pool.close()
            self._read_pool = None
            self._write_pool = None
            self._owns_pools = False

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()

    @asynccontextmanager
    async def _connection(self, *, write: bool = False) -> AsyncIterator[psycopg.AsyncConnection[Any]]:
        """Borrow a pooled connection when available, or open a short-lived fallback connection."""
        if write and self._strict_readonly:
            raise PermissionError(
                "Write operations are disabled on strict_readonly DomainRepository (MCP read-only boundary)."
            )
        pool = self._write_pool if write else self._read_pool
        if pool is not None:
            async with pool.connection() as conn:
                yield conn
            return
        conn_kwargs: dict[str, Any] = {
            "autocommit": True,
            "row_factory": dict_row,
        }
        if self._strict_readonly:
            conn_kwargs["options"] = "-c default_transaction_read_only=on"
        async with await psycopg.AsyncConnection.connect(
            self._get_dsn(readonly=not write),
            **conn_kwargs,
        ) as conn:
            yield conn

    async def get_latest_data_version(self) -> tuple[str, str]:
        """Return `(version_id, concepts_corpus_hash)` from `data_versions` (30s TTL cached)."""
        now = time.monotonic()
        if self._version_cache is not None and (now - self._version_cache[0]) < 30.0:
            return self._version_cache[1]
        async with self._connection() as conn, conn.cursor() as cur:
            await cur.execute(
                """
                SELECT version_id, COALESCE(concepts_corpus_hash, '') AS concepts_corpus_hash
                FROM data_versions
                ORDER BY loaded_at DESC
                LIMIT 1
                """
            )
            row = await cur.fetchone()
            val = (
                (str(row["version_id"]), str(row["concepts_corpus_hash"]))
                if row
                else ("v2.6-unversioned", "")
            )
            self._version_cache = (now, val)
            return val

    async def list_all_companies(self) -> list[CompanyInfo]:
        """Return all seeded companies from `companies`."""
        async with self._connection() as conn, conn.cursor() as cur:
            await cur.execute(
                """
                SELECT company_id, name, nse_symbol, sector, industry, company_type,
                       taxonomy_type, analysis_archetype, default_basis,
                       has_listed_subsidiaries, has_nbfc_subsidiary, status
                FROM companies
                ORDER BY company_id
                """
            )
            rows = await cur.fetchall()
            return [CompanyInfo.model_validate(r) for r in rows]

    async def _get_alias_lookup_map_internal(self, *, as_of: date | None = None) -> dict[str, str]:
        version_id, _ = await self.get_latest_data_version()
        if as_of is None and self._alias_cache is not None and self._alias_cache[0] == version_id:
            return self._alias_cache[1]
        mapping: dict[str, str] = {}
        async with self._connection() as conn, conn.cursor() as cur:
            # 1. Historical & active crosswalk first (ordered oldest -> newest, active NULLS LAST)
            if as_of is not None:
                await cur.execute(
                    """
                    SELECT id_value, company_id
                    FROM entity_identifier_crosswalk
                    WHERE id_type IN ('nse_symbol', 'isin', 'bse_code')
                      AND effective_from <= %s
                    ORDER BY effective_to NULLS LAST, effective_from ASC
                    """,
                    (as_of,),
                )
            else:
                await cur.execute(
                    """
                    SELECT id_value, company_id
                    FROM entity_identifier_crosswalk
                    WHERE id_type IN ('nse_symbol', 'isin', 'bse_code')
                    ORDER BY effective_to NULLS LAST, effective_from ASC
                    """
                )
            for r in await cur.fetchall():
                mapping[str(r["id_value"]).strip().lower()] = str(r["company_id"])

            # 2. Explicit curated aliases
            await cur.execute("SELECT alias, company_id FROM company_aliases ORDER BY company_id")
            for r in await cur.fetchall():
                mapping[str(r["alias"]).strip().lower()] = str(r["company_id"])

            # 3. Canonical active `companies` rows always win on tie
            await cur.execute("SELECT company_id, nse_symbol, name FROM companies ORDER BY company_id")
            for r in await cur.fetchall():
                cid = str(r["company_id"])
                mapping[cid.lower()] = cid
                mapping[str(r["nse_symbol"]).lower()] = cid
                mapping[str(r["name"]).lower()] = cid

        if as_of is None:
            self._alias_cache = (version_id, mapping)
        return mapping

    async def get_alias_lookup_map(self, *, as_of: date | None = None) -> dict[str, str]:
        """
        Return a lowercased lookup map of every company ID, NSE symbol, official name,
        alias, and historical `entity_identifier_crosswalk` symbol -> canonical `company_id`.

        Active symbols from `companies` take strict precedence over historical crosswalk rows,
        and when `as_of` is supplied, crosswalk entries respect `effective_from <= as_of`.
        """
        return dict(await self._get_alias_lookup_map_internal(as_of=as_of))

    async def resolve_company_mentions(
        self,
        mentions: list[str],
    ) -> tuple[list[CompanyInfo], list[str]]:
        """
        Resolve raw user/LLM company mentions against `companies`, `company_aliases`,
        and `entity_identifier_crosswalk`. Returns `(resolved_companies, out_of_scope)`.

        Preserves mention order while deduplicating resolved `company_id`s, and strips
        common corporate suffixes (`Limited`, `Ltd`, `Inc`, `Corp`) as a fallback.

        Example:
            >>> # resolved, oos = await repo.resolve_company_mentions(["Zomato", "Acme"])
            >>> # resolved -> [CompanyInfo(company_id="ETERNAL", ...)], oos -> ["Acme"]
        """
        if not mentions:
            return [], []

        alias_map = await self._get_alias_lookup_map_internal()
        resolved_ids: list[str] = []
        seen: set[str] = set()
        out_of_scope: list[str] = []

        for raw in mentions:
            clean = raw.strip()
            if not clean:
                continue
            key = clean.lower()
            cid = alias_map.get(key)
            if cid is None:
                # Strip trailing corporate suffixes ("Ltd", "Limited", "India") and retry
                trimmed = re.sub(r"\b(limited|ltd\.?|inc\.?|corp\.?)\b", "", key).strip()
                cid = alias_map.get(trimmed)
            if cid is not None:
                if cid not in seen:
                    seen.add(cid)
                    resolved_ids.append(cid)
            else:
                out_of_scope.append(clean)

        if not resolved_ids:
            return [], out_of_scope

        async with self._connection() as conn, conn.cursor() as cur:
            await cur.execute(
                """
                SELECT company_id, name, nse_symbol, sector, industry, company_type,
                       taxonomy_type, analysis_archetype, default_basis,
                       has_listed_subsidiaries, has_nbfc_subsidiary, status
                FROM companies
                WHERE company_id = ANY(%s)
                """,
                (resolved_ids,),
            )
            by_id = {str(r["company_id"]): CompanyInfo.model_validate(r) for r in await cur.fetchall()}

        ordered = [by_id[cid] for cid in resolved_ids if cid in by_id]
        return ordered, out_of_scope

    async def get_company_coverage(
        self,
        company_ids: list[str],
        *,
        as_of: date | None = None,
    ) -> dict[str, dict[str, str]]:
        """
        Return latest coverage status per `(company_id -> {metric_group: status})`.

        When `as_of` is supplied, dynamically verifies `documents.published_on <= as_of`
        for `annual_report_pdf` and `concall_pdf` so historical back-dated reports never
        bypass Section 3's Qualitative S0 gate using future PDFs ([MEDIUM-3]).
        """
        if not company_ids:
            return {}
        cov: dict[str, dict[str, str]] = defaultdict(dict)
        async with self._connection() as conn, conn.cursor() as cur:
            await cur.execute(
                """
                SELECT DISTINCT ON (company_id, metric_group)
                       company_id, metric_group, status
                FROM metric_coverage_matrix
                WHERE company_id = ANY(%s)
                ORDER BY company_id, metric_group, updated_at DESC
                """,
                (company_ids,),
            )
            for r in await cur.fetchall():
                cov[str(r["company_id"])][str(r["metric_group"])] = str(r["status"])

            if as_of is not None:
                await cur.execute(
                    """
                    SELECT company_id, doc_type
                    FROM documents
                    WHERE company_id = ANY(%s)
                      AND doc_type IN ('annual_report', 'concall')
                      AND published_on <= %s
                    GROUP BY company_id, doc_type
                    """,
                    (company_ids, as_of),
                )
                pit_pdfs: dict[str, set[str]] = defaultdict(set)
                for r in await cur.fetchall():
                    pit_pdfs[str(r["company_id"])].add(str(r["doc_type"]))
                for cid in company_ids:
                    if cov[cid].get("annual_report_pdf") == "reported" and "annual_report" not in pit_pdfs[cid]:
                        cov[cid]["annual_report_pdf"] = "unavailable_in_poc"
                    if cov[cid].get("concall_pdf") == "reported" and "concall" not in pit_pdfs[cid]:
                        cov[cid]["concall_pdf"] = "unavailable_in_poc"
        return dict(cov)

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
        """
        Fetch point-in-time (`available_from <= :as_of`) canonical `financials` rows
        respecting each company's resolved `basis` (`bank -> standalone`, `nbfc/c&i -> consolidated`).

        Uses `DISTINCT ON (period, period_type, line_item)` ordered by `version DESC,
        available_from DESC` so restatements supersede earlier filings as of `as_of`, and
        overlays `pit_adjusted_per_share(as_of)` for `unit == 'inr_per_share'` rows.
        """
        if not company_ids or not line_items:
            return []

        bases = [basis_by_company.get(cid, "consolidated") for cid in company_ids]
        async with self._connection() as conn, conn.cursor() as cur:
            if periods:
                await cur.execute(
                    """
                    WITH targets AS (
                        SELECT company_id, basis
                        FROM UNNEST(%s::text[], %s::text[]) AS t(company_id, basis)
                    )
                    SELECT DISTINCT ON (f.company_id, f.period, f.period_type, f.line_item)
                           f.company_id, f.period, f.period_type, f.period_end, f.period_months,
                           f.basis, f.statement, f.line_item, f.value_inr_crore::float8 AS value,
                           f.unit, f.derived_source, f.accounting_standard, f.share_basis_date,
                           f.source_doc_id, f.available_from
                    FROM financials f
                    JOIN targets t
                      ON t.company_id = f.company_id AND t.basis = f.basis
                    WHERE f.line_item = ANY(%s)
                      AND f.period = ANY(%s)
                      AND f.available_from <= %s
                    ORDER BY f.company_id, f.period, f.period_type, f.line_item,
                             f.version DESC, f.available_from DESC
                    """,
                    (company_ids, bases, line_items, periods, as_of),
                )
            else:
                # Fetch most recent available periods PARTITIONED by `(company_id, period_type)`
                # in a single batched query so quarterly (5Q) and annual (5Y) never crowd each other out.
                await cur.execute(
                    """
                    WITH targets AS (
                        SELECT company_id, basis
                        FROM UNNEST(%s::text[], %s::text[]) AS t(company_id, basis)
                    ),
                    distinct_periods AS (
                        SELECT DISTINCT
                               f.company_id,
                               f.basis,
                               f.period,
                               f.period_type,
                               f.period_end
                        FROM financials f
                        JOIN targets t
                          ON t.company_id = f.company_id AND t.basis = f.basis
                        WHERE f.line_item = ANY(%s)
                          AND f.available_from <= %s
                    ),
                    ranked_periods AS (
                        SELECT company_id,
                               basis,
                               period,
                               period_type,
                               period_end,
                               ROW_NUMBER() OVER (
                                   PARTITION BY company_id, period_type
                                   ORDER BY period_end DESC
                               ) AS rn
                        FROM distinct_periods
                    )
                    SELECT DISTINCT ON (f.company_id, f.period, f.period_type, f.line_item)
                           f.company_id, f.period, f.period_type, f.period_end, f.period_months,
                           f.basis, f.statement, f.line_item, f.value_inr_crore::float8 AS value,
                           f.unit, f.derived_source, f.accounting_standard, f.share_basis_date,
                           f.source_doc_id, f.available_from
                    FROM financials f
                    JOIN ranked_periods rp
                      ON rp.company_id = f.company_id
                     AND rp.basis = f.basis
                     AND rp.period = f.period
                     AND rp.period_type = f.period_type
                    WHERE rp.rn <= %s
                      AND f.line_item = ANY(%s)
                      AND f.available_from <= %s
                    ORDER BY f.company_id, f.period, f.period_type, f.line_item,
                             f.version DESC, f.available_from DESC
                    """,
                    (
                        company_ids,
                        bases,
                        line_items,
                        as_of,
                        limit_periods_per_company,
                        line_items,
                        as_of,
                    ),
                )
            results = [dict(r) for r in await cur.fetchall()]

            # Overlay split/bonus-adjusted per-share values in one batched query
            # (respecting `share_basis_date` and excluding demerger `price_adj_multiplier`).
            if any(r.get("unit") == "inr_per_share" for r in results):
                await cur.execute(
                    """
                    SELECT ps.company_id, ps.basis, ps.period, ps.period_type, ps.line_item,
                           ps.adjusted_value::float8 AS adjusted_value
                    FROM pit_adjusted_per_share(%s) ps
                    JOIN UNNEST(%s::text[], %s::text[]) AS t(company_id, basis)
                      ON t.company_id = ps.company_id AND t.basis = ps.basis
                    WHERE ps.line_item = ANY(%s)
                    """,
                    (as_of, company_ids, bases, line_items),
                )
                adj_map = {
                    (
                        str(ar["company_id"]),
                        str(ar["basis"]),
                        str(ar["period"]),
                        str(ar["period_type"]),
                        str(ar["line_item"]),
                    ): ar["adjusted_value"]
                    for ar in await cur.fetchall()
                }
                for r in results:
                    if r.get("unit") == "inr_per_share":
                        adj_val = adj_map.get(
                            (
                                str(r["company_id"]),
                                str(r["basis"]),
                                str(r["period"]),
                                str(r["period_type"]),
                                str(r["line_item"]),
                            )
                        )
                        if adj_val is not None:
                            r["value"] = adj_val
        return results

    async def get_latest_price_and_shares(
        self,
        company_ids: list[str],
        *,
        as_of: date,
    ) -> dict[str, dict[str, Any]]:
        """
        Fetch latest point-in-time adjusted close price (`pit_adjusted_prices`) and
        inversely split-adjusted issued shares (`pit_adjusted_shares`) per company.

        Why separate DB functions: `pit_adjusted_prices` applies both split/bonus and
        demerger `price_adj_multiplier`, whereas `pit_adjusted_shares` applies only
        inverse split/bonus ratios (never demerger price multipliers).
        """
        if not company_ids:
            return {}
        out: dict[str, dict[str, Any]] = {}
        async with self._connection() as conn, conn.cursor() as cur:
            # Select latest raw price per company FIRST, then apply PIT corporate-action
            # adjustment only to those N rows (matches `pit_adjusted_prices` without full-history scan).
            await cur.execute(
                """
                WITH latest_raw AS (
                    SELECT DISTINCT ON (company_id)
                           company_id, trade_date, close,
                           COALESCE(series, 'EQ') AS series,
                           turnover_inr_crore::float8 AS turnover_inr_crore
                    FROM prices
                    WHERE company_id = ANY(%s)
                      AND trade_date <= %s
                    ORDER BY company_id, trade_date DESC
                )
                SELECT p.company_id, p.trade_date,
                       (p.close * COALESCE(ca.factor, 1.0))::float8 AS adj_close,
                       p.series, p.turnover_inr_crore
                FROM latest_raw p
                LEFT JOIN LATERAL (
                    SELECT EXP(SUM(LN(c.split_bonus_factor * c.price_adj_multiplier)))::NUMERIC AS factor
                    FROM corporate_actions c
                    WHERE c.company_id = p.company_id
                      AND c.ex_date > p.trade_date
                      AND c.ex_date <= %s
                      AND c.action_type <> 'dividend'
                ) ca ON TRUE
                """,
                (company_ids, as_of, as_of),
            )
            prices_by_co = {r["company_id"]: r for r in await cur.fetchall()}

            await cur.execute(
                """
                SELECT company_id, as_of_date,
                       adjusted_shares_crore::float8 AS adjusted_shares_crore,
                       available_from
                FROM pit_adjusted_shares(%s)
                WHERE company_id = ANY(%s)
                """,
                (as_of, company_ids),
            )
            shares_by_co = {r["company_id"]: r for r in await cur.fetchall()}

            for cid in company_ids:
                p_row = prices_by_co.get(cid)
                s_row = shares_by_co.get(cid)
                if p_row or s_row:
                    out[cid] = {
                        "trade_date": p_row["trade_date"] if p_row else None,
                        "adj_close": p_row["adj_close"] if p_row else None,
                        "series": p_row.get("series", "EQ") if p_row else "EQ",
                        "turnover_inr_crore": p_row.get("turnover_inr_crore") if p_row else None,
                        "shares_as_of": s_row["as_of_date"] if s_row else None,
                        "adjusted_shares_crore": (
                            s_row["adjusted_shares_crore"] if s_row else None
                        ),
                        "shares_source_doc_id": None,
                        "shares_available_from": s_row["available_from"] if s_row else None,
                    }
        return out

    async def get_latest_shareholding(
        self,
        company_ids: list[str],
        *,
        as_of: date,
    ) -> dict[str, dict[str, Any]]:
        """Fetch latest PIT quarterly Reg-31 shareholding rows (`available_from <= :as_of`)."""
        if not company_ids:
            return {}
        out: dict[str, dict[str, Any]] = {}
        async with self._connection() as conn, conn.cursor() as cur:
            await cur.execute(
                """
                SELECT DISTINCT ON (company_id)
                       company_id, quarter,
                       promoter_pct::float8 AS promoter_pct,
                       pledged_pct::float8 AS pledged_pct,
                       fii_pct::float8 AS fii_pct,
                       dii_pct::float8 AS dii_pct,
                       public_pct::float8 AS public_pct,
                       source_doc_id, available_from
                FROM shareholding
                WHERE company_id = ANY(%s)
                  AND available_from <= %s
                ORDER BY company_id,
                         (CASE WHEN quarter ~ '^Q[1-4]FY[0-9]{2,4}$'
                               THEN (SUBSTRING(quarter FROM 'FY([0-9]+)')::int * 10
                                     + SUBSTRING(quarter FROM '^Q([1-4])')::int)
                               ELSE 0 END) DESC,
                         available_from DESC,
                         version DESC
                """,
                (company_ids, as_of),
            )
            for r in await cur.fetchall():
                out[str(r["company_id"])] = dict(r)
        return out

    async def get_shareholding_history(
        self,
        company_ids: list[str],
        *,
        as_of: date,
        limit_quarters: int = 13,
    ) -> dict[str, list[dict[str, Any]]]:
        """Fetch PIT multi-quarter Reg-31 shareholding history (newest -> oldest) for 3Y pledge deltas."""
        if not company_ids:
            return {}
        out: dict[str, list[dict[str, Any]]] = defaultdict(list)
        async with self._connection() as conn, conn.cursor() as cur:
            await cur.execute(
                """
                WITH dedup AS (
                    SELECT DISTINCT ON (company_id, quarter)
                           company_id, quarter,
                           promoter_pct::float8 AS promoter_pct,
                           pledged_pct::float8 AS pledged_pct,
                           fii_pct::float8 AS fii_pct,
                           dii_pct::float8 AS dii_pct,
                           public_pct::float8 AS public_pct,
                           source_doc_id, available_from
                    FROM shareholding
                    WHERE company_id = ANY(%s)
                      AND available_from <= %s
                    ORDER BY company_id, quarter, available_from DESC, version DESC
                ),
                ranked AS (
                    SELECT *,
                           ROW_NUMBER() OVER (
                               PARTITION BY company_id
                               ORDER BY (CASE WHEN quarter ~ '^Q[1-4]FY[0-9]{2,4}$'
                                              THEN (SUBSTRING(quarter FROM 'FY([0-9]+)')::int * 10
                                                    + SUBSTRING(quarter FROM '^Q([1-4])')::int)
                                              ELSE 0 END) DESC,
                                        available_from DESC
                           ) AS rn
                    FROM dedup
                )
                SELECT company_id, quarter, promoter_pct, pledged_pct, fii_pct,
                       dii_pct, public_pct, source_doc_id, available_from
                FROM ranked
                WHERE rn <= %s
                ORDER BY company_id, rn
                """,
                (company_ids, as_of, limit_quarters),
            )
            for r in await cur.fetchall():
                out[str(r["company_id"])].append(dict(r))
        return dict(out)

    async def get_shares_history(
        self,
        company_ids: list[str],
        *,
        as_of: date,
    ) -> dict[str, list[dict[str, Any]]]:
        """
        Fetch PIT historical share-count series (`available_from <= :as_of`, newest -> oldest),
        adjusting strictly for valuation-neutral `split` and `bonus` events between each row's
        `as_of_date` and `:as_of` so 5Y share-count CAGR reflects genuine dilution/buybacks
        (never miscounting a stock split or bonus issue as equity dilution).
        """
        if not company_ids:
            return {}
        out: dict[str, list[dict[str, Any]]] = defaultdict(list)
        async with self._connection() as conn, conn.cursor() as cur:
            await cur.execute(
                """
                WITH dedup_sh AS (
                    SELECT DISTINCT ON (company_id, as_of_date)
                           company_id, as_of_date,
                           issued_shares_crore::float8 AS raw_shares_crore,
                           available_from
                    FROM shares_outstanding
                    WHERE company_id = ANY(%s)
                      AND available_from <= %s
                    ORDER BY company_id, as_of_date DESC, version DESC
                )
                SELECT s.company_id,
                       s.as_of_date,
                       s.raw_shares_crore,
                       (s.raw_shares_crore * COALESCE(ca.sb_factor, 1.0))::float8 AS split_adj_shares_crore,
                       s.available_from
                FROM dedup_sh s
                LEFT JOIN LATERAL (
                    SELECT EXP(SUM(LN(c.shares_dilation_factor)))::NUMERIC AS sb_factor
                    FROM corporate_actions c
                    WHERE c.company_id = s.company_id
                      AND c.ex_date > s.as_of_date
                      AND c.ex_date <= %s
                      AND c.action_type IN ('split', 'bonus')
                ) ca ON TRUE
                ORDER BY s.company_id, s.as_of_date DESC
                """,
                (company_ids, as_of, as_of),
            )
            for r in await cur.fetchall():
                out[str(r["company_id"])].append(dict(r))
        return dict(out)

    async def get_trailing_cash_dividends(
        self,
        company_ids: list[str],
        *,
        as_of: date,
    ) -> dict[str, float]:
        """
        Compute trailing 365-day split/bonus-adjusted cash dividends per share (INR) from
        `corporate_actions` (`action_type = 'dividend'`, `ex_date` in `(as_of - 365d, as_of]`).
        """
        if not company_ids:
            return {}
        cutoff = as_of - timedelta(days=365)
        out: dict[str, float] = {}
        async with self._connection() as conn, conn.cursor() as cur:
            await cur.execute(
                """
                SELECT d.company_id,
                       SUM(
                           d.cash_dividend_inr
                           * COALESCE(ca.adj_factor, 1.0)
                       )::float8 AS trailing_dps_inr
                FROM corporate_actions d
                LEFT JOIN LATERAL (
                    -- Single-pass adjustment using `split_bonus_factor` (split/bonus reciprocal & rights TERP)
                    -- without double-dividing by `shares_dilation_factor` or distorting pre-demerger payouts ([HIGH-06]).
                    SELECT EXP(SUM(LN(c.split_bonus_factor)))::NUMERIC AS adj_factor
                    FROM corporate_actions c
                    WHERE c.company_id = d.company_id
                      AND c.ex_date > d.ex_date
                      AND c.ex_date <= %s
                      AND c.action_type IN ('split', 'bonus', 'rights')
                      AND c.split_bonus_factor > 0
                ) ca ON TRUE
                WHERE d.company_id = ANY(%s)
                  AND d.action_type = 'dividend'
                  AND d.cash_dividend_inr IS NOT NULL
                  AND d.cash_dividend_inr > 0
                  AND d.ex_date > %s
                  AND d.ex_date <= %s
                GROUP BY d.company_id
                """,
                (as_of, company_ids, cutoff, as_of),
            )
            for r in await cur.fetchall():
                if r.get("trailing_dps_inr") is not None:
                    out[str(r["company_id"])] = float(r["trailing_dps_inr"])
        return out

    async def get_recent_corporate_actions(
        self,
        company_ids: list[str],
        *,
        as_of: date,
        lookback_days: int = 90,
    ) -> list[dict[str, Any]]:
        """Fetch PIT corporate actions within `[as_of - lookback_days, as_of]` for Section 9."""
        if not company_ids:
            return []
        cutoff = as_of - timedelta(days=lookback_days)
        async with self._connection() as conn, conn.cursor() as cur:
            await cur.execute(
                """
                SELECT company_id, ex_date, action_type,
                       ratio_num::float8 AS ratio_num,
                       ratio_den::float8 AS ratio_den,
                       cash_dividend_inr::float8 AS cash_dividend_inr
                FROM corporate_actions
                WHERE company_id = ANY(%s)
                  AND ex_date >= %s
                  AND ex_date <= %s
                ORDER BY ex_date DESC
                """,
                (company_ids, cutoff, as_of),
            )
            return [dict(r) for r in await cur.fetchall()]

    async def get_operational_kpis(
        self,
        company_ids: list[str],
        *,
        as_of: date,
        basis_by_company: dict[str, Literal["consolidated", "standalone"]] | None = None,
        limit_periods_per_company: int = 6,
    ) -> list[dict[str, Any]]:
        """Fetch PIT-filtered structured operational KPIs (`company_operational_kpis`, [HIGH-08])."""
        if not company_ids:
            return []
        bases = [
            (basis_by_company or {}).get(cid, "standalone") for cid in company_ids
        ]
        async with self._connection() as conn, conn.cursor() as cur:
            await cur.execute(
                """
                WITH targets AS (
                    SELECT company_id, basis
                    FROM UNNEST(%s::text[], %s::text[]) AS t(company_id, basis)
                ),
                dedup AS (
                    SELECT DISTINCT ON (k.company_id, k.period, k.period_type, k.kpi_name)
                           k.company_id, k.period, k.period_type, k.period_end, k.basis,
                           k.kpi_name, k.value::float8 AS value, k.unit,
                           k.source_doc_id, k.available_from
                    FROM company_operational_kpis k
                    JOIN targets t ON t.company_id = k.company_id AND t.basis = k.basis
                    WHERE k.available_from <= %s
                    ORDER BY k.company_id, k.period, k.period_type, k.kpi_name,
                             k.version DESC, k.available_from DESC
                ),
                ranked AS (
                    SELECT d.*,
                           DENSE_RANK() OVER (
                               PARTITION BY d.company_id, d.period_type
                               ORDER BY d.period_end DESC
                           ) AS rn
                    FROM dedup d
                )
                SELECT company_id, period, period_type, period_end, basis,
                       kpi_name, value, unit, source_doc_id, available_from
                FROM ranked
                WHERE rn <= %s
                ORDER BY company_id, period_end DESC, kpi_name
                """,
                (company_ids, bases, as_of, limit_periods_per_company),
            )
            return [dict(r) for r in await cur.fetchall()]

    async def upsert_operational_kpis(self, rows: list[dict[str, Any]]) -> int:
        """Persist PIT operational KPIs (Bank CASA/PCR/slippage, Insurer IEV/VNB/APE) into `company_operational_kpis`."""
        if not rows:
            return 0
        if self.is_strict_readonly:
            raise PermissionError("Repository is configured with strict_readonly=True.")
        async with self._connection(write=True) as conn, conn.cursor() as cur:
            await cur.executemany(
                """
                INSERT INTO company_operational_kpis (
                    company_id, period, period_type, period_end, basis,
                    kpi_name, value, unit, source_doc_id, available_from, version
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (company_id, period, period_type, basis, kpi_name, version)
                DO UPDATE SET
                    value = EXCLUDED.value,
                    unit = EXCLUDED.unit,
                    source_doc_id = EXCLUDED.source_doc_id,
                    available_from = EXCLUDED.available_from
                """,
                [
                    (
                        r["company_id"],
                        r["period"],
                        r["period_type"],
                        r["period_end"],
                        r.get("basis", "standalone"),
                        r["kpi_name"],
                        r["value"],
                        r["unit"],
                        r.get("source_doc_id"),
                        r["available_from"],
                        int(r.get("version", 1)),
                    )
                    for r in rows
                ],
            )
            await conn.commit()
        return len(rows)

    async def get_guidance_ledger(
        self,
        company_ids: list[str],
        *,
        as_of: date,
        limit_per_company: int = 12,
    ) -> list[dict[str, Any]]:
        """Fetch PIT management guidance vs. delivered actuals (`guidance_ledger`, [HIGH-08])."""
        if not company_ids:
            return []
        async with self._connection() as conn, conn.cursor() as cur:
            await cur.execute(
                """
                WITH ranked AS (
                    SELECT company_id, guidance_period, metric,
                           guidance_low::float8 AS guidance_low,
                           guidance_high::float8 AS guidance_high,
                           guidance_point::float8 AS guidance_point,
                           unit, guided_on, source_doc_id,
                           delivered_actual::float8 AS delivered_actual,
                           outcome, available_from,
                           ROW_NUMBER() OVER (
                               PARTITION BY company_id
                               ORDER BY guided_on DESC, guidance_period DESC
                           ) AS rn
                    FROM guidance_ledger
                    WHERE company_id = ANY(%s)
                      AND available_from <= %s
                )
                SELECT company_id, guidance_period, metric, guidance_low, guidance_high,
                       guidance_point, unit, guided_on, source_doc_id, delivered_actual,
                       outcome, available_from
                FROM ranked
                WHERE rn <= %s
                ORDER BY company_id, guided_on DESC
                """,
                (company_ids, as_of, limit_per_company),
            )
            return [dict(r) for r in await cur.fetchall()]

    async def upsert_guidance_ledger(self, rows: list[dict[str, Any]]) -> int:
        """Persist PIT management guidance & execution outcomes into `guidance_ledger` ([HIGH-08])."""
        if not rows:
            return 0
        if self.is_strict_readonly:
            raise PermissionError("Repository is configured with strict_readonly=True.")
        async with self._connection(write=True) as conn, conn.cursor() as cur:
            await cur.executemany(
                """
                INSERT INTO guidance_ledger (
                    company_id, guidance_period, metric, guidance_low, guidance_high,
                    guidance_point, unit, guided_on, source_doc_id, delivered_actual,
                    outcome, available_from
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (company_id, guidance_period, metric, guided_on)
                DO UPDATE SET
                    guidance_low = EXCLUDED.guidance_low,
                    guidance_high = EXCLUDED.guidance_high,
                    guidance_point = EXCLUDED.guidance_point,
                    delivered_actual = EXCLUDED.delivered_actual,
                    outcome = EXCLUDED.outcome,
                    available_from = EXCLUDED.available_from
                """,
                [
                    (
                        r["company_id"],
                        r["guidance_period"],
                        r["metric"],
                        r.get("guidance_low"),
                        r.get("guidance_high"),
                        r.get("guidance_point"),
                        r["unit"],
                        r["guided_on"],
                        r.get("source_doc_id"),
                        r.get("delivered_actual"),
                        r.get("outcome", "pending"),
                        r["available_from"],
                    )
                    for r in rows
                ],
            )
            await conn.commit()
        return len(rows)

    async def get_consensus_estimates(
        self,
        company_ids: list[str],
        *,
        as_of: date,
    ) -> list[dict[str, Any]]:
        """Fetch latest PIT forward Street consensus estimates & 3M revision momentum ([HIGH-08])."""
        if not company_ids:
            return []
        async with self._connection() as conn, conn.cursor() as cur:
            await cur.execute(
                """
                SELECT DISTINCT ON (company_id, fiscal_period, metric)
                       company_id, fiscal_period, metric,
                       consensus_mean::float8 AS consensus_mean,
                       consensus_low::float8 AS consensus_low,
                       consensus_high::float8 AS consensus_high,
                       num_analysts,
                       revision_3m_pct::float8 AS revision_3m_pct,
                       unit, source_name, available_from
                FROM consensus_estimates
                WHERE company_id = ANY(%s)
                  AND available_from <= %s
                ORDER BY company_id, fiscal_period, metric, available_from DESC
                """,
                (company_ids, as_of),
            )
            return [dict(r) for r in await cur.fetchall()]

    async def upsert_consensus_estimates(self, rows: list[dict[str, Any]]) -> int:
        """Persist PIT forward Street consensus estimates into `consensus_estimates` ([HIGH-08])."""
        if not rows:
            return 0
        if self.is_strict_readonly:
            raise PermissionError("Repository is configured with strict_readonly=True.")
        async with self._connection(write=True) as conn, conn.cursor() as cur:
            await cur.executemany(
                """
                INSERT INTO consensus_estimates (
                    company_id, fiscal_period, metric, consensus_mean, consensus_low,
                    consensus_high, num_analysts, revision_3m_pct, unit, source_name,
                    available_from
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (company_id, fiscal_period, metric, available_from)
                DO UPDATE SET
                    consensus_mean = EXCLUDED.consensus_mean,
                    consensus_low = EXCLUDED.consensus_low,
                    consensus_high = EXCLUDED.consensus_high,
                    num_analysts = EXCLUDED.num_analysts,
                    revision_3m_pct = EXCLUDED.revision_3m_pct,
                    source_name = EXCLUDED.source_name
                """,
                [
                    (
                        r["company_id"],
                        r["fiscal_period"],
                        r["metric"],
                        r["consensus_mean"],
                        r.get("consensus_low"),
                        r.get("consensus_high"),
                        r.get("num_analysts"),
                        r.get("revision_3m_pct"),
                        r["unit"],
                        r.get("source_name", "consensus_feed"),
                        r["available_from"],
                    )
                    for r in rows
                ],
            )
            await conn.commit()
        return len(rows)

    async def update_asm_gsm_stages(self, rows: list[dict[str, Any]]) -> int:
        """Update NSE ASM/GSM surveillance stages on `prices` by `(company_id, trade_date)`."""
        if not rows:
            return 0
        if self.is_strict_readonly:
            raise PermissionError("Repository is configured with strict_readonly=True.")
        async with self._connection(write=True) as conn, conn.cursor() as cur:
            await cur.executemany(
                """
                UPDATE prices
                SET asm_gsm_stage = %s
                WHERE company_id = %s AND trade_date = %s
                """,
                [(r.get("asm_gsm_stage"), r["company_id"], r["trade_date"]) for r in rows],
            )
            await conn.commit()
        return len(rows)

    async def update_entity_holding_carrying_values(self, rows: list[dict[str, Any]]) -> int:
        """Update audited `book_carrying_value_inr_crore` / `book_nci_inr_crore` on `entity_holdings`."""
        if not rows:
            return 0
        if self.is_strict_readonly:
            raise PermissionError("Repository is configured with strict_readonly=True.")
        async with self._connection(write=True) as conn, conn.cursor() as cur:
            await cur.executemany(
                """
                UPDATE entity_holdings
                SET book_carrying_value_inr_crore = COALESCE(%s, book_carrying_value_inr_crore),
                    book_nci_inr_crore = COALESCE(%s, book_nci_inr_crore)
                WHERE parent_company_id = %s AND subsidiary_company_id = %s
                """,
                [
                    (
                        r.get("book_carrying_value_inr_crore"),
                        r.get("book_nci_inr_crore"),
                        r["parent_company_id"],
                        r["subsidiary_company_id"],
                    )
                    for r in rows
                ],
            )
            await conn.commit()
        return len(rows)

    async def screen_nifty50(
        self,
        line_item: str,
        *,
        op: Literal[">", ">=", "<", "<="],
        threshold: float,
        as_of: date,
        period_type: Literal["quarterly", "half_yearly", "annual"] = "quarterly",
        limit: int = 15,
    ) -> list[dict[str, Any]]:
        """
        Point-in-time whitelisted SQL screener across active Nifty 50 constituents
        at `as_of`, routing automatically across `shareholding`, materialized `ratios`,
        dynamic spot valuation multiples (`market_cap`, `pe_ttm`, `pb_ratio`), and
        raw `financials` line items.
        """
        # Whitelist map ensures `op` can never inject arbitrary SQL tokens
        allowed_ops = {">": ">", ">=": ">=", "<": "<", "<=": "<="}
        sql_op = allowed_ops[op]
        order_dir = "ASC" if op in ("<", "<=") else "DESC"

        shp_cols = {
            "promoter_pct": "promoter_pct",
            "pledged_pct": "pledged_pct",
            "fii_pct": "fii_pct",
            "dii_pct": "dii_pct",
            "public_pct": "public_pct",
        }
        ratio_metrics = {
            "roe",
            "roce_ebit",
            "roic_incl_goodwill",
            "roic_ex_goodwill",
            "d_e_ex_leases",
            "interest_coverage",
            "ebitda_margin_pct",
            "pat_margin_pct",
            "fcf",
            "capex_to_depreciation",
            "cfo_to_ebitda",
            "cfo_to_pat_5y",
            "effective_tax_rate_pct",
            "cd_ratio_pct",
            "cost_to_income_pct",
            "ccc_days",
            "beneish_m_score",
            "other_income_pct_pbt",
        }
        val_metrics = {"market_cap", "pe_ttm", "pb_ratio"}

        async with self._connection() as conn, conn.cursor() as cur:
            # Route 1: Shareholding screen (`shareholding`)
            if line_item in shp_cols:
                col = shp_cols[line_item]
                await cur.execute(
                    f"""
                    WITH active_cos AS (
                        SELECT c.company_id, c.name, c.sector, c.default_basis
                        FROM companies c
                        JOIN index_membership im ON im.company_id = c.company_id
                        WHERE im.index_name = 'NIFTY50'
                          AND im.effective_from <= %s
                          AND (im.effective_to IS NULL OR im.effective_to >= %s)
                    ),
                    latest_shp AS (
                        SELECT DISTINCT ON (s.company_id)
                               s.company_id, ac.name, ac.sector, s.quarter AS period,
                               'quarterly'::text AS period_type, ac.default_basis AS basis,
                               %s::text AS line_item, s.{col}::float8 AS value,
                               'pct'::text AS unit, NULL::text AS accounting_standard,
                               s.source_doc_id, s.available_from
                        FROM shareholding s
                        JOIN active_cos ac ON ac.company_id = s.company_id
                        WHERE s.available_from <= %s
                          AND s.{col} IS NOT NULL
                        ORDER BY s.company_id, s.available_from DESC, s.version DESC
                    )
                    SELECT * FROM latest_shp
                    WHERE value {sql_op} %s
                    ORDER BY value {order_dir}
                    LIMIT %s
                    """,
                    (as_of, as_of, line_item, as_of, threshold, limit),
                )
                return [dict(r) for r in await cur.fetchall()]

            # Route 2: Materialized computed ratio screen (`ratios`)
            if line_item in ratio_metrics:
                eff_ptype = (
                    "annual"
                    if line_item
                    in {
                        "roe",
                        "roce_ebit",
                        "roic_incl_goodwill",
                        "roic_ex_goodwill",
                        "ccc_days",
                        "beneish_m_score",
                    }
                    else period_type
                )
                unit_lbl = (
                    "inr_crore"
                    if line_item == "fcf"
                    else (
                        "days"
                        if line_item == "ccc_days"
                        else (
                            "ratio"
                            if line_item
                            in {
                                "d_e_ex_leases",
                                "interest_coverage",
                                "capex_to_depreciation",
                                "beneish_m_score",
                            }
                            else "pct"
                        )
                    )
                )
                await cur.execute(
                    f"""
                    WITH active_cos AS (
                        SELECT c.company_id, c.name, c.sector, c.default_basis
                        FROM companies c
                        JOIN index_membership im ON im.company_id = c.company_id
                        WHERE im.index_name = 'NIFTY50'
                          AND im.effective_from <= %s
                          AND (im.effective_to IS NULL OR im.effective_to >= %s)
                    ),
                    latest_ratio AS (
                        SELECT DISTINCT ON (r.company_id)
                               r.company_id, ac.name, ac.sector, r.period, r.period_type,
                               r.basis, r.metric AS line_item, r.value::float8 AS value,
                               %s::text AS unit, NULL::text AS accounting_standard,
                               NULL::text AS source_doc_id, r.available_from
                        FROM ratios r
                        JOIN active_cos ac
                          ON ac.company_id = r.company_id AND ac.default_basis = r.basis
                        WHERE r.metric = %s
                          AND r.period_type = %s
                          AND r.available_from <= %s
                          AND r.value IS NOT NULL
                        ORDER BY r.company_id, r.available_from DESC, r.version DESC
                    )
                    SELECT * FROM latest_ratio
                    WHERE value {sql_op} %s
                    ORDER BY value {order_dir}
                    LIMIT %s
                    """,
                    (as_of, as_of, unit_lbl, line_item, eff_ptype, as_of, threshold, limit),
                )
                return [dict(r) for r in await cur.fetchall()]

            # Route 3: Dynamic spot valuation multiples (`market_cap`, `pe_ttm`, `pb_ratio`)
            if line_item in val_metrics:
                if line_item == "market_cap":
                    await cur.execute(
                        f"""
                        WITH active_cos AS (
                            SELECT c.company_id, c.name, c.sector, c.default_basis
                            FROM companies c
                            JOIN index_membership im ON im.company_id = c.company_id
                            WHERE im.index_name = 'NIFTY50'
                              AND im.effective_from <= %s
                              AND (im.effective_to IS NULL OR im.effective_to >= %s)
                        ),
                        latest_raw_px AS (
                            SELECT DISTINCT ON (p.company_id) p.company_id, p.trade_date, p.close
                            FROM prices p
                            JOIN active_cos ac ON ac.company_id = p.company_id
                            WHERE p.trade_date <= %s
                            ORDER BY p.company_id, p.trade_date DESC
                        ),
                        latest_px AS (
                            SELECT lp.company_id, lp.trade_date,
                                   lp.close * COALESCE(ca.factor, 1.0) AS adj_close
                            FROM latest_raw_px lp
                            LEFT JOIN LATERAL (
                                SELECT EXP(SUM(LN(c.split_bonus_factor * c.price_adj_multiplier)))::NUMERIC AS factor
                                FROM corporate_actions c
                                WHERE c.company_id = lp.company_id
                                  AND c.ex_date > lp.trade_date
                                  AND c.ex_date <= %s
                                  AND c.action_type <> 'dividend'
                            ) ca ON TRUE
                        ),
                        latest_sh AS (
                            SELECT company_id, adjusted_shares_crore
                            FROM pit_adjusted_shares(%s)
                        ),
                        mcaps AS (
                            SELECT ac.company_id, ac.name, ac.sector,
                                   lp.trade_date::text AS period, 'quarterly'::text AS period_type,
                                   ac.default_basis AS basis, 'market_cap'::text AS line_item,
                                   ROUND((lp.adj_close * ls.adjusted_shares_crore)::numeric, 2)::float8 AS value,
                                   'inr_crore'::text AS unit, NULL::text AS accounting_standard,
                                   NULL::text AS source_doc_id, lp.trade_date AS available_from
                            FROM active_cos ac
                            JOIN latest_px lp ON lp.company_id = ac.company_id
                            JOIN latest_sh ls ON ls.company_id = ac.company_id
                        )
                        SELECT * FROM mcaps
                        WHERE value {sql_op} %s
                        ORDER BY value {order_dir}
                        LIMIT %s
                        """,
                        (as_of, as_of, as_of, as_of, as_of, threshold, limit),
                    )
                    return [dict(r) for r in await cur.fetchall()]

                if line_item == "pe_ttm":
                    # True 4-quarter TTM PAT with annual fallback + strict 400-day staleness guard ([HIGH-4])
                    staleness_cutoff = as_of - timedelta(days=400)
                    await cur.execute(
                        f"""
                        WITH active_cos AS (
                            SELECT c.company_id, c.name, c.sector, c.default_basis
                            FROM companies c
                            JOIN index_membership im ON im.company_id = c.company_id
                            WHERE im.index_name = 'NIFTY50'
                              AND im.effective_from <= %s
                              AND (im.effective_to IS NULL OR im.effective_to >= %s)
                        ),
                        latest_raw_px AS (
                            SELECT DISTINCT ON (p.company_id) p.company_id, p.trade_date, p.close
                            FROM prices p
                            JOIN active_cos ac ON ac.company_id = p.company_id
                            WHERE p.trade_date <= %s
                            ORDER BY p.company_id, p.trade_date DESC
                        ),
                        latest_px AS (
                            SELECT lp.company_id, lp.trade_date,
                                   lp.close * COALESCE(ca.factor, 1.0) AS adj_close
                            FROM latest_raw_px lp
                            LEFT JOIN LATERAL (
                                SELECT EXP(SUM(LN(c.split_bonus_factor * c.price_adj_multiplier)))::NUMERIC AS factor
                                FROM corporate_actions c
                                WHERE c.company_id = lp.company_id
                                  AND c.ex_date > lp.trade_date
                                  AND c.ex_date <= %s
                                  AND c.action_type <> 'dividend'
                            ) ca ON TRUE
                        ),
                        latest_sh AS (
                            SELECT company_id, adjusted_shares_crore
                            FROM pit_adjusted_shares(%s)
                        ),
                        q_dedup AS (
                            SELECT DISTINCT ON (f.company_id, f.period)
                                   f.company_id, f.period, f.period_end, f.basis,
                                   f.value_inr_crore, f.accounting_standard, f.source_doc_id, f.available_from
                            FROM financials f
                            JOIN active_cos ac
                              ON ac.company_id = f.company_id AND ac.default_basis = f.basis
                            WHERE f.line_item = 'attributable_pat'
                              AND f.period_type = 'quarterly'
                              AND f.available_from <= %s
                            ORDER BY f.company_id, f.period, f.version DESC, f.available_from DESC
                        ),
                        q_ranked AS (
                            SELECT *, ROW_NUMBER() OVER (PARTITION BY company_id ORDER BY period_end DESC) AS rn
                            FROM q_dedup
                        ),
                        ttm_q AS (
                            SELECT company_id,
                                   'TTM(' || MAX(CASE WHEN rn = 1 THEN period END) || ')' AS period,
                                   'quarterly'::text AS period_type,
                                   MAX(basis) AS basis,
                                   SUM(value_inr_crore) AS denom_val,
                                   MAX(period_end) AS max_pe,
                                   MIN(period_end) AS min_pe,
                                   MAX(accounting_standard) AS accounting_standard,
                                   MAX(source_doc_id) AS source_doc_id,
                                   MAX(available_from) AS available_from
                            FROM q_ranked
                            WHERE rn <= 4
                            GROUP BY company_id
                            HAVING COUNT(*) = 4
                               AND (MAX(period_end) - MIN(period_end)) BETWEEN 250 AND 300
                               AND MAX(period_end) >= %s
                               AND SUM(value_inr_crore) > 0
                        ),
                        ann_fallback AS (
                            SELECT DISTINCT ON (f.company_id)
                                   f.company_id, f.period, f.period_type, f.basis,
                                   f.value_inr_crore * (CASE WHEN f.period_months <> 12 THEN 12.0 / f.period_months ELSE 1.0 END) AS denom_val,
                                   f.accounting_standard, f.source_doc_id, f.available_from
                            FROM financials f
                            JOIN active_cos ac
                              ON ac.company_id = f.company_id AND ac.default_basis = f.basis
                            WHERE f.line_item = 'attributable_pat'
                              AND f.period_type = 'annual'
                              AND f.period_end >= %s
                              AND f.available_from <= %s
                              AND f.value_inr_crore > 0
                            ORDER BY f.company_id, f.period_end DESC, f.version DESC
                        ),
                        latest_denom AS (
                            SELECT company_id, period, period_type, basis, denom_val,
                                   accounting_standard, source_doc_id, available_from
                            FROM ttm_q
                            UNION ALL
                            SELECT a.company_id, a.period, a.period_type, a.basis, a.denom_val,
                                   a.accounting_standard, a.source_doc_id, a.available_from
                            FROM ann_fallback a
                            WHERE NOT EXISTS (SELECT 1 FROM ttm_q q WHERE q.company_id = a.company_id)
                        ),
                        multiples AS (
                            SELECT ac.company_id, ac.name, ac.sector, ld.period, ld.period_type,
                                   ld.basis, 'pe_ttm'::text AS line_item,
                                   ROUND(((lp.adj_close * ls.adjusted_shares_crore) / ld.denom_val)::numeric, 2)::float8 AS value,
                                   'ratio'::text AS unit, ld.accounting_standard,
                                   ld.source_doc_id, GREATEST(lp.trade_date, ld.available_from) AS available_from
                            FROM active_cos ac
                            JOIN latest_px lp ON lp.company_id = ac.company_id
                            JOIN latest_sh ls ON ls.company_id = ac.company_id
                            JOIN latest_denom ld ON ld.company_id = ac.company_id
                        )
                        SELECT * FROM multiples
                        WHERE value {sql_op} %s
                        ORDER BY value {order_dir}
                        LIMIT %s
                        """,
                        (as_of, as_of, as_of, as_of, as_of, as_of, staleness_cutoff, staleness_cutoff, as_of, threshold, limit),
                    )
                    return [dict(r) for r in await cur.fetchall()]

                # `pb_ratio`: enforce 400-day BS staleness guard and adjust Banks for Net NPA (P/ABV proxy)
                staleness_cutoff = as_of - timedelta(days=400)
                await cur.execute(
                    f"""
                    WITH active_cos AS (
                        SELECT c.company_id, c.name, c.sector, c.default_basis, c.company_type
                        FROM companies c
                        JOIN index_membership im ON im.company_id = c.company_id
                        WHERE im.index_name = 'NIFTY50'
                          AND im.effective_from <= %s
                          AND (im.effective_to IS NULL OR im.effective_to >= %s)
                    ),
                    latest_raw_px AS (
                        SELECT DISTINCT ON (p.company_id) p.company_id, p.trade_date, p.close
                        FROM prices p
                        JOIN active_cos ac ON ac.company_id = p.company_id
                        WHERE p.trade_date <= %s
                        ORDER BY p.company_id, p.trade_date DESC
                    ),
                    latest_px AS (
                        SELECT lp.company_id, lp.trade_date,
                               lp.close * COALESCE(ca.factor, 1.0) AS adj_close
                        FROM latest_raw_px lp
                        LEFT JOIN LATERAL (
                            SELECT EXP(SUM(LN(c.split_bonus_factor * c.price_adj_multiplier)))::NUMERIC AS factor
                            FROM corporate_actions c
                            WHERE c.company_id = lp.company_id
                              AND c.ex_date > lp.trade_date
                              AND c.ex_date <= %s
                              AND c.action_type <> 'dividend'
                        ) ca ON TRUE
                    ),
                    latest_sh AS (
                        SELECT company_id, adjusted_shares_crore
                        FROM pit_adjusted_shares(%s)
                    ),
                    latest_nnpa AS (
                        SELECT DISTINCT ON (f.company_id)
                               f.company_id, f.value_inr_crore AS net_npa
                        FROM financials f
                        JOIN active_cos ac
                          ON ac.company_id = f.company_id AND ac.default_basis = f.basis
                        WHERE f.line_item = 'net_npa'
                          AND f.available_from <= %s
                        ORDER BY f.company_id, f.period_end DESC, f.version DESC
                    ),
                    latest_denom AS (
                        SELECT DISTINCT ON (f.company_id)
                               f.company_id, f.period, f.period_type, f.basis,
                               CASE
                                   WHEN ac.company_type = 'bank'
                                   THEN GREATEST(f.value_inr_crore - COALESCE(nn.net_npa, 0), 0)
                                   ELSE f.value_inr_crore
                               END AS denom_val,
                               f.accounting_standard, f.source_doc_id, f.available_from
                        FROM financials f
                        JOIN active_cos ac
                          ON ac.company_id = f.company_id AND ac.default_basis = f.basis
                        LEFT JOIN latest_nnpa nn ON nn.company_id = f.company_id
                        WHERE f.line_item = 'attributable_net_worth'
                          AND f.period_end >= %s
                          AND f.available_from <= %s
                          AND f.value_inr_crore > 0
                        ORDER BY f.company_id, f.period_end DESC, f.version DESC
                    ),
                    multiples AS (
                        SELECT ac.company_id, ac.name, ac.sector, ld.period, ld.period_type,
                               ld.basis, 'pb_ratio'::text AS line_item,
                               ROUND(((lp.adj_close * ls.adjusted_shares_crore) / ld.denom_val)::numeric, 2)::float8 AS value,
                               'ratio'::text AS unit, ld.accounting_standard,
                               ld.source_doc_id, GREATEST(lp.trade_date, ld.available_from) AS available_from
                        FROM active_cos ac
                        JOIN latest_px lp ON lp.company_id = ac.company_id
                        JOIN latest_sh ls ON ls.company_id = ac.company_id
                        JOIN latest_denom ld ON ld.company_id = ac.company_id
                        WHERE ld.denom_val > 0
                    )
                    SELECT * FROM multiples
                    WHERE value {sql_op} %s
                    ORDER BY value {order_dir}
                    LIMIT %s
                    """,
                    (as_of, as_of, as_of, as_of, as_of, as_of, staleness_cutoff, as_of, threshold, limit),
                )
                return [dict(r) for r in await cur.fetchall()]

            # Route 4: Raw `financials` line items
            await cur.execute(
                f"""
                WITH active_cos AS (
                    SELECT c.company_id, c.name, c.sector, c.default_basis, c.company_type
                    FROM companies c
                    JOIN index_membership im ON im.company_id = c.company_id
                    WHERE im.index_name = 'NIFTY50'
                      AND im.effective_from <= %s
                      AND (im.effective_to IS NULL OR im.effective_to >= %s)
                ),
                latest_metric AS (
                    SELECT DISTINCT ON (f.company_id)
                           f.company_id, ac.name, ac.sector, f.period, f.period_type,
                           f.basis, f.line_item, f.value_inr_crore::float8 AS value,
                           f.unit, f.accounting_standard, f.source_doc_id, f.available_from
                    FROM financials f
                    JOIN active_cos ac
                      ON ac.company_id = f.company_id AND ac.default_basis = f.basis
                    WHERE f.line_item = %s
                      AND f.period_type = %s
                      AND f.available_from <= %s
                    ORDER BY f.company_id, f.period_end DESC, f.version DESC
                )
                SELECT * FROM latest_metric
                WHERE value {sql_op} %s
                ORDER BY value {order_dir}
                LIMIT %s
                """,
                (as_of, as_of, line_item, period_type, as_of, threshold, limit),
            )
            return [dict(r) for r in await cur.fetchall()]

    async def get_methodology_seams(
        self,
        domains: list[str] | None = None,
        *,
        as_of: date | None = None,
    ) -> list[dict[str, Any]]:
        """
        Fetch active methodology seams from `methodology_seams`.

        When `as_of` is supplied, strictly enforces `effective_date <= as_of` so
        back-dated historical queries never leak future regulatory/tax regimes
        (e.g., April 2026 buyback rules into a 2025 query).
        """
        async with self._connection() as conn, conn.cursor() as cur:
            clauses: list[str] = []
            params: list[Any] = []
            if domains:
                clauses.append("domain = ANY(%s)")
                params.append(domains)
            if as_of is not None:
                clauses.append("effective_date <= %s")
                params.append(as_of)
            where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
            await cur.execute(
                f"""
                SELECT seam_id, domain, effective_date, end_date, title, impact_summary, guardrail_rule
                FROM methodology_seams
                {where_sql}
                ORDER BY effective_date
                """,
                tuple(params),
            )
            return [dict(r) for r in await cur.fetchall()]

    async def get_rpt_transactions(
        self,
        company_ids: list[str],
        *,
        as_of: date,
        limit_per_company: int = 50,
    ) -> list[dict[str, Any]]:
        """
        Fetch PIT SEBI Reg-23(9) half-yearly RPT rows (`available_from <= :as_of`),
        strictly selecting ONE authoritative `source_doc_id` per `(company_id, half_year_period)`
        (priority: dedicated `xbrl_reg23_9` > consolidated Integrated Filing > standalone IF)
        so duplicate Integrated Filings never double/triple count RPT totals ([CRITICAL-4]).
        """
        if not company_ids:
            return []
        async with self._connection() as conn, conn.cursor() as cur:
            await cur.execute(
                """
                WITH authoritative_docs AS (
                    SELECT DISTINCT ON (r.company_id, r.half_year_period)
                           r.company_id,
                           r.half_year_period,
                           r.source_doc_id
                    FROM rpt_transactions r
                    WHERE r.company_id = ANY(%s)
                      AND r.available_from <= %s
                    ORDER BY r.company_id,
                             r.half_year_period,
                             CASE
                                 WHEN r.source_doc_id LIKE 'xbrl:reg23_9:%%' THEN 0
                                 WHEN r.source_doc_id LIKE 'xbrl:reg33:%%:consolidated:%%' THEN 1
                                 ELSE 2
                             END ASC,
                             r.available_from DESC,
                             r.source_doc_id DESC
                ),
                ranked AS (
                    SELECT r.company_id, r.half_year_period, r.counterparty_name, r.relationship_type,
                           r.tx_category, r.value_inr_crore::float8 AS value_inr_crore,
                           r.closing_balance_crore::float8 AS closing_balance_crore,
                           r.source_doc_id, r.available_from,
                           ROW_NUMBER() OVER (
                               PARTITION BY r.company_id
                               ORDER BY r.available_from DESC, ABS(r.value_inr_crore) DESC
                           ) AS rn
                    FROM rpt_transactions r
                    JOIN authoritative_docs ad
                      ON ad.company_id = r.company_id
                     AND ad.half_year_period = r.half_year_period
                     AND ad.source_doc_id = r.source_doc_id
                    WHERE r.company_id = ANY(%s)
                      AND r.available_from <= %s
                )
                SELECT company_id, half_year_period, counterparty_name, relationship_type,
                       tx_category, value_inr_crore, closing_balance_crore,
                       source_doc_id, available_from
                FROM ranked
                WHERE rn <= %s
                ORDER BY company_id, rn
                """,
                (company_ids, as_of, company_ids, as_of, limit_per_company),
            )
            return [dict(r) for r in await cur.fetchall()]

    async def get_events(
        self,
        company_ids: list[str],
        *,
        as_of: date,
        categories: list[str] | None = None,
        limit_per_company: int = 20,
    ) -> list[dict[str, Any]]:
        """Fetch PIT corporate & governance events (`event_date <= :as_of`)."""
        if not company_ids:
            return []
        async with self._connection() as conn, conn.cursor() as cur:
            if categories:
                await cur.execute(
                    """
                    WITH ranked AS (
                        SELECT company_id, event_date, category, title, url, summary,
                               ROW_NUMBER() OVER (
                                   PARTITION BY company_id ORDER BY event_date DESC
                               ) AS rn
                        FROM events
                        WHERE company_id = ANY(%s)
                          AND event_date <= %s
                          AND category = ANY(%s)
                    )
                    SELECT company_id, event_date, category, title, url, summary
                    FROM ranked
                    WHERE rn <= %s
                    ORDER BY company_id, rn
                    """,
                    (company_ids, as_of, categories, limit_per_company),
                )
            else:
                await cur.execute(
                    """
                    WITH ranked AS (
                        SELECT company_id, event_date, category, title, url, summary,
                               ROW_NUMBER() OVER (
                                   PARTITION BY company_id ORDER BY event_date DESC
                               ) AS rn
                        FROM events
                        WHERE company_id = ANY(%s)
                          AND event_date <= %s
                    )
                    SELECT company_id, event_date, category, title, url, summary
                    FROM ranked
                    WHERE rn <= %s
                    ORDER BY company_id, rn
                    """,
                    (company_ids, as_of, limit_per_company),
                )
            return [dict(r) for r in await cur.fetchall()]

    async def get_entity_holdings(
        self,
        parent_company_ids: list[str],
        *,
        as_of: date,
    ) -> list[dict[str, Any]]:
        """Fetch PIT listed-subsidiary stakes for Holdco SOTP and Bank Core P/ABV."""
        if not parent_company_ids:
            return []
        async with self._connection() as conn, conn.cursor() as cur:
            await cur.execute(
                """
                SELECT parent_company_id, subsidiary_name, subsidiary_company_id,
                       listed_nse_symbol, stake_pct::float8 AS stake_pct,
                       is_consolidated, is_financial_lender,
                       default_holdco_disc_pct::float8 AS default_holdco_disc_pct,
                       book_carrying_value_inr_crore::float8 AS book_carrying_value_inr_crore,
                       book_nci_inr_crore::float8 AS book_nci_inr_crore,
                       effective_from, effective_to
                FROM entity_holdings
                WHERE parent_company_id = ANY(%s)
                  AND effective_from <= %s
                  AND (effective_to IS NULL OR effective_to >= %s)
                ORDER BY parent_company_id, stake_pct DESC
                """,
                (parent_company_ids, as_of, as_of),
            )
            return [dict(r) for r in await cur.fetchall()]

    async def get_peers(
        self,
        company_ids: list[str],
        *,
        limit_per_company: int = 3,
    ) -> dict[str, list[CompanyInfo]]:
        """Return up to `limit_per_company` direct sector peers per company (falling back to same-sector companies)."""
        if not company_ids:
            return {}
        out: dict[str, list[CompanyInfo]] = defaultdict(list)
        async with self._connection() as conn, conn.cursor() as cur:
            await cur.execute(
                """
                SELECT p.company_id AS parent_id,
                       c.company_id, c.name, c.nse_symbol, c.sector, c.industry,
                       c.company_type, c.taxonomy_type, c.analysis_archetype,
                       c.default_basis, c.has_listed_subsidiaries, c.has_nbfc_subsidiary,
                       c.status
                FROM peers p
                JOIN companies c ON c.company_id = p.peer_id
                WHERE p.company_id = ANY(%s)
                ORDER BY p.company_id, c.company_id
                """,
                (company_ids,),
            )
            for r in await cur.fetchall():
                pid = str(r.pop("parent_id"))
                if len(out[pid]) < limit_per_company:
                    out[pid].append(CompanyInfo.model_validate(r))

            # Fallback to same-sector peers for companies missing explicit `peers` mappings
            missing_ids = [cid for cid in company_ids if not out.get(cid)]
            if missing_ids:
                await cur.execute(
                    """
                    SELECT src.company_id AS parent_id,
                           c.company_id, c.name, c.nse_symbol, c.sector, c.industry,
                           c.company_type, c.taxonomy_type, c.analysis_archetype,
                           c.default_basis, c.has_listed_subsidiaries, c.has_nbfc_subsidiary,
                           c.status
                    FROM companies src
                    JOIN companies c
                      ON c.sector = src.sector
                     AND c.company_id <> src.company_id
                     AND c.status IN ('active_nifty50', 'former_nifty50', 'peer_only')
                    WHERE src.company_id = ANY(%s)
                    ORDER BY src.company_id,
                             CASE WHEN c.status = 'active_nifty50' THEN 0 ELSE 1 END,
                             c.company_id
                    """,
                    (missing_ids,),
                )
                for r in await cur.fetchall():
                    pid = str(r.pop("parent_id"))
                    if len(out[pid]) < limit_per_company:
                        out[pid].append(CompanyInfo.model_validate(r))
        return dict(out)

    async def get_segments(
        self,
        company_ids: list[str],
        *,
        basis_by_company: dict[str, Literal["consolidated", "standalone"]],
        as_of: date,
        limit_periods_per_company: int = 4,
    ) -> list[dict[str, Any]]:
        """Fetch PIT reportable segment breakdowns (`available_from <= :as_of`), balancing latest quarterly and annual periods."""
        if not company_ids:
            return []
        per_type_limit = max(1, (limit_periods_per_company + 1) // 2)
        bases = [basis_by_company.get(cid, "consolidated") for cid in company_ids]
        async with self._connection() as conn, conn.cursor() as cur:
            await cur.execute(
                """
                WITH targets AS (
                    SELECT company_id, basis
                    FROM UNNEST(%s::text[], %s::text[]) AS t(company_id, basis)
                ),
                period_dates AS (
                    SELECT s.company_id, s.basis, s.period, s.period_type,
                           MAX(s.available_from) AS latest_avail
                    FROM segments s
                    JOIN targets t
                      ON t.company_id = s.company_id AND t.basis = s.basis
                    WHERE s.available_from <= %s
                      AND s.segment_name !~* '^(?:ReportableSegments[0-9]+|(?:One|Two|Three|Four|Five)ReportableSegmentRevenue[0-9]+)Member$'
                    GROUP BY s.company_id, s.basis, s.period, s.period_type
                ),
                ranked_periods AS (
                    SELECT company_id, basis, period, period_type, latest_avail
                    FROM (
                        SELECT company_id, basis, period, period_type, latest_avail,
                               ROW_NUMBER() OVER (
                                   PARTITION BY company_id, period_type
                                   ORDER BY latest_avail DESC, period DESC
                               ) AS rn
                        FROM period_dates
                    ) sub
                    WHERE rn <= %s
                ),
                dedup AS (
                    SELECT DISTINCT ON (s.company_id, s.period, s.period_type, s.segment_name)
                           s.company_id, s.period, s.period_type, s.basis, s.segment_name,
                           s.revenue_inr_crore::float8 AS revenue_inr_crore,
                           s.ebit_inr_crore::float8 AS ebit_inr_crore,
                           s.assets_inr_crore::float8 AS assets_inr_crore,
                           s.liabilities_inr_crore::float8 AS liabilities_inr_crore,
                           s.source_doc_id, s.available_from,
                           rp.latest_avail
                    FROM segments s
                    JOIN ranked_periods rp
                      ON rp.company_id = s.company_id
                     AND rp.basis = s.basis
                     AND rp.period = s.period
                     AND rp.period_type = s.period_type
                    WHERE s.available_from <= %s
                      AND s.segment_name !~* '^(?:ReportableSegments[0-9]+|(?:One|Two|Three|Four|Five)ReportableSegmentRevenue[0-9]+)Member$'
                    ORDER BY s.company_id, s.period, s.period_type, s.segment_name,
                             s.version DESC, COALESCE(ABS(s.revenue_inr_crore), 0) DESC
                )
                SELECT company_id, period, period_type, basis, segment_name,
                       revenue_inr_crore, ebit_inr_crore, assets_inr_crore,
                       liabilities_inr_crore, source_doc_id, available_from
                FROM dedup
                ORDER BY company_id, latest_avail DESC,
                         CASE WHEN period_type = 'annual' THEN 0 ELSE 1 END,
                         period DESC,
                         COALESCE(ABS(revenue_inr_crore), 0) DESC
                """,
                (company_ids, bases, as_of, per_type_limit, as_of),
            )
            return [dict(r) for r in await cur.fetchall()]

    async def get_macro_anchor(self, *, as_of: date) -> dict[str, Any] | None:
        """Fetch latest PIT Indian macro anchor (`gsec_10y_pct`, `india_erp_pct`, `usd_inr`, `brent_usd`, `rbi_repo_pct`) <= `as_of`."""
        async with self._connection() as conn, conn.cursor() as cur:
            await cur.execute(
                """
                SELECT anchor_date,
                       gsec_10y_pct::float8 AS gsec_10y_pct,
                       sovereign_spread_pct::float8 AS sovereign_spread_pct,
                       india_erp_pct::float8 AS india_erp_pct,
                       usd_inr::float8 AS usd_inr,
                       brent_usd::float8 AS brent_usd,
                       rbi_repo_pct::float8 AS rbi_repo_pct,
                       source
                FROM macro_anchors
                WHERE anchor_date <= %s
                ORDER BY anchor_date DESC
                LIMIT 1
                """,
                (as_of,),
            )
            row = await cur.fetchone()
            return dict(row) if row else None

    async def get_ratios_universe_percentiles(
        self,
        company_ids: list[str],
        *,
        as_of: date,
    ) -> dict[tuple[str, str, str], float]:
        """
        Compute PIT-safe cross-sectional `PERCENT_RANK()` per `(cid, metric, period)` across
        active Nifty 50 constituents (`index_membership` at `as_of`, `available_from <= as_of`),
        partitioned by `company_type` with polarity inversion for lower-is-better risk/cost metrics
        so >= 75 always represents top financial quality ([HIGH-3]).
        """
        if not company_ids:
            return {}
        out: dict[tuple[str, str, str], float] = {}
        async with self._connection() as conn, conn.cursor() as cur:
            await cur.execute(
                """
                WITH pit_latest AS (
                    SELECT DISTINCT ON (r.company_id, r.period, r.period_type, r.metric)
                           r.company_id, r.period, r.period_type, r.metric,
                           r.value::float8 AS val, c.company_type
                    FROM ratios r
                    JOIN companies c ON c.company_id = r.company_id
                    JOIN index_membership im ON im.company_id = r.company_id
                    WHERE im.index_name = 'NIFTY50'
                      AND im.effective_from <= LEAST(%s, r.available_from)
                      AND (im.effective_to IS NULL OR im.effective_to >= LEAST(%s, r.available_from))
                      AND r.available_from <= %s
                      AND r.value IS NOT NULL
                    ORDER BY r.company_id, r.period, r.period_type, r.metric, r.version DESC, r.available_from DESC
                ),
                ranked AS (
                    SELECT company_id, metric, period,
                           CASE
                               WHEN metric IN (
                                   'd_e_ex_leases', 'ccc_days', 'other_income_pct_pbt',
                                   'cost_to_income_pct', 'beneish_m_score', 'gnpa_pct',
                                   'nnpa_pct', 'effective_tax_rate_pct', 'cd_ratio_pct'
                               )
                               THEN PERCENT_RANK() OVER (
                                   PARTITION BY period, period_type, metric, company_type
                                   ORDER BY val DESC
                               ) * 100.0
                               ELSE PERCENT_RANK() OVER (
                                   PARTITION BY period, period_type, metric, company_type
                                   ORDER BY val ASC
                               ) * 100.0
                           END AS pct_rank,
                           COUNT(*) OVER (PARTITION BY period, period_type, metric, company_type) AS bucket_n
                    FROM pit_latest
                )
                SELECT company_id, metric, period, ROUND(pct_rank::numeric, 2)::float8 AS pct_rank
                FROM ranked
                WHERE company_id = ANY(%s)
                  AND bucket_n >= 2
                """,
                (as_of, as_of, as_of, company_ids),
            )
            for r in await cur.fetchall():
                out[(str(r["company_id"]), str(r["metric"]), str(r["period"]))] = float(
                    r["pct_rank"]
                )
        return out

    async def get_price_risk_and_liquidity_metrics(
        self,
        company_ids: list[str],
        *,
        as_of: date,
        lookback_days: int = 365,
        risk_free_rate_pct: float | None = None,
    ) -> dict[str, dict[str, Any]]:
        """
        Compute PIT quantitative market-microstructure, liquidity, volatility, drawdown,
        and Total-Return risk-adjusted return metrics (ADTV 20D, NSE series surveillance status,
        52W range, 1Y volatility, max drawdown, dividend-reinvested arithmetic-mean Sharpe &
        Sortino, stale-price flag, and NSE delivery cost estimate) from `pit_adjusted_prices`
        + `corporate_actions` ([CRITICAL-1], [HIGH-7]).
        """
        if not company_ids:
            return {}
        start_dt = as_of - timedelta(days=lookback_days + 15)
        if risk_free_rate_pct is not None:
            rf_annual = float(risk_free_rate_pct) / 100.0
        else:
            macro = await self.get_macro_anchor(as_of=as_of)
            rf_annual = (float(macro["gsec_10y_pct"]) / 100.0) if macro else 0.065

        out: dict[str, dict[str, Any]] = {}
        async with self._connection() as conn, conn.cursor() as cur:
            await cur.execute(
                """
                SELECT p.company_id, p.trade_date,
                       p.adj_close::float8 AS adj_close,
                       p.adj_high::float8 AS adj_high,
                       p.adj_low::float8 AS adj_low,
                       rawp.close::float8 AS raw_close,
                       p.volume,
                       COALESCE(rawp.series, 'EQ') AS series,
                       rawp.turnover_inr_crore::float8 AS turnover_inr_crore,
                       rawp.delivery_qty,
                       rawp.delivery_pct::float8 AS delivery_pct,
                       rawp.asm_gsm_stage
                FROM pit_adjusted_prices(%s) p
                LEFT JOIN prices rawp
                  ON rawp.company_id = p.company_id AND rawp.trade_date = p.trade_date
                WHERE p.company_id = ANY(%s)
                  AND p.trade_date >= %s
                ORDER BY p.company_id, p.trade_date ASC
                """,
                (as_of, list(set(company_ids) | {"NIFTY50", "^NSEI"}), start_dt),
            )
            by_co: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for r in await cur.fetchall():
                by_co[str(r["company_id"])].append(dict(r))

            bench_seq = by_co.pop("NIFTY50", None) or by_co.pop("^NSEI", None) or []
            bench_rets_by_dt: dict[date, float] = {}
            valid_bench = [r for r in bench_seq if r.get("adj_close") and float(r["adj_close"]) > 0]
            for bi in range(1, len(valid_bench)):
                bp0 = float(valid_bench[bi - 1]["adj_close"])
                bp1 = float(valid_bench[bi]["adj_close"])
                bdt = valid_bench[bi]["trade_date"]
                if bp0 > 0 and isinstance(bdt, date):
                    bench_rets_by_dt[bdt] = (bp1 / bp0) - 1.0

            # When explicit index rows (`NIFTY50` / `^NSEI`) are absent in `prices` (normal
            # because `prices.company_id` references `companies`), derive a PIT-safe equal-weighted
            # Nifty 50 composite daily return series directly from active constituents ([HIGH-09]).
            if not bench_rets_by_dt:
                await cur.execute(
                    """
                    WITH active_n50 AS (
                        SELECT DISTINCT company_id
                        FROM index_membership
                        WHERE index_name = 'NIFTY50'
                          AND effective_from <= %s
                          AND (effective_to IS NULL OR effective_to >= %s)
                    ),
                    stock_rets AS (
                        SELECT p.trade_date,
                               (p.adj_close / NULLIF(LAG(p.adj_close) OVER (
                                   PARTITION BY p.company_id ORDER BY p.trade_date
                               ), 0) - 1.0)::float8 AS r
                        FROM pit_adjusted_prices(%s) p
                        JOIN active_n50 a ON a.company_id = p.company_id
                        WHERE p.trade_date >= %s
                          AND p.adj_close > 0
                    )
                    SELECT trade_date, AVG(r)::float8 AS bench_ret
                    FROM stock_rets
                    WHERE r IS NOT NULL
                      AND r BETWEEN -0.25 AND 0.25
                    GROUP BY trade_date
                    HAVING COUNT(*) >= 10
                    ORDER BY trade_date ASC
                    """,
                    (as_of, as_of, as_of, start_dt),
                )
                for br in await cur.fetchall():
                    if isinstance(br.get("trade_date"), date) and br.get("bench_ret") is not None:
                        bench_rets_by_dt[br["trade_date"]] = float(br["bench_ret"])

            # Fetch split-adjusted cash dividends within the lookback window for Total Return Index
            await cur.execute(
                """
                SELECT d.company_id, d.ex_date,
                       SUM(d.cash_dividend_inr / COALESCE(ca.sb_factor, 1.0))::float8 AS adj_div_inr
                FROM corporate_actions d
                LEFT JOIN LATERAL (
                    SELECT EXP(SUM(LN(c.shares_dilation_factor)))::NUMERIC AS sb_factor
                    FROM corporate_actions c
                    WHERE c.company_id = d.company_id
                      AND c.ex_date > d.ex_date
                      AND c.ex_date <= %s
                      AND c.action_type IN ('split', 'bonus')
                ) ca ON TRUE
                WHERE d.company_id = ANY(%s)
                  AND d.action_type = 'dividend'
                  AND d.cash_dividend_inr IS NOT NULL
                  AND d.cash_dividend_inr > 0
                  AND d.ex_date >= %s
                  AND d.ex_date <= %s
                GROUP BY d.company_id, d.ex_date
                """,
                (as_of, company_ids, start_dt, as_of),
            )
            divs_by_co: dict[str, dict[date, float]] = defaultdict(dict)
            for dr in await cur.fetchall():
                if dr.get("adj_div_inr") is not None:
                    divs_by_co[str(dr["company_id"])][dr["ex_date"]] = float(dr["adj_div_inr"])

        for cid, seq in by_co.items():
            if not seq:
                continue
            valid_seq = [r for r in seq if r.get("adj_close") and float(r["adj_close"]) > 0]
            if not valid_seq:
                continue
            latest = valid_seq[-1]
            latest_dt = latest["trade_date"]
            stale_days = (as_of - latest_dt).days if isinstance(latest_dt, date) else 0
            is_stale_price = stale_days > 7

            # 20-day Average Daily Traded Value (ADTV) in ₹ Crores & deliverable % ([HIGH-09])
            recent_20 = valid_seq[-20:]
            turnovers: list[float] = []
            deliv_pcts: list[float] = []
            for r in recent_20:
                if r.get("turnover_inr_crore") is not None:
                    turnovers.append(float(r["turnover_inr_crore"]))
                elif r.get("volume") is not None:
                    px_for_val = float(r.get("raw_close") or r["adj_close"])
                    turnovers.append((float(r["volume"]) * px_for_val) / 1e7)
                if r.get("delivery_pct") is not None:
                    deliv_pcts.append(float(r["delivery_pct"]))
                elif r.get("delivery_qty") is not None and r.get("volume") and float(r["volume"]) > 0:
                    deliv_pcts.append((float(r["delivery_qty"]) / float(r["volume"])) * 100.0)
            adtv_20d = round(sum(turnovers) / len(turnovers), 2) if turnovers else None
            delivery_pct_20d = round(sum(deliv_pcts) / len(deliv_pcts), 2) if deliv_pcts else None
            days_to_liq_100cr = (
                round(100.0 / (0.10 * adtv_20d), 2)
                if adtv_20d is not None and adtv_20d > 0
                else None
            )

            closes = [float(r["adj_close"]) for r in valid_seq]
            high_52w = max(float(r.get("adj_high") or r["adj_close"]) for r in valid_seq)
            low_52w = min(float(r.get("adj_low") or r["adj_close"]) for r in valid_seq)
            dd_52w = ((closes[-1] - high_52w) / high_52w) * 100.0 if high_52w > 0 else 0.0

            # Build dividend-reinvested Total Return Index (TRI) series + Amihud illiquidity & empirical beta
            co_divs = divs_by_co.get(cid, {})
            tri: list[float] = [1.0]
            rets: list[float] = []
            amihud_terms: list[float] = []
            beta_pairs: list[tuple[float, float]] = []
            for i in range(1, len(valid_seq)):
                prev_px = float(valid_seq[i - 1]["adj_close"])
                cur_px = float(valid_seq[i]["adj_close"])
                cur_dt = valid_seq[i]["trade_date"]
                div_cash = co_divs.get(cur_dt, 0.0) if isinstance(cur_dt, date) else 0.0
                r_tot = ((cur_px + div_cash) / prev_px) - 1.0 if prev_px > 0 else 0.0
                rets.append(r_tot)
                tri.append(tri[-1] * (1.0 + r_tot))
                row_tv = valid_seq[i].get("turnover_inr_crore")
                if row_tv is None and valid_seq[i].get("volume"):
                    row_tv = (float(valid_seq[i]["volume"]) * float(valid_seq[i].get("raw_close") or cur_px)) / 1e7
                if row_tv is not None and float(row_tv) > 0:
                    amihud_terms.append(abs(r_tot) / float(row_tv))
                if isinstance(cur_dt, date) and cur_dt in bench_rets_by_dt:
                    beta_pairs.append((r_tot, bench_rets_by_dt[cur_dt]))

            amihud_1e6 = (
                round((sum(amihud_terms) / len(amihud_terms)) * 1e6, 2)
                if amihud_terms
                else None
            )
            empirical_beta_1y: float | None = None
            downside_capture_pct: float | None = None
            if len(beta_pairs) >= 60:
                mean_s = sum(s for s, _ in beta_pairs) / len(beta_pairs)
                mean_m = sum(m for _, m in beta_pairs) / len(beta_pairs)
                var_m = sum((m - mean_m) ** 2 for _, m in beta_pairs)
                if var_m > 1e-12:
                    cov_sm = sum((s - mean_s) * (m - mean_m) for s, m in beta_pairs)
                    raw_beta = cov_sm / var_m
                    # Blume shrinkage toward 1.0 prevents noisy regression extremes
                    blume_beta = (0.67 * raw_beta) + (0.33 * 1.0)
                    empirical_beta_1y = round(max(0.30, min(2.50, blume_beta)), 2)
                down_pairs = [(s, m) for s, m in beta_pairs if m < 0]
                if len(down_pairs) >= 15:
                    m_down = sum(m for _, m in down_pairs)
                    if m_down < -1e-9:
                        s_down = sum(s for s, _ in down_pairs)
                        downside_capture_pct = round((s_down / m_down) * 100.0, 2)

            # Max drawdown on Total Return Index over lookback window
            peak = tri[0]
            max_dd = 0.0
            for val in tri:
                peak = max(peak, val)
                if peak > 0:
                    dd = ((val - peak) / peak) * 100.0
                    max_dd = min(max_dd, dd)

            # Arithmetic-mean consistent annualized Sharpe & Sortino (requires >= 20 obs)
            ann_vol: float | None = None
            ret_period: float | None = None
            sharpe: float | None = None
            sortino: float | None = None
            if len(rets) >= 19:
                mean_r = sum(rets) / len(rets)
                var_r = sum((x - mean_r) ** 2 for x in rets) / max(1, len(rets) - 1)
                std_d = math.sqrt(var_r)
                ann_vol = round(std_d * math.sqrt(252.0) * 100.0, 2)
                ann_arith_ret = mean_r * 252.0
                ret_period = round((tri[-1] - 1.0) * 100.0, 2)
                if std_d > 1e-9:
                    sharpe = round((ann_arith_ret - rf_annual) / (std_d * math.sqrt(252.0)), 2)
                rf_d = rf_annual / 252.0
                downside = [min(0.0, x - rf_d) for x in rets]
                down_dev = math.sqrt(sum(d * d for d in downside) / len(downside))
                if down_dev > 1e-9:
                    sortino = round((ann_arith_ret - rf_annual) / (down_dev * math.sqrt(252.0)), 2)

            out[cid] = {
                "trade_date": latest_dt,
                "stale_price_days": stale_days,
                "is_stale_price": is_stale_price,
                "series": str(latest.get("series") or "EQ"),
                "asm_gsm_stage": latest.get("asm_gsm_stage"),
                "observations": len(valid_seq),
                "adtv_20d_inr_crore": adtv_20d,
                "delivery_pct_20d": delivery_pct_20d,
                "days_to_liquidate_100cr": days_to_liq_100cr,
                "amihud_illiquidity_1e6": amihud_1e6,
                "empirical_beta_1y": empirical_beta_1y,
                "downside_capture_pct": downside_capture_pct,
                "est_roundtrip_delivery_friction_bps": 24.0,  # NSE STT 20bps RT + stamp/exchange/SEBI ~4bps
                "est_stcg_tax_rate_pct": 20.0,  # Finance Act (No. 2) 2024 STCG
                "est_ltcg_tax_rate_pct": 12.5,  # Finance Act (No. 2) 2024 LTCG
                "high_52w": round(high_52w, 2),
                "low_52w": round(low_52w, 2),
                "drawdown_from_52w_high_pct": round(dd_52w, 2),
                "max_drawdown_pct": round(max_dd, 2),
                "annualized_volatility_pct": ann_vol,
                "window_return_pct": ret_period,
                "sharpe_ratio": sharpe,
                "sortino_ratio": sortino,
            }
        return out

    async def search_concepts(
        self,
        query: str,
        *,
        source_filter: Literal["all", "zerodha_varsity", "custom_lecture"] = "all",
        top_k: int = 5,
        as_of: date | None = None,
    ) -> list[ConceptPassage]:
        """
        Hybrid vector (`chunk_embeddings` cosine `<=>`) + weighted FTS (`search_tsv`)
        retrieval over active `collection='concepts'` chunks (`is_active = TRUE`,
        PIT-filtered via `published_on <= :as_of` when `as_of` is supplied) with
        Reciprocal Rank Fusion, parent deduplication, and neighbor-window expansion.
        """
        _, corpus_hash = await self.get_latest_data_version()
        norm_q = re.sub(r"\s+", " ", query.strip().lower())
        as_of_key = as_of.isoformat() if as_of is not None else "live"
        cache_key = (norm_q, corpus_hash, source_filter, as_of_key)
        if cache_key in self._concepts_cache:
            self._concepts_cache.move_to_end(cache_key)
            return self._concepts_cache[cache_key][:top_k]

        # 1. Embed query via the active LangChain embeddings (`task: search result | query: ...`)
        vec_literal: str | None = None
        if self._embeddings is not None:
            q_vec = await embed_query_text(self._embeddings, query, task="search result")
            vec_literal = "[" + ",".join(f"{v:.7f}" for v in q_vec) + "]"

        kw_query = extract_kw_tokens(query)
        relaxed_or = _build_relaxed_or_tsquery(query)
        source_clause = "" if source_filter == "all" else "AND c.source_name = %s"
        pit_clause = "" if as_of is None else "AND c.published_on <= %s"

        async with self._connection() as conn, conn.cursor() as cur:
            vec_rows: list[dict[str, Any]] = []
            if vec_literal is not None:
                # Best-effort pgvector 0.8 iterative HNSW scan for filtered queries
                try:
                    await cur.execute("SET hnsw.iterative_scan = 'relaxed_order'")
                except psycopg.Error:
                    pass
                params: list[Any] = [
                    vec_literal,
                    settings.embedding_model,
                    settings.embedding_version,
                ]
                if source_filter != "all":
                    params.append(source_filter)
                if as_of is not None:
                    params.append(as_of)
                # `MATERIALIZED` + `vec_dist + 0` forces pgvector HNSW scan before projection
                await cur.execute(
                    f"""
                    WITH relaxed AS MATERIALIZED (
                        SELECT c.chunk_id, c.doc_id, c.source_name, c.doc_type, c.chunk_type,
                               c.parent_id, c.chunk_seq, c.section, c.chapter_no, c.locator,
                               c.breadcrumb, c.text_origin, c.text, d.title,
                               (e.embedding <=> %s::vector) AS vec_dist
                        FROM chunks c
                        JOIN chunk_embeddings e
                          ON e.chunk_id = c.chunk_id
                         AND e.embedding_model = %s
                         AND e.embedding_version = %s
                         AND e.modality = 'text'
                        JOIN documents d ON d.doc_id = c.doc_id
                        WHERE c.collection = 'concepts'
                          AND COALESCE(c.is_active, TRUE) = TRUE
                          AND c.chunk_type IN ('child', 'table', 'proposition', 'summary')
                          {source_clause}
                          {pit_clause}
                        ORDER BY vec_dist
                        LIMIT 25
                    )
                    SELECT chunk_id, doc_id, source_name, doc_type, chunk_type,
                           parent_id, chunk_seq, section, chapter_no, locator,
                           breadcrumb, text_origin, text, title,
                           1.0 - vec_dist AS vec_score
                    FROM relaxed
                    ORDER BY vec_dist + 0
                    LIMIT 20
                    """,
                    (*params,),
                )
                vec_rows = list(await cur.fetchall())

            # Weighted FTS Top-20: combines strict `websearch_to_tsquery` + `kw_tokens`
            # with a relaxed OR branch over meaningful content terms so conversational
            # questions never collapse to 0 FTS hits due to filler words.
            tsq_parts = ["websearch_to_tsquery('english', %s)"]
            fts_params: list[Any] = [query]
            if kw_query:
                tsq_parts.append("plainto_tsquery('simple', %s)")
                fts_params.append(kw_query)
            if relaxed_or:
                tsq_parts.append("to_tsquery('english', %s)")
                fts_params.append(relaxed_or)
            if source_filter != "all":
                fts_params.append(source_filter)
            if as_of is not None:
                fts_params.append(as_of)
            tsq_expr = " || ".join(tsq_parts)

            await cur.execute(
                f"""
                WITH q AS (
                    SELECT {tsq_expr} AS tsq
                )
                SELECT c.chunk_id, c.doc_id, c.source_name, c.doc_type, c.chunk_type,
                       c.parent_id, c.chunk_seq, c.section, c.chapter_no, c.locator,
                       c.breadcrumb, c.text_origin, c.text, d.title,
                       ts_rank_cd(c.search_tsv, q.tsq) AS fts_score
                FROM chunks c
                JOIN documents d ON d.doc_id = c.doc_id
                CROSS JOIN q
                WHERE c.collection = 'concepts'
                  AND COALESCE(c.is_active, TRUE) = TRUE
                  AND c.chunk_type IN ('child', 'table', 'proposition', 'summary')
                  AND c.search_tsv @@ q.tsq
                  {source_clause}
                  {pit_clause}
                ORDER BY fts_score DESC
                LIMIT 20
                """,
                tuple(fts_params),
            )
            fts_rows = list(await cur.fetchall())

        # Release DB connection before external HTTP reranking so pool connections are never held idle
        # CRAG-style S0 relevance floor: when FTS finds 0 lexical matches, drop low-similarity
        # vector-only noise so completely off-topic queries abstain cleanly (S0).
        if not fts_rows and vec_rows:
            vec_rows = [
                r
                for r in vec_rows
                if float(r.get("vec_score") or 0.0) >= settings.min_concept_vector_score
            ]

        # Reciprocal Rank Fusion (k=60) + parent deduplication
        rrf_k = 60.0
        scores: dict[str, float] = defaultdict(float)
        vec_scores: dict[str, float] = {}
        fts_scores: dict[str, float] = {}
        row_by_id: dict[str, dict[str, Any]] = {}

        for rank, r in enumerate(vec_rows, start=1):
            cid = str(r["chunk_id"])
            scores[cid] += 1.0 / (rrf_k + rank)
            vec_scores[cid] = float(r["vec_score"])
            row_by_id[cid] = dict(r)

        for rank, r in enumerate(fts_rows, start=1):
            cid = str(r["chunk_id"])
            scores[cid] += 1.0 / (rrf_k + rank)
            fts_scores[cid] = float(r["fts_score"])
            row_by_id.setdefault(cid, dict(r))

        # Cache at least 5 expanded passages so subsequent `top_k <= 5` calls hit cache
        target_k = max(top_k, 5)
        candidate_cap = max(20, target_k * 3)
        ranked_ids = sorted(scores, key=lambda cid: scores[cid], reverse=True)
        dedup_candidates: list[dict[str, Any]] = []
        seen_parents: set[str] = set()
        for cid in ranked_ids:
            row = row_by_id[cid]
            dedup_key = str(row["parent_id"] or cid)
            if dedup_key in seen_parents:
                continue
            seen_parents.add(dedup_key)
            dedup_candidates.append(row)
            if len(dedup_candidates) >= candidate_cap:
                break

        # Optional neural cross-encoder rerank (e.g. local `bge-reranker-v2-m3`);
        # skipped cleanly in favor of pure RRF when unavailable or on heuristic fallback.
        rerank_scores: dict[str, float] = {}
        if dedup_candidates and isinstance(self._reranker, HttpApiCrossEncoder):
            reranked = await self._reranker.try_rerank(
                query,
                dedup_candidates,
                top_n=target_k,
            )
            if reranked is not None:
                selected = [row for row, _ in reranked]
                rerank_scores = {str(row["chunk_id"]): r_score for row, r_score in reranked}
            else:
                selected = dedup_candidates[:target_k]
        else:
            selected = dedup_candidates[:target_k]

        # Batch-expand hits in at most 2 queries (table parents + narrative neighbor windows)
        table_parent_ids = [
            str(r["parent_id"])
            for r in selected
            if r["chunk_type"] == "table" and r.get("parent_id")
        ]
        narr_reqs = [
            (str(r["parent_id"]), int(r["chunk_seq"]) - 1, int(r["chunk_seq"]) + 1, str(r["chunk_id"]))
            for r in selected
            if r["chunk_type"] != "table" and r.get("parent_id")
        ]
        parent_text_by_id: dict[str, str] = {}
        neighbors_by_cid: dict[str, list[str]] = defaultdict(list)
        if table_parent_ids or narr_reqs:
            async with self._connection() as conn, conn.cursor() as cur:
                if table_parent_ids:
                    await cur.execute(
                        """
                        SELECT chunk_id, text FROM chunks
                        WHERE chunk_id = ANY(%s)
                          AND COALESCE(is_active, TRUE) = TRUE
                        """,
                        (table_parent_ids,),
                    )
                    parent_text_by_id = {
                        str(pr["chunk_id"]): str(pr["text"]) for pr in await cur.fetchall()
                    }

                if narr_reqs:
                    await cur.execute(
                        """
                        SELECT req.target_cid, c.text
                        FROM UNNEST(%s::text[], %s::int[], %s::int[], %s::text[])
                             AS req(parent_id, lo_seq, hi_seq, target_cid)
                        JOIN chunks c
                          ON c.parent_id = req.parent_id
                         AND COALESCE(c.is_active, TRUE) = TRUE
                         AND c.chunk_type = 'child'
                         AND c.chunk_seq BETWEEN req.lo_seq AND req.hi_seq
                        ORDER BY req.target_cid, c.chunk_seq
                        """,
                        (
                            [x[0] for x in narr_reqs],
                            [x[1] for x in narr_reqs],
                            [x[2] for x in narr_reqs],
                            [x[3] for x in narr_reqs],
                        ),
                    )
                    for nr in await cur.fetchall():
                        neighbors_by_cid[str(nr["target_cid"])].append(str(nr["text"]))

        passages: list[ConceptPassage] = []
        for row in selected:
            cid = str(row["chunk_id"])
            parent_id = row.get("parent_id")
            expanded = str(row["text"])

            if row["chunk_type"] == "table" and parent_id:
                p_txt = parent_text_by_id.get(str(parent_id))
                if p_txt is not None:
                    expanded = f"{p_txt}\n\n{row['text']}"
            elif parent_id:
                neighbors = neighbors_by_cid.get(cid)
                if neighbors:
                    expanded = "\n\n".join(neighbors)

            passages.append(
                ConceptPassage(
                    chunk_id=cid,
                    doc_id=str(row["doc_id"]),
                    source_name=row["source_name"],
                    doc_type=str(row["doc_type"]),
                    chunk_type=str(row["chunk_type"]),
                    title=row.get("title"),
                    section=row.get("section"),
                    chapter_no=row.get("chapter_no"),
                    locator=row.get("locator"),
                    breadcrumb=row.get("breadcrumb"),
                    text_origin=row["text_origin"],
                    text=str(row["text"]),
                    expanded_text=expanded,
                    rrf_score=round(scores[cid], 6),
                    vector_score=vec_scores.get(cid),
                    fts_score=fts_scores.get(cid),
                    rerank_score=rerank_scores.get(cid),
                )
            )

        # Bounded LRU eviction for `_concepts_cache`
        self._concepts_cache[cache_key] = passages
        self._concepts_cache.move_to_end(cache_key)
        while len(self._concepts_cache) > settings.concepts_cache_maxsize:
            self._concepts_cache.popitem(last=False)
        return passages[:top_k]

    # =====================================================================
    # PHASE 2 & 3: FILINGS RAG (`CROSS JOIN LATERAL` + SOFT TOC BOOST + SELF-ROUTE)
    # =====================================================================

    async def search_filings(
        self,
        query: str | list[str],
        *,
        company_ids: list[str],
        as_of: date,
        section_tags: list[str] | None = None,
        fiscal_years: list[str] | None = None,
        fiscal_quarters: list[str] | None = None,
        doc_type: Literal["annual_report", "concall"] | None = None,
        section: str | None = None,
        speaker_role: Literal["management", "analyst", "moderator"] | None = None,
        top_k_per_company: int = 4,
        top_k_total: int = 6,
    ) -> list[ConceptPassage]:
        """
        Multi-company `CROSS JOIN LATERAL` hybrid filings search (`collection='filings'`)
        with `published_on <= :as_of`, RIT-RAG soft TOC RRF boost (`section_tags`),
        cross-encoder reranking, and `[child-1, child, child+1]` narrative / full-table expansion.
        """
        if not company_ids:
            return []
        queries = [query] if isinstance(query, str) else [q for q in query[:3] if q.strip()]
        if not queries:
            return []

        tag_set = {t.strip().lower() for t in (section_tags or []) if t.strip()}
        extra_filters: list[str] = []
        filter_params: list[Any] = []
        if fiscal_years:
            extra_filters.append("AND c.fiscal_year = ANY(%s)")
            filter_params.append([fy.upper() for fy in fiscal_years])
        if fiscal_quarters:
            extra_filters.append("AND c.fiscal_quarter = ANY(%s)")
            filter_params.append([fq.upper() for fq in fiscal_quarters])
        if doc_type:
            extra_filters.append("AND c.doc_type = %s")
            filter_params.append(doc_type)
        if section:
            extra_filters.append("AND LOWER(COALESCE(c.section, '')) LIKE %s")
            filter_params.append(f"%{section.strip().lower()}%")
        if speaker_role:
            extra_filters.append("AND c.speaker_role = %s")
            filter_params.append(speaker_role)
        filter_sql = "\n                              ".join(extra_filters)

        rrf_k = 60.0
        scores: dict[str, float] = defaultdict(float)
        vec_scores: dict[str, float] = {}
        fts_scores: dict[str, float] = {}
        row_by_id: dict[str, dict[str, Any]] = {}

        # Pre-compute all query embeddings concurrently BEFORE acquiring a DB pool connection
        query_vec_lits: list[str | None] = [None] * len(queries)
        if self._embeddings is not None and queries:
            q_vecs = await asyncio.gather(
                *(embed_query_text(self._embeddings, q_str, task="search result") for q_str in queries)
            )
            query_vec_lits = ["[" + ",".join(f"{v:.7f}" for v in qv) + "]" for qv in q_vecs]

        async with self._connection() as conn, conn.cursor() as cur:
            try:
                await cur.execute("SET hnsw.iterative_scan = 'relaxed_order'")
            except psycopg.Error:
                pass

            for q_str, vec_lit in zip(queries, query_vec_lits, strict=True):
                # 1. Per-company `CROSS JOIN LATERAL` vector search (`text` + `page_image` modalities)
                if vec_lit is not None:
                    await cur.execute(
                        f"""
                        SELECT lat.*
                        FROM UNNEST(%s::text[]) AS target_co(company_id)
                        CROSS JOIN LATERAL (
                            SELECT c.chunk_id, c.doc_id, c.source_name, c.doc_type, c.chunk_type,
                                   c.parent_id, c.chunk_seq, c.company_id, c.published_on,
                                   c.fiscal_year, c.fiscal_quarter, c.section, c.speaker,
                                   c.speaker_role, c.page_start, c.page_end, c.locator,
                                   c.breadcrumb, c.context, c.text_origin, c.text, c.kw_tokens,
                                   d.title, d.url, ds.canonical_tag,
                                   1.0 - MIN(e.embedding <=> %s::vector) AS vec_score,
                                   ROW_NUMBER() OVER (ORDER BY MIN(e.embedding <=> %s::vector)) AS co_rank
                            FROM chunks c
                            JOIN chunk_embeddings e
                              ON e.chunk_id = c.chunk_id
                             AND e.embedding_model = %s
                             AND e.embedding_version = %s
                             AND e.modality IN ('text', 'page_image')
                            JOIN documents d ON d.doc_id = c.doc_id
                            LEFT JOIN document_sections ds
                              ON ds.doc_id = c.doc_id AND ds.title = c.section
                            WHERE c.collection = 'filings'
                              AND COALESCE(c.is_active, TRUE) = TRUE
                              AND c.company_id = target_co.company_id
                              AND c.published_on <= %s
                              AND c.chunk_type IN ('child', 'table', 'proposition', 'summary', 'visual')
                              {filter_sql}
                            GROUP BY c.chunk_id, d.title, d.url, ds.canonical_tag
                            ORDER BY MIN(e.embedding <=> %s::vector)
                            LIMIT 15
                        ) AS lat
                        """,
                        (
                            company_ids,
                            vec_lit,
                            vec_lit,
                            settings.embedding_model,
                            settings.embedding_version,
                            as_of,
                            *filter_params,
                            vec_lit,
                        ),
                    )
                    for r in await cur.fetchall():
                        cid = str(r["chunk_id"])
                        co_rank = int(r["co_rank"])
                        scores[cid] += 1.0 / (rrf_k + co_rank)
                        vec_scores[cid] = max(vec_scores.get(cid, -1.0), float(r["vec_score"]))
                        row_by_id[cid] = dict(r)

                # 2. Per-company `CROSS JOIN LATERAL` weighted `search_tsv` FTS search
                kw_q = extract_kw_tokens(q_str)
                rel_or = _build_relaxed_or_tsquery(q_str)
                tsq_parts = ["websearch_to_tsquery('english', %s)"]
                tsq_args: list[Any] = [q_str]
                if kw_q:
                    tsq_parts.append("plainto_tsquery('simple', %s)")
                    tsq_args.append(kw_q)
                if rel_or:
                    tsq_parts.append("to_tsquery('english', %s)")
                    tsq_args.append(rel_or)
                tsq_expr = " || ".join(tsq_parts)

                await cur.execute(
                    f"""
                    WITH q AS (SELECT {tsq_expr} AS tsq)
                    SELECT lat.*
                    FROM UNNEST(%s::text[]) AS target_co(company_id)
                    CROSS JOIN q
                    CROSS JOIN LATERAL (
                        SELECT sub.*,
                               ROW_NUMBER() OVER (ORDER BY sub.fts_score DESC) AS co_rank
                        FROM (
                            SELECT DISTINCT ON (c.chunk_id)
                                   c.chunk_id, c.doc_id, c.source_name, c.doc_type, c.chunk_type,
                                   c.parent_id, c.chunk_seq, c.company_id, c.published_on,
                                   c.fiscal_year, c.fiscal_quarter, c.section, c.speaker,
                                   c.speaker_role, c.page_start, c.page_end, c.locator,
                                   c.breadcrumb, c.context, c.text_origin, c.text, c.kw_tokens,
                                   d.title, d.url, ds.canonical_tag,
                                   ts_rank_cd(c.search_tsv, q.tsq) AS fts_score
                            FROM chunks c
                            JOIN documents d ON d.doc_id = c.doc_id
                            LEFT JOIN document_sections ds
                              ON ds.doc_id = c.doc_id AND ds.title = c.section
                            WHERE c.collection = 'filings'
                              AND COALESCE(c.is_active, TRUE) = TRUE
                              AND c.company_id = target_co.company_id
                              AND c.published_on <= %s
                              AND c.chunk_type IN ('child', 'table', 'proposition', 'summary', 'visual')
                              AND c.search_tsv @@ q.tsq
                              {filter_sql}
                            ORDER BY c.chunk_id, ds.canonical_tag NULLS LAST
                        ) sub
                        ORDER BY sub.fts_score DESC
                        LIMIT 15
                    ) AS lat
                    """,
                    (*tsq_args, company_ids, as_of, *filter_params),
                )
                for r in await cur.fetchall():
                    cid = str(r["chunk_id"])
                    co_rank = int(r["co_rank"])
                    scores[cid] += 1.0 / (rrf_k + co_rank)
                    fts_scores[cid] = max(fts_scores.get(cid, 0.0), float(r["fts_score"]))
                    row_by_id.setdefault(cid, dict(r))

        # Release DB connection before external HTTP reranking so pool connections are never held idle
        if not row_by_id:
            return []

        # 3. Soft TOC RRF boost (`+0.012` when `canonical_tag` matches `section_tags`)
        for cid, row in row_by_id.items():
            ctag = str(row.get("canonical_tag") or "").lower()
            if tag_set and ctag in tag_set:
                scores[cid] += 0.012
            row["rrf_score"] = scores[cid]
            row["vec_score"] = vec_scores.get(cid)

        # 4. Deduplicate by `COALESCE(parent_id, chunk_id)` keeping best-RRF child per parent
        ranked_ids = sorted(scores, key=lambda cid: scores[cid], reverse=True)
        dedup_candidates: list[dict[str, Any]] = []
        seen_parents: set[str] = set()
        for cid in ranked_ids:
            row = row_by_id[cid]
            pkey = str(row.get("parent_id") or cid)
            if pkey in seen_parents:
                continue
            seen_parents.add(pkey)
            dedup_candidates.append(row)
            if len(dedup_candidates) >= max(24, top_k_total * 3):
                break

        # 5. Cross-encoder rerank across deduplicated candidates, balancing per-company quota
        reranked = await self._reranker.rerank(
            " ".join(queries),
            dedup_candidates,
            section_tags=section_tags,
            top_n=len(dedup_candidates),
        )
        chosen: list[tuple[dict[str, Any], float]] = []
        per_co_counts: dict[str, int] = defaultdict(int)
        for row, r_score in reranked:
            co_id = str(row.get("company_id") or "")
            if per_co_counts[co_id] >= top_k_per_company:
                continue
            per_co_counts[co_id] += 1
            chosen.append((row, r_score))
            if len(chosen) >= top_k_total:
                break

        # 6. Batch-expand narrative hits to `[child-1, child, child+1]` and tables to full table
        table_parent_ids = [
            str(row["parent_id"])
            for row, _ in chosen
            if row["chunk_type"] == "table" and row.get("parent_id")
        ]
        narr_reqs = [
            (
                str(row["parent_id"]),
                int(row["chunk_seq"]) - 1,
                int(row["chunk_seq"]) + 1,
                str(row["chunk_id"]),
            )
            for row, _ in chosen
            if row["chunk_type"] == "child" and row.get("parent_id")
        ]
        parent_text_by_id: dict[str, str] = {}
        neighbors_by_cid: dict[str, list[str]] = defaultdict(list)
        if table_parent_ids or narr_reqs:
            async with self._connection() as conn, conn.cursor() as cur:
                if table_parent_ids:
                    await cur.execute(
                        "SELECT chunk_id, text FROM chunks WHERE chunk_id = ANY(%s)",
                        (table_parent_ids,),
                    )
                    parent_text_by_id = {
                        str(pr["chunk_id"]): str(pr["text"]) for pr in await cur.fetchall()
                    }
                if narr_reqs:
                    await cur.execute(
                        """
                        SELECT req.target_cid, c.text
                        FROM UNNEST(%s::text[], %s::int[], %s::int[], %s::text[])
                             AS req(parent_id, lo_seq, hi_seq, target_cid)
                        JOIN chunks c
                          ON c.parent_id = req.parent_id
                         AND COALESCE(c.is_active, TRUE) = TRUE
                         AND c.chunk_type = 'child'
                         AND c.chunk_seq BETWEEN req.lo_seq AND req.hi_seq
                        ORDER BY req.target_cid, c.chunk_seq
                        """,
                        (
                            [x[0] for x in narr_reqs],
                            [x[1] for x in narr_reqs],
                            [x[2] for x in narr_reqs],
                            [x[3] for x in narr_reqs],
                        ),
                    )
                    for nr in await cur.fetchall():
                        neighbors_by_cid[str(nr["target_cid"])].append(str(nr["text"]))

        out_passages: list[ConceptPassage] = []
        for row, r_score in chosen:
            cid = str(row["chunk_id"])
            parent_id = row.get("parent_id")
            expanded = str(row["text"])

            if row["chunk_type"] == "table" and parent_id:
                p_txt = parent_text_by_id.get(str(parent_id))
                if p_txt is not None:
                    expanded = f"{p_txt}\n\n{row['text']}"
            elif row["chunk_type"] == "child" and parent_id:
                neighbors = neighbors_by_cid.get(cid)
                if neighbors:
                    expanded = "\n\n".join(neighbors)

            p_start = row.get("page_start")
            p_end = row.get("page_end")
            loc = row.get("locator") or (
                f"p. {p_start}"
                if p_start is not None and (p_end is None or p_end == p_start)
                else (f"pp. {p_start}-{p_end}" if p_start is not None else None)
            )
            src = str(row.get("source_name") or "exchange")
            if src not in (
                "zerodha_varsity",
                "custom_lecture",
                "exchange",
                "nse",
                "bse",
                "company_ir",
                "external_news",
            ):
                src = "exchange"

            out_passages.append(
                ConceptPassage(
                    chunk_id=cid,
                    doc_id=str(row["doc_id"]),
                    collection="filings",
                    source_name=src,  # type: ignore[arg-type]
                    doc_type=str(row["doc_type"]),
                    chunk_type=str(row["chunk_type"]),
                    company_id=row.get("company_id"),
                    fiscal_year=row.get("fiscal_year"),
                    fiscal_quarter=row.get("fiscal_quarter"),
                    canonical_tag=row.get("canonical_tag"),
                    speaker=row.get("speaker"),
                    speaker_role=row.get("speaker_role"),
                    page_start=p_start,
                    page_end=p_end,
                    published_on=row.get("published_on"),
                    url=row.get("url"),
                    title=row.get("title"),
                    section=row.get("section"),
                    locator=loc,
                    breadcrumb=row.get("breadcrumb"),
                    text_origin=row["text_origin"],
                    text=str(row["text"]),
                    expanded_text=expanded,
                    rrf_score=round(scores[cid], 6),
                    vector_score=vec_scores.get(cid),
                    fts_score=fts_scores.get(cid),
                    rerank_score=r_score,
                )
            )
        return out_passages

    async def list_document_sections(
        self,
        company_id: str,
        *,
        as_of: date,
        doc_type: Literal["annual_report", "concall"] | None = None,
        fiscal_year: str | None = None,
    ) -> list[dict[str, Any]]:
        """
        Return lightweight PIT-filtered `document_sections` TOC nodes (`published_on <= :as_of`)
        for RIT-RAG navigation and DeepMind Self-Route long-context escalation.
        """
        clauses = ["d.company_id = %s", "d.published_on <= %s"]
        params: list[Any] = [company_id.upper(), as_of]
        if doc_type:
            clauses.append("d.doc_type = %s")
            params.append(doc_type)
        else:
            clauses.append("d.doc_type IN ('annual_report', 'concall')")
        if fiscal_year:
            clauses.append("(d.period = %s OR d.period LIKE %s)")
            params.extend([fiscal_year.upper(), f"%{fiscal_year.upper()[-2:]}"])
        where_sql = " AND ".join(clauses)

        async with self._connection() as conn, conn.cursor() as cur:
            await cur.execute(
                f"""
                SELECT ds.section_id, ds.doc_id, d.company_id, d.doc_type, d.period,
                       d.title AS doc_title, d.published_on, ds.title, ds.canonical_tag,
                       ds.page_start, ds.page_end, ds.summary
                FROM document_sections ds
                JOIN documents d ON d.doc_id = ds.doc_id
                WHERE {where_sql}
                ORDER BY d.published_on DESC, COALESCE(ds.page_start, 0), ds.section_id
                LIMIT 60
                """,
                tuple(params),
            )
            return [dict(r) for r in await cur.fetchall()]

    async def read_document_section(
        self,
        section_id: str,
        *,
        as_of: date,
        max_tokens: int = 20000,
    ) -> ConceptPassage | None:
        """
        Self-Route long-context escalation: read a full TOC section (`5k–25k` token cap)
        from `chunks` (`parent`, `table`, `visual`) strictly enforcing `d.published_on <= :as_of`.
        """
        async with self._connection() as conn, conn.cursor() as cur:
            await cur.execute(
                """
                SELECT ds.section_id, ds.doc_id, ds.title AS section_title, ds.canonical_tag,
                       ds.page_start, ds.page_end, d.company_id, d.source_name, d.doc_type,
                       d.title AS doc_title, d.period, d.url, d.published_on
                FROM document_sections ds
                JOIN documents d ON d.doc_id = ds.doc_id
                WHERE ds.section_id = %s
                  AND d.published_on <= %s
                """,
                (section_id, as_of),
            )
            sec = await cur.fetchone()
            if not sec:
                return None

            await cur.execute(
                """
                SELECT chunk_id, chunk_type, text_origin, text, page_start, page_end
                FROM chunks
                WHERE doc_id = %s
                  AND section = %s
                  AND COALESCE(is_active, TRUE) = TRUE
                  AND chunk_type IN ('parent', 'table', 'visual')
                ORDER BY chunk_seq
                """,
                (sec["doc_id"], sec["section_title"]),
            )
            rows = list(await cur.fetchall())
            if not rows:
                return None

            parts: list[str] = []
            tok_so_far = 0
            first_chunk_id = str(rows[0]["chunk_id"])
            origin = str(rows[0]["text_origin"])
            for r in rows:
                txt = str(r["text"]).strip()
                if not txt:
                    continue
                t_cnt = estimate_tokens(txt)
                if parts and tok_so_far + t_cnt > max_tokens:
                    break
                parts.append(txt)
                tok_so_far += t_cnt

            full_text = "\n\n".join(parts)
            p_start = sec.get("page_start")
            p_end = sec.get("page_end")
            loc = (
                f"p. {p_start}"
                if p_start is not None and (p_end is None or p_end == p_start)
                else (f"pp. {p_start}-{p_end}" if p_start is not None else sec["section_title"])
            )
            src = str(sec.get("source_name") or "exchange")
            if src not in ("nse", "bse", "company_ir", "exchange"):
                src = "exchange"

            return ConceptPassage(
                chunk_id=first_chunk_id,
                doc_id=str(sec["doc_id"]),
                collection="filings",
                source_name=src,  # type: ignore[arg-type]
                doc_type=str(sec["doc_type"]),
                chunk_type="parent",
                company_id=sec.get("company_id"),
                canonical_tag=sec.get("canonical_tag"),
                page_start=p_start,
                page_end=p_end,
                published_on=sec.get("published_on"),
                url=sec.get("url"),
                title=sec.get("doc_title"),
                section=sec.get("section_title"),
                locator=loc,
                breadcrumb=f"{sec.get('doc_title')} > {sec.get('section_title')}",
                text_origin=origin,  # type: ignore[arg-type]
                text=full_text,
                expanded_text=full_text,
                rrf_score=1.0,
                rerank_score=1.0,
            )

    async def record_query_trace(self, trace: dict[str, Any]) -> None:
        """
        Persist turn telemetry row into `query_traces` using the write connection.

        Uses `ON CONFLICT (trace_id) DO NOTHING` so retried/replayed turns are idempotent.
        """
        async with self._connection(write=True) as conn, conn.cursor() as cur:
            await cur.execute(
                """
                INSERT INTO query_traces (
                    trace_id, thread_id, turn_no, lane, intent, data_version,
                    model_ids, prompt_version, retrieved_chunk_ids, tool_calls, total_ms,
                    rerank_ms, rerank_top_score, grader_outcome, grader_retries,
                    cache_read_tokens, cache_write_tokens, token_cost_usd, per_node_cost_usd,
                    verifier_passed, verifier_regen_count, verifier_stripped_sentences,
                    causal_nli_flags, deadline_hit, node_timings, error_code
                )
                VALUES (
                    %s, %s, %s, %s, %s, %s, %s::jsonb, %s, %s, %s::jsonb, %s,
                    %s, %s, %s, %s,
                    %s, %s, %s, %s::jsonb, %s, %s, %s, %s, %s, %s::jsonb, %s
                )
                ON CONFLICT (trace_id) DO NOTHING
                """,
                (
                    trace["trace_id"],
                    trace["thread_id"],
                    trace.get("turn_no", 1),
                    trace["lane"],
                    trace.get("intent"),
                    trace.get("data_version"),
                    json.dumps(trace.get("model_ids", {})),
                    trace.get("prompt_version", "v2.6.4"),
                    trace.get("retrieved_chunk_ids", []),
                    json.dumps(trace.get("tool_calls", [])),
                    trace.get("total_ms", 0),
                    trace.get("rerank_ms"),
                    trace.get("rerank_top_score"),
                    trace.get("grader_outcome"),
                    trace.get("grader_retries", 0),
                    trace.get("cache_read_tokens", 0),
                    trace.get("cache_write_tokens", 0),
                    trace.get("token_cost_usd"),
                    json.dumps(trace.get("per_node_cost_usd", {})),
                    trace.get("verifier_passed"),
                    trace.get("verifier_regen_count", 0),
                    trace.get("verifier_stripped_sentences", 0),
                    trace.get("causal_nli_flags", 0),
                    bool(trace.get("deadline_hit", False)),
                    json.dumps(trace.get("node_timings", {})),
                    trace.get("error_code"),
                ),
            )

    async def save_report(self, report_payload: dict[str, Any]) -> None:
        """
        Persist a completed Phase 4 QGLP Report DAG artifact into `saved_reports`.

        Idempotently seeds the `user_profile` row first to satisfy `saved_reports.user_id` FK.
        """
        user_id = str(report_payload.get("user_id") or settings.default_user_id)
        report_id = str(report_payload["report_id"])
        company_id = str(report_payload["company_id"])
        as_of_val = report_payload["as_of_date"]
        as_of_dt = date.fromisoformat(as_of_val) if isinstance(as_of_val, str) else as_of_val
        data_version = str(report_payload.get("data_version") or "v2.6")

        async with self._connection(write=True) as conn, conn.cursor() as cur:
            await cur.execute(
                """
                INSERT INTO user_profile (user_id)
                VALUES (%s)
                ON CONFLICT (user_id) DO NOTHING
                """,
                (user_id,),
            )
            await cur.execute(
                """
                INSERT INTO saved_reports (
                    report_id, user_id, company_id, as_of_date, data_version, report_json
                )
                VALUES (%s, %s, %s, %s, %s, %s::jsonb)
                ON CONFLICT (report_id) DO UPDATE SET
                    as_of_date = EXCLUDED.as_of_date,
                    data_version = EXCLUDED.data_version,
                    report_json = EXCLUDED.report_json
                """,
                (
                    report_id,
                    user_id,
                    company_id,
                    as_of_dt,
                    data_version,
                    json.dumps(report_payload, default=str),
                ),
            )

    async def get_saved_report(self, report_id: str) -> dict[str, Any] | None:
        """Fetch a persisted `saved_reports` row by `report_id`."""
        async with self._connection() as conn, conn.cursor() as cur:
            await cur.execute(
                """
                SELECT report_id, user_id, company_id, as_of_date, data_version,
                       report_json, created_at
                FROM saved_reports
                WHERE report_id = %s
                """,
                (report_id,),
            )
            row = await cur.fetchone()
            return dict(row) if row else None

    async def list_saved_reports(
        self,
        *,
        company_id: str | None = None,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        """List recent persisted Phase 4 reports, optionally filtered by `company_id`."""
        async with self._connection() as conn, conn.cursor() as cur:
            if company_id:
                await cur.execute(
                    """
                    SELECT report_id, user_id, company_id, as_of_date, data_version, created_at
                    FROM saved_reports
                    WHERE company_id = %s
                    ORDER BY created_at DESC
                    LIMIT %s
                    """,
                    (company_id, limit),
                )
            else:
                await cur.execute(
                    """
                    SELECT report_id, user_id, company_id, as_of_date, data_version, created_at
                    FROM saved_reports
                    ORDER BY created_at DESC
                    LIMIT %s
                    """,
                    (limit,),
                )
            return [dict(r) for r in await cur.fetchall()]

    async def get_recent_query_traces(self, *, limit: int = 200) -> list[dict[str, Any]]:
        """Fetch recent `query_traces` rows for Phase 4 automated alert threshold evaluation."""
        async with self._connection() as conn, conn.cursor() as cur:
            await cur.execute(
                """
                SELECT trace_id, thread_id, turn_no, lane, intent, data_version,
                       tool_calls, total_ms, rerank_ms,
                       rerank_top_score::float8 AS rerank_top_score,
                       grader_outcome, grader_retries,
                       cache_read_tokens, cache_write_tokens,
                       token_cost_usd::float8 AS token_cost_usd,
                       verifier_passed, verifier_regen_count, verifier_stripped_sentences,
                       causal_nli_flags, deadline_hit, error_code, created_at
                FROM query_traces
                ORDER BY created_at DESC
                LIMIT %s
                """,
                (limit,),
            )
            return [dict(r) for r in await cur.fetchall()]


async def gather_institutional_supplemental_inputs(
    repo: Any,
    company_ids: list[str],
    *,
    basis_by_company: dict[str, Literal["consolidated", "standalone"]],
    as_of: date,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Shared PIT-safe fan-out for `operational_kpis`, `guidance_ledger`, and `consensus_estimates`
    used uniformly across `workflow.py`, `report_dag.py`, `research_tools.py`, and `mcp_server.py`.
    """
    if not company_ids:
        return [], [], []

    async def _safe_fetch(coro: Any) -> list[dict[str, Any]]:
        if coro is None:
            return []
        try:
            res = await coro
            return list(res or [])
        except Exception:  # noqa: BLE001 - optional supplemental tables never fail core turns
            return []

    op_coro = (
        repo.get_operational_kpis(company_ids, as_of=as_of, basis_by_company=basis_by_company)
        if hasattr(repo, "get_operational_kpis")
        else None
    )
    guid_coro = (
        repo.get_guidance_ledger(company_ids, as_of=as_of)
        if hasattr(repo, "get_guidance_ledger")
        else None
    )
    cons_coro = (
        repo.get_consensus_estimates(company_ids, as_of=as_of)
        if hasattr(repo, "get_consensus_estimates")
        else None
    )
    op_kpis, guid_rows, cons_rows = await asyncio.gather(
        _safe_fetch(op_coro),
        _safe_fetch(guid_coro),
        _safe_fetch(cons_coro),
    )
    return op_kpis, guid_rows, cons_rows
