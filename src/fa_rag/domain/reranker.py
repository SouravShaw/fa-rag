"""
Phase 2 Cross-Encoder Reranking & Page-Labelled Retrieval Benchmark (`Recall@10`, `MRR@10`, `nDCG@10`).

Design invariants (v2.6):
- Pluggable `RerankerProtocol` decoupling `DomainRepository.search_filings` from vendor APIs:
  - `HeuristicFinancialCrossEncoder`: deterministic zero-cost Indian financial reranker
    combining `extract_kw_tokens` acronym match, BM25-style IDF lexical coverage,
    soft TOC `canonical_tag` alignment, concall `speaker_role` alignment, and RRF rank prior
    into a calibrated `[0.0, 1.0]` relevance score.
  - `HttpApiCrossEncoder`: async `httpx` client for local HTTP rerankers
    (`llama-server --reranking`, TEI, vLLM at `RERANKER_BASE_URL`), Cohere (`/v2/rerank`),
    or Voyage (`/v1/rerank`) with automatic fallback to `HeuristicFinancialCrossEncoder`.
- Empirical retrieval evaluation (`evaluate_retrieval_benchmark` &
  `compare_plain_vs_contextual_retrieval`) implementing Spec §7 & §9.4 Phase 2 Exit Gates
  (`Recall@10 >= 85%`, `MRR@10`, `nDCG@10`, and Plain-vs-Contextual A/B comparison).
"""

from __future__ import annotations

import asyncio
import logging
import math
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import httpx

from fa_rag.config import settings
from fa_rag.ingestion.chunking import ChunkRecord, extract_kw_tokens

logger = logging.getLogger(__name__)

_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "what",
        "how",
        "did",
        "does",
        "was",
        "were",
        "are",
        "has",
        "have",
        "had",
        "about",
        "into",
        "their",
        "which",
        "show",
        "tell",
        "explain",
        "discuss",
        "report",
        "annual",
        "company",
        "limited",
        "ltd",
    }
)
_WORD_RE = re.compile(r"[a-z0-9]{2,}")


def _content_tokens(text: str) -> list[str]:
    return [t for t in _WORD_RE.findall(text.lower()) if t not in _STOPWORDS]


class RerankerProtocol(Protocol):
    """Async cross-encoder reranker scoring candidate chunks in `[0.0, 1.0]`."""

    async def rerank(
        self,
        query: str,
        candidates: Sequence[dict[str, Any]],
        *,
        section_tags: Sequence[str] | None = None,
        top_n: int = 10,
    ) -> list[tuple[dict[str, Any], float]]: ...


class HeuristicFinancialCrossEncoder:
    """
    Deterministic zero-cost Indian financial cross-encoder reranker.

    Scores each candidate in `[0.0, 1.0]` from:
    1. IDF-weighted content-term coverage (`0.0 .. 0.52`)
    2. Indian financial acronym / statutory code exact match (`extract_kw_tokens`, `0.0 .. 0.22`)
    3. Exact phrase / bigram proximity bonus (`0.0 .. 0.12`)
    4. Soft TOC `canonical_tag` & concall `analyst_qa` alignment (`0.0 .. 0.08`)
    5. Base RRF / vector / FTS retrieval prior (`0.0 .. 0.12`)
    """

    async def rerank(
        self,
        query: str,
        candidates: Sequence[dict[str, Any]],
        *,
        section_tags: Sequence[str] | None = None,
        top_n: int = 10,
    ) -> list[tuple[dict[str, Any], float]]:
        if not candidates:
            return []

        q_toks = _content_tokens(query)
        q_tok_set = set(q_toks)
        q_kw = set(extract_kw_tokens(query).split())
        q_bigrams = {f"{q_toks[i]} {q_toks[i + 1]}" for i in range(len(q_toks) - 1)}
        tag_set = {t.lower() for t in (section_tags or [])}
        wants_qa = any(k in query.lower() for k in ("analyst", "pushback", "q&a", "question"))

        # Compute corpus-local IDF across candidate pool so rare technical terms weigh higher
        n_docs = len(candidates)
        df: Counter[str] = Counter()
        doc_token_sets: list[set[str]] = []
        doc_strings: list[str] = []
        for cand in candidates:
            d_low = " ".join(
                str(cand.get(k) or "")
                for k in ("breadcrumb", "section", "context", "text", "speaker")
            ).lower()
            doc_strings.append(d_low)
            tset = set(_content_tokens(d_low))
            doc_token_sets.append(tset)
            for tok in q_tok_set:
                if tok in tset:
                    df[tok] += 1

        q_weights: dict[str, float] = {
            tok: math.log(1.0 + (n_docs + 1.0) / (df[tok] + 1.0)) for tok in q_tok_set
        }
        tot_q_weight = sum(q_weights.values()) or 1.0

        scored: list[tuple[dict[str, Any], float]] = []
        for idx, cand in enumerate(candidates):
            tset = doc_token_sets[idx]
            d_low = doc_strings[idx]

            # 1. IDF-weighted lexical coverage
            matched_w = sum(w for tok, w in q_weights.items() if tok in tset)
            lex_cov = matched_w / tot_q_weight

            # 2. Financial acronym / statutory code overlap (`CARO`, `Ind-AS 116`, `EV/EBITDA`, `Reg 23(9)`)
            if q_kw:
                existing_kw = str(cand.get("kw_tokens") or "")
                cand_kw = set(
                    (existing_kw if existing_kw else extract_kw_tokens(d_low)).split()
                )
                kw_cov = len(q_kw & cand_kw) / len(q_kw)
            else:
                kw_cov = lex_cov

            # 3. Phrase / bigram match
            bg_cov = (
                sum(1 for bg in q_bigrams if bg in d_low) / len(q_bigrams)
                if q_bigrams
                else 0.0
            )

            # 4. Soft TOC `canonical_tag` + concall `analyst_qa` boost (never hard-excludes!)
            toc_bonus = 0.0
            cand_tag = str(cand.get("canonical_tag") or "").lower()
            if tag_set and cand_tag in tag_set:
                toc_bonus += 0.06
            if wants_qa and (
                cand_tag == "analyst_qa"
                or str(cand.get("speaker_role") or "").lower() == "analyst"
            ):
                toc_bonus += 0.04

            # 5. Base hybrid retrieval prior (RRF + vector similarity)
            rrf_prior = min(0.10, float(cand.get("rrf_score") or 0.0) * 2.5)
            vec_prior = (
                max(0.0, min(0.06, (float(cand["vec_score"]) - 0.5) * 0.15))
                if cand.get("vec_score") is not None
                else 0.0
            )

            raw_score = (
                0.52 * lex_cov
                + 0.22 * kw_cov
                + 0.12 * bg_cov
                + toc_bonus
                + rrf_prior
                + vec_prior
            )
            score = round(max(0.0, min(1.0, raw_score)), 4)
            scored.append((cand, score))

        scored.sort(key=lambda item: (item[1], float(item[0].get("rrf_score") or 0.0)), reverse=True)
        return scored[:top_n]


def _normalize_rerank_url(base_url: str) -> str:
    """Normalize a local reranker base URL to an OpenAI/llama.cpp `/v1/rerank` endpoint."""
    cleaned = base_url.strip().rstrip("/")
    if cleaned.endswith("/rerank"):
        return cleaned
    if cleaned.endswith(("/v1", "/v2")):
        return f"{cleaned}/rerank"
    return f"{cleaned}/v1/rerank"


def _sigmoid(x: float) -> float:
    """Numerically stable logistic sigmoid mapping raw cross-encoder logits to `(0.0, 1.0)`."""
    clamped = max(-60.0, min(60.0, x))
    return 1.0 / (1.0 + math.exp(-clamped))


class HttpApiCrossEncoder:
    """
    Async HTTP cross-encoder supporting local `llama-server --reranking` (`local_http`),
    Cohere (`/v2/rerank`), and Voyage (`/v1/rerank`).
    """

    def __init__(
        self,
        *,
        provider: str,
        api_key: str | None = None,
        model: str = "bge-reranker-v2-m3",
        base_url: str | None = None,
        timeout_seconds: float = 6.0,
    ) -> None:
        self._provider = provider.lower()
        self._api_key = (api_key or "").strip() or None
        self._model = model
        self._base_url = _normalize_rerank_url(base_url) if base_url and base_url.strip() else None
        self._timeout = timeout_seconds
        self._fallback = HeuristicFinancialCrossEncoder()
        self._client_pair: tuple[asyncio.AbstractEventLoop, httpx.AsyncClient] | None = None

    def _resolve_url(self) -> str:
        if self._base_url:
            return self._base_url
        if self._provider == "voyage":
            return "https://api.voyageai.com/v1/rerank"
        if self._provider == "cohere":
            return "https://api.cohere.com/v2/rerank"
        return "http://127.0.0.1:8085/v1/rerank"

    def _get_client(self) -> httpx.AsyncClient:
        loop = asyncio.get_running_loop()
        if (
            self._client_pair is None
            or self._client_pair[0] is not loop
            or self._client_pair[0].is_closed()
            or self._client_pair[1].is_closed
        ):
            self._client_pair = (loop, httpx.AsyncClient(timeout=self._timeout))
        return self._client_pair[1]

    async def try_rerank(
        self,
        query: str,
        candidates: Sequence[dict[str, Any]],
        *,
        section_tags: Sequence[str] | None = None,
        top_n: int = 10,
    ) -> list[tuple[dict[str, Any], float]] | None:
        """
        Score candidates via the configured HTTP cross-encoder, returning `None`
        without heuristic fallback when the server is unreachable or returns no scores.
        """
        if not candidates:
            return []
        docs = [
            " | ".join(
                p
                for p in (
                    str(c.get("breadcrumb") or c.get("title") or ""),
                    str(c.get("context") or ""),
                    str(c.get("text") or ""),
                )
                if p
            )
            for c in candidates
        ]
        url = self._resolve_url()
        payload: dict[str, Any] = {
            "model": self._model,
            "query": query,
            "documents": docs,
            "top_n": min(top_n, len(docs)),
        }
        headers: dict[str, str] = {}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        try:
            client = self._get_client()
            resp = await client.post(
                url,
                headers=headers,
                json=payload,
            )
            resp.raise_for_status()
            body = resp.json()
            items = body.get("results") or body.get("data") or []
            raw_pairs: list[tuple[int, float]] = []
            for item in items:
                idx = int(item["index"])
                if 0 <= idx < len(candidates):
                    rel = float(item.get("relevance_score", 0.0))
                    raw_pairs.append((idx, rel))

            if raw_pairs:
                # `llama-server --reranking` emits raw BGE logits (can be < 0 or > 1).
                # Detect unbounded logits at the batch level and map through sigmoid so
                # ranking order and `[0.0, 1.0]` CRAG thresholds stay intact.
                is_raw_logits = any(score < 0.0 or score > 1.0 for _, score in raw_pairs)
                tag_set = {t.lower() for t in (section_tags or [])}
                out: list[tuple[dict[str, Any], float]] = []
                for idx, raw_rel in raw_pairs:
                    cand = candidates[idx]
                    prob = _sigmoid(raw_rel) if is_raw_logits else max(0.0, min(1.0, raw_rel))
                    if self._provider in ("local_http", "local") and tag_set:
                        cand_tag = str(cand.get("canonical_tag") or "").lower()
                        if cand_tag in tag_set:
                            prob = min(1.0, prob + 0.03)
                    out.append((cand, round(prob, 4)))
                out.sort(key=lambda pair: pair[1], reverse=True)
                return out[:top_n]
        except Exception as exc:  # noqa: BLE001 - resilient fallback to caller / local scorer
            logger.debug("HTTP cross-encoder rerank unavailable: %s", exc)
        return None

    async def rerank(
        self,
        query: str,
        candidates: Sequence[dict[str, Any]],
        *,
        section_tags: Sequence[str] | None = None,
        top_n: int = 10,
    ) -> list[tuple[dict[str, Any], float]]:
        result = await self.try_rerank(
            query, candidates, section_tags=section_tags, top_n=top_n
        )
        if result is not None:
            return result
        return await self._fallback.rerank(
            query, candidates, section_tags=section_tags, top_n=top_n
        )


def build_reranker() -> RerankerProtocol:
    """Construct the active cross-encoder reranker from `settings`."""
    prov = settings.reranker_provider.strip().lower()
    api_key = (
        settings.reranker_api_key.get_secret_value().strip()
        if settings.reranker_api_key is not None
        else ""
    )
    if prov in ("local_http", "local"):
        return HttpApiCrossEncoder(
            provider="local_http",
            api_key=api_key or None,
            model=settings.reranker_model,
            base_url=settings.reranker_base_url or "http://127.0.0.1:8085/v1/rerank",
            timeout_seconds=settings.reranker_timeout_seconds,
        )
    if prov in ("cohere", "voyage") and api_key:
        return HttpApiCrossEncoder(
            provider=prov,
            api_key=api_key,
            model=settings.reranker_model,
            base_url=settings.reranker_base_url,
            timeout_seconds=settings.reranker_timeout_seconds,
        )
    return HeuristicFinancialCrossEncoder()


# =====================================================================
# PAGE-LABELLED RETRIEVAL BENCHMARK (`Recall@10`, `MRR@10`, `nDCG@10`)
# =====================================================================


@dataclass(frozen=True)
class LabelledRetrievalCase:
    """Page-labelled retrieval benchmark query (Spec §7 & §9.4 Phase 2 Exit Gate)."""

    query_id: str
    query: str
    company_id: str
    expected_pages: frozenset[int]
    expected_doc_id: str | None = None
    section_tags: tuple[str, ...] = ()


def score_in_memory_hybrid_chunks(
    query: str,
    chunks: Sequence[ChunkRecord],
    *,
    company_id: str | None = None,
    use_context: bool = True,
    section_tags: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """
    Deterministic in-memory hybrid lexical + `kw_tokens` + soft-TOC RRF candidate generator
    used by offline CI benchmarks to evaluate Plain Hybrid (`use_context=False`) vs.
    Contextual Retrieval (`use_context=True`).
    """
    q_toks = set(_content_tokens(query))
    q_kw = set(extract_kw_tokens(query).split())
    tag_set = {t.lower() for t in (section_tags or [])}

    lex_scored: list[tuple[ChunkRecord, float]] = []
    kw_scored: list[tuple[ChunkRecord, float]] = []

    for ch in chunks:
        if ch.chunk_type == "parent":
            continue
        if company_id and ch.company_id != company_id:
            continue
        ctx_part = (ch.context or "") if use_context else ""
        bc_part = (ch.breadcrumb or "") if use_context else ""
        full_txt = f"{bc_part} {ctx_part} {ch.text}"
        c_toks = set(_content_tokens(full_txt))
        overlap = len(q_toks & c_toks) / max(1, len(q_toks))
        if overlap > 0:
            lex_scored.append((ch, overlap))

        ch_kw = set((ch.kw_tokens or "").split())
        kw_ov = len(q_kw & ch_kw) / max(1, len(q_kw)) if q_kw else 0.0
        if kw_ov > 0:
            kw_scored.append((ch, kw_ov))

    lex_scored.sort(key=lambda x: x[1], reverse=True)
    kw_scored.sort(key=lambda x: x[1], reverse=True)

    rrf: dict[str, float] = {}
    by_id: dict[str, ChunkRecord] = {}
    for rank, (ch, _) in enumerate(lex_scored[:25], start=1):
        rrf[ch.chunk_id] = rrf.get(ch.chunk_id, 0.0) + 1.0 / (60.0 + rank)
        by_id[ch.chunk_id] = ch
    for rank, (ch, _) in enumerate(kw_scored[:25], start=1):
        rrf[ch.chunk_id] = rrf.get(ch.chunk_id, 0.0) + 1.0 / (60.0 + rank)
        by_id[ch.chunk_id] = ch

    out: list[dict[str, Any]] = []
    seen_parents: set[str] = set()
    for cid in sorted(rrf, key=lambda k: rrf[k], reverse=True):
        ch = by_id[cid]
        dedup = ch.parent_id or ch.chunk_id
        if dedup in seen_parents:
            continue
        seen_parents.add(dedup)
        sec_low = (ch.section or "").lower()
        soft_boost = 0.012 if any(t in sec_low for t in tag_set) else 0.0
        out.append(
            {
                "chunk_id": ch.chunk_id,
                "doc_id": ch.doc_id,
                "company_id": ch.company_id,
                "section": ch.section,
                "breadcrumb": ch.breadcrumb if use_context else None,
                "context": ch.context if use_context else None,
                "text": ch.text,
                "kw_tokens": ch.kw_tokens,
                "speaker": ch.speaker,
                "speaker_role": ch.speaker_role,
                "page_start": ch.page_start,
                "page_end": ch.page_end,
                "rrf_score": rrf[cid] + soft_boost,
            }
        )
    return out


async def evaluate_retrieval_benchmark(
    cases: Sequence[LabelledRetrievalCase],
    chunks: Sequence[ChunkRecord],
    *,
    k: int = 10,
    use_context: bool = True,
    reranker: RerankerProtocol | None = None,
) -> dict[str, float]:
    """
    Compute `Recall@k`, `MRR@k`, and `nDCG@k` over page-labelled filing retrieval cases.
    """
    if not cases:
        return {"recall_at_k": 0.0, "mrr_at_k": 0.0, "ndcg_at_k": 0.0}
    scorer = reranker or HeuristicFinancialCrossEncoder()

    hits = 0
    rr_sum = 0.0
    ndcg_sum = 0.0

    for case in cases:
        cands = score_in_memory_hybrid_chunks(
            case.query,
            chunks,
            company_id=case.company_id,
            use_context=use_context,
            section_tags=case.section_tags,
        )
        reranked = await scorer.rerank(
            case.query, cands, section_tags=case.section_tags, top_n=k
        )

        rels: list[int] = []
        first_hit_rank: int | None = None
        for rank, (cand, _) in enumerate(reranked[:k], start=1):
            doc_ok = case.expected_doc_id is None or cand.get("doc_id") == case.expected_doc_id
            p_start = cand.get("page_start")
            p_end = cand.get("page_end") or p_start
            cand_pages = (
                set(range(int(p_start), int(p_end) + 1))
                if p_start is not None and p_end is not None
                else set()
            )
            is_rel = 1 if (doc_ok and bool(cand_pages & case.expected_pages)) else 0
            rels.append(is_rel)
            if is_rel and first_hit_rank is None:
                first_hit_rank = rank

        if first_hit_rank is not None:
            hits += 1
            rr_sum += 1.0 / first_hit_rank

        dcg = sum(rel / math.log2(idx + 2.0) for idx, rel in enumerate(rels))
        ideal_count = min(k, max(1, len(case.expected_pages)))
        idcg = sum(1.0 / math.log2(idx + 2.0) for idx in range(min(ideal_count, sum(rels) or 1)))
        ndcg_sum += (dcg / idcg) if idcg > 0 and dcg > 0 else 0.0

    n = float(len(cases))
    return {
        "recall_at_k": round(hits / n, 4),
        "mrr_at_k": round(rr_sum / n, 4),
        "ndcg_at_k": round(ndcg_sum / n, 4),
    }


async def compare_plain_vs_contextual_retrieval(
    cases: Sequence[LabelledRetrievalCase],
    chunks: Sequence[ChunkRecord],
    *,
    k: int = 10,
) -> dict[str, Any]:
    """
    Benchmark Plain Hybrid (`use_context=False`) vs. Contextual Retrieval (`use_context=True`)
    per Spec §7 & §9.4 ("benchmark plain hybrid vs. Contextual Retrieval before turning on extra complexity").
    """
    plain = await evaluate_retrieval_benchmark(cases, chunks, k=k, use_context=False)
    contextual = await evaluate_retrieval_benchmark(cases, chunks, k=k, use_context=True)
    return {
        "plain_hybrid": plain,
        "contextual_hybrid": contextual,
        "recall_lift": round(contextual["recall_at_k"] - plain["recall_at_k"], 4),
        "ndcg_lift": round(contextual["ndcg_at_k"] - plain["ndcg_at_k"], 4),
    }
