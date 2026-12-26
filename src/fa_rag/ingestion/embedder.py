"""
LangChain embeddings pipeline (local Ollama EmbeddingGemma 2 by default) and PostgreSQL loader.

Design invariants (v2.6):
- Uses the provider-agnostic LangChain `Embeddings` interface (via
  `fa_rag.llm.build_embeddings`): local Ollama `embeddinggemma-2:440m` over raw
  `httpx` (`OllamaMultimodalEmbeddings`), or legacy Google Gemini embeddings.
- Formats text payloads with the shared Google/Gemma prompt prefixes
  (`title: {title_or_none} | text: {content}` for documents and
  `task: search result | query: {query}` for queries; EmbeddingGemma 2's model
  card specifies the identical prefixes). Media (page images) is embedded
  unprefixed into the same unified vector space.
- Asserts exact dimensionality (`settings.embedding_dims`, 768 for
  EmbeddingGemma 2) and L2 unit norm (`|norm - 1| < 1e-4`) on every returned
  vector before writing to `chunk_embeddings`, keeping pgvector cosine
  distance (`<=>`) calibrated even under Matryoshka truncation.
"""

from __future__ import annotations

import asyncio
import math
import struct
import time
from collections.abc import Callable, Sequence

import psycopg
from langchain_core.embeddings import Embeddings

from fa_rag.config import settings
from fa_rag.llm import build_embeddings


def l2_normalize_and_assert(vec: Sequence[float], expected_dims: int) -> list[float]:
    """
    Validate vector shape (`expected_dims`) and enforce unit L2 norm (`|norm - 1| < 1e-4`).

    Guards against unnormalized Matryoshka (MRL) truncations or corrupted zero/NaN vectors.

    Example:
        >>> [round(x, 2) for x in l2_normalize_and_assert([3.0, 4.0], expected_dims=2)]
        [0.6, 0.8]
    """
    # Compute L2 norm in float64 using stdlib `math.hypot` (zero numpy overhead).
    if len(vec) != expected_dims:
        raise ValueError(f"Expected {expected_dims} dims, got ({len(vec)},)")
    vals = [float(x) for x in vec]
    if not all(math.isfinite(x) for x in vals):
        raise ValueError("Invalid non-finite value in embedding vector")
    norm = math.hypot(*vals)
    if not math.isfinite(norm) or norm <= 0.0:
        raise ValueError(f"Invalid zero/non-finite embedding norm: {norm}")
    # Re-normalize when MRL truncation or vendor response drifts from unit length.
    if abs(norm - 1.0) >= 1e-4:
        vals = [x / norm for x in vals]
        norm = math.hypot(*vals)
    if abs(norm - 1.0) >= 1e-4:
        raise AssertionError(f"L2 unit-norm assertion failed after normalization: {norm}")
    # Round to IEEE-754 float32 precision matching pgvector storage.
    return list(struct.unpack(f"{expected_dims}f", struct.pack(f"{expected_dims}f", *vals)))


def format_document_for_embedding(text: str, title: str | None = None) -> str:
    """
    Format a text-only document chunk per the shared Google/Gemma embedding spec:
    `title: {title_or_none} | text: {content}`.

    Example:
        >>> format_document_for_embedding("ROCE = EBIT / Capital Employed", title="Ratios")
        'title: Ratios | text: ROCE = EBIT / Capital Employed'
        >>> format_document_for_embedding("Standalone table", title=None)
        'title: none | text: Standalone table'
    """
    clean_title = title.strip() if title and title.strip() else "none"
    return f"title: {clean_title} | text: {text}"


def format_query_for_embedding(query: str, task: str = "search result") -> str:
    """
    Format a retrieval query per the shared Google/Gemma embedding spec:
    `task: {task} | query: {content}` (e.g. `search result` or `question answering`).

    Example:
        >>> format_query_for_embedding("How is ROCE calculated?")
        'task: search result | query: How is ROCE calculated?'
    """
    return f"task: {task} | query: {query}"


async def embed_document_batch(
    embeddings: Embeddings,
    items: Sequence[tuple[str, str | None]],
    *,
    batch_size: int = 100,
) -> list[list[float]]:
    """
    Asynchronously embed a batch of `(text, title)` document chunks via LangChain's
    `Embeddings.aembed_documents` (chunked into `batch_size` requests for local
    Ollama) and L2-verify every vector.

    Example:
        >>> # vectors = await embed_document_batch(emb, [("ROCE text", "Varsity Ch 1")])
    """
    if not items:
        return []
    formatted = [format_document_for_embedding(text, title=title) for text, title in items]
    raw_vectors: list[list[float]] = []
    for start in range(0, len(formatted), max(1, batch_size)):
        raw_vectors.extend(await embeddings.aembed_documents(formatted[start : start + batch_size]))
    # Fail fast if the API drops or duplicates items so zip() cannot misalign chunk IDs.
    if len(raw_vectors) != len(items):
        raise RuntimeError(
            f"Embedding count mismatch: sent {len(items)} chunks, got {len(raw_vectors)} vectors"
        )
    return [l2_normalize_and_assert(v, settings.embedding_dims) for v in raw_vectors]


async def embed_query_text(
    embeddings: Embeddings,
    query: str,
    *,
    task: str = "search result",
) -> list[float]:
    """
    Asynchronously embed a single retrieval query via LangChain's
    `Embeddings.aembed_query` and L2-verify the returned vector.

    Example:
        >>> # q_vec = await embed_query_text(emb, "What is Ind-AS 116 lease liability?")
    """
    raw_vec = await embeddings.aembed_query(format_query_for_embedding(query, task=task))
    return l2_normalize_and_assert(raw_vec, settings.embedding_dims)


async def embed_page_image(
    embeddings: Embeddings,
    image_png: bytes,
) -> list[float]:
    """
    Embed one rendered PNG page image into the shared text+image vector space.

    Requires a multimodal embeddings client exposing `aembed_image` (local
    Ollama EmbeddingGemma 2 `440m`+); media is sent unprefixed per the model card.
    """
    aembed_image = getattr(embeddings, "aembed_image", None)
    if aembed_image is None:
        raise TypeError(
            "Active embeddings client has no aembed_image(); page-image embedding "
            "requires a multimodal provider (EMBEDDING_PROVIDER=ollama with a "
            "vision-capable model such as embeddinggemma-2:440m)."
        )
    raw_vec = await aembed_image(image_png)
    return l2_normalize_and_assert(raw_vec, settings.embedding_dims)


async def embed_missing_chunks_for_collection(
    collection: str = "concepts",
    *,
    dsn: str | None = None,
    batch_limit: int = 500,
    api_batch_size: int = 100,
    # Per-batch ceiling: generous for local Ollama cold model loads (first
    # request after `keep_alive` expiry can take minutes on CPU).
    request_timeout: float = 300.0,
    on_progress: Callable[[int, int, float], None] | None = None,
    embeddings: Embeddings | None = None,
    conn: psycopg.AsyncConnection[object] | None = None,
) -> int:
    """
    Backfill missing `chunk_embeddings` rows for `collection` (`'concepts'` or `'filings'`)
    under the active `(embedding_model, embedding_version)` version lock.

    Indexes granular `child`, `table`, `proposition`, `summary`, and `visual` chunks
    (parent chunks are excluded and expanded via neighbor/parent queries after reranking).
    """
    active_embeddings = embeddings or build_embeddings()

    async def _run_with_conn(active_conn: psycopg.AsyncConnection[object]) -> int:
        async with active_conn.cursor() as cur:
            await cur.execute(
                """
                SELECT c.chunk_id, c.breadcrumb, c.context, c.text
                FROM chunks c
                LEFT JOIN chunk_embeddings e
                  ON e.chunk_id = c.chunk_id
                 AND e.embedding_model = %s
                 AND e.embedding_version = %s
                 AND e.modality = 'text'
                WHERE c.collection = %s
                  AND COALESCE(c.is_active, TRUE) = TRUE
                  AND c.chunk_type IN ('child', 'table', 'proposition', 'summary', 'visual')
                  AND e.chunk_id IS NULL
                ORDER BY c.doc_id, c.chunk_seq
                LIMIT %s
                """,
                (
                    settings.embedding_model,
                    settings.embedding_version,
                    collection,
                    batch_limit,
                ),
            )
            rows = await cur.fetchall()
            if not rows:
                return 0

            total = len(rows)
            embedded_so_far = 0

            for start in range(0, total, api_batch_size):
                batch_rows = rows[start : start + api_batch_size]
                items: list[tuple[str, str | None]] = [
                    ("\n".join(p for p in (breadcrumb, context, text) if p), breadcrumb)
                    for _, breadcrumb, context, text in batch_rows
                ]
                t0 = time.perf_counter()
                vectors = await asyncio.wait_for(
                    embed_document_batch(active_embeddings, items, batch_size=len(items)),
                    timeout=request_timeout,
                )

                await cur.executemany(
                    """
                    INSERT INTO chunk_embeddings (
                        chunk_id, embedding_model, embedding_version, modality, embedding
                    )
                    VALUES (%s, %s, %s, 'text', %s::vector)
                    ON CONFLICT (chunk_id, embedding_model, embedding_version, modality) DO NOTHING
                    """,
                    [
                        (
                            chunk_id,
                            settings.embedding_model,
                            settings.embedding_version,
                            "[" + ",".join(f"{v:.7f}" for v in vec) + "]",
                        )
                        for (chunk_id, _, _, _), vec in zip(batch_rows, vectors, strict=True)
                    ],
                )
                await active_conn.commit()
                embedded_so_far += len(batch_rows)
                if on_progress is not None:
                    on_progress(embedded_so_far, total, time.perf_counter() - t0)

            return embedded_so_far

    if conn is not None:
        return await _run_with_conn(conn)

    conn_str = dsn or settings.require_database_url()
    async with await psycopg.AsyncConnection.connect(conn_str) as owned_conn:
        return await _run_with_conn(owned_conn)


async def embed_missing_concept_chunks(
    dsn: str | None = None,
    batch_limit: int = 500,
    api_batch_size: int = 100,
    request_timeout: float = 60.0,
    on_progress: Callable[[int, int, float], None] | None = None,
) -> int:
    """Backfill missing `chunk_embeddings` rows for `collection='concepts'`."""
    return await embed_missing_chunks_for_collection(
        "concepts",
        dsn=dsn,
        batch_limit=batch_limit,
        api_batch_size=api_batch_size,
        request_timeout=request_timeout,
        on_progress=on_progress,
    )


async def embed_missing_filing_chunks(
    dsn: str | None = None,
    batch_limit: int = 500,
    api_batch_size: int = 100,
    request_timeout: float = 60.0,
    on_progress: Callable[[int, int, float], None] | None = None,
) -> int:
    """Backfill missing `chunk_embeddings` rows for `collection='filings'` (Annual Reports & Concalls)."""
    return await embed_missing_chunks_for_collection(
        "filings",
        dsn=dsn,
        batch_limit=batch_limit,
        api_batch_size=api_batch_size,
        request_timeout=request_timeout,
        on_progress=on_progress,
    )


async def embed_all_missing_filing_chunks(
    dsn: str | None = None,
    page_size: int = 500,
    api_batch_size: int = 100,
    request_timeout: float = 60.0,
    on_progress: Callable[[int, int, float], None] | None = None,
) -> int:
    """Loop until every active `collection='filings'` chunk has a text embedding (reusing client & DB conn)."""
    embeddings = build_embeddings()
    conn_str = dsn or settings.require_database_url()
    total_embedded = 0
    async with await psycopg.AsyncConnection.connect(conn_str) as conn:
        while True:
            count = await embed_missing_chunks_for_collection(
                "filings",
                batch_limit=page_size,
                api_batch_size=api_batch_size,
                request_timeout=request_timeout,
                on_progress=on_progress,
                embeddings=embeddings,
                conn=conn,
            )
            total_embedded += count
            if count < page_size:
                break
    return total_embedded


async def upsert_page_image_embedding(
    chunk_id: str,
    vector: Sequence[float],
    *,
    dsn: str | None = None,
) -> None:
    """
    Persist an L2-verified 1-page visual embedding (`modality='page_image'`, raw unprefixed
    multimodal EmbeddingGemma 2 vector) alongside text embeddings in `chunk_embeddings`.
    """
    norm_vec = l2_normalize_and_assert(vector, settings.embedding_dims)
    vec_literal = "[" + ",".join(f"{v:.7f}" for v in norm_vec) + "]"
    conn_str = dsn or settings.require_database_url()
    async with await psycopg.AsyncConnection.connect(conn_str) as conn, conn.cursor() as cur:
        await cur.execute(
            """
            INSERT INTO chunk_embeddings (
                chunk_id, embedding_model, embedding_version, modality, embedding
            )
            VALUES (%s, %s, %s, 'page_image', %s::vector)
            ON CONFLICT (chunk_id, embedding_model, embedding_version, modality) DO UPDATE SET
                embedding = EXCLUDED.embedding
            """,
            (
                chunk_id,
                settings.embedding_model,
                settings.embedding_version,
                vec_literal,
            ),
        )
        await conn.commit()


async def embed_and_upsert_page_image(
    embeddings: Embeddings,
    chunk_id: str,
    image_png: bytes,
    *,
    dsn: str | None = None,
) -> None:
    """Embed one rendered PNG page with the multimodal client and persist it as `page_image`."""
    vector = await embed_page_image(embeddings, image_png)
    await upsert_page_image_embedding(chunk_id, vector, dsn=dsn)
