"""
Async PostgreSQL 16 repository helpers for schema migrations and concept persistence.

Design invariants (v2.6):
- Every query runs via async `psycopg` against the single PostgreSQL 16 backbone.
- `chunks` rows are **immutable** (`ON CONFLICT (chunk_id) DO NOTHING`) because
  long-term memory (`FindingSpec.chunk_id`) and `QuotedFigure` citations hold
  foreign keys to `chunk_id`. Re-embedding swaps vectors in `chunk_embeddings`
  without ever deleting or mutating existing `chunks`.
- `concepts_corpus_hash` tracks a deterministic SHA-256 over all Varsity chapters
  and custom lectures so adding/editing a lecture invalidates the `Learn` cache.

Example:
    >>> applied = await apply_migrations()  # doctest: +SKIP
    >>> digest = await refresh_concepts_corpus_hash()  # doctest: +SKIP
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Iterable
from pathlib import Path
from urllib.parse import unquote, urlparse

import psycopg
from psycopg import sql as psql
from psycopg.rows import dict_row

from fa_rag.config import settings
from fa_rag.ingestion.chunking import ChunkRecord, DocumentRecord, SectionRecord

logger = logging.getLogger(__name__)


def format_db_target(dsn: str) -> str:
    """Return a credential-safe `host:port/db` display string from a PostgreSQL DSN."""
    parsed = urlparse(dsn)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 5432
    db_name = parsed.path.lstrip("/") or "postgres"
    return f"{host}:{port}/{db_name}"


async def sync_readonly_role(
    conn: psycopg.AsyncConnection[object],
    *,
    primary_dsn: str,
    readonly_dsn: str | None = None,
) -> str | None:
    """
    Ensure the configured least-privilege read-only role (from `DATABASE_READONLY_URL`,
    e.g. `fa_rag_ro`) has `LOGIN`, its configured password, `default_transaction_read_only=on`,
    and `SELECT`/`EXECUTE` grants on `public` without ever hardcoding passwords in SQL files.
    """
    ro_str = readonly_dsn or (
        settings.database_readonly_url.get_secret_value()
        if settings.database_readonly_url is not None
        else None
    )
    if not ro_str:
        return None

    rw_parsed = urlparse(primary_dsn)
    ro_parsed = urlparse(ro_str)
    ro_user = unquote(ro_parsed.username or "").strip()
    ro_password = unquote(ro_parsed.password or "")
    rw_user = unquote(rw_parsed.username or "").strip()
    db_name = unquote(ro_parsed.path.lstrip("/") or rw_parsed.path.lstrip("/") or "fa_rag")

    # Skip if readonly DSN reuses the primary role or has no distinct username/password
    if not ro_user or not ro_password or ro_user == rw_user:
        return None

    try:
        async with conn.cursor() as cur:
            await cur.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (ro_user,))
            exists = await cur.fetchone() is not None
        if exists:
            await conn.execute(
                psql.SQL(
                    "ALTER ROLE {} WITH LOGIN PASSWORD {} NOSUPERUSER NOCREATEDB NOCREATEROLE"
                ).format(psql.Identifier(ro_user), psql.Literal(ro_password))
            )
        else:
            await conn.execute(
                psql.SQL(
                    "CREATE ROLE {} WITH LOGIN PASSWORD {} NOSUPERUSER NOCREATEDB NOCREATEROLE"
                ).format(psql.Identifier(ro_user), psql.Literal(ro_password))
            )
        await conn.execute(
            psql.SQL("ALTER ROLE {} SET default_transaction_read_only = on").format(
                psql.Identifier(ro_user)
            )
        )
        await conn.execute(
            psql.SQL("GRANT CONNECT ON DATABASE {} TO {}").format(
                psql.Identifier(db_name), psql.Identifier(ro_user)
            )
        )
        await conn.execute(
            psql.SQL("GRANT USAGE ON SCHEMA public TO {}").format(psql.Identifier(ro_user))
        )
        await conn.execute(
            psql.SQL("GRANT SELECT ON ALL TABLES IN SCHEMA public TO {}").format(
                psql.Identifier(ro_user)
            )
        )
        await conn.execute(
            psql.SQL("GRANT EXECUTE ON ALL FUNCTIONS IN SCHEMA public TO {}").format(
                psql.Identifier(ro_user)
            )
        )
        await conn.execute(
            psql.SQL(
                "ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT SELECT ON TABLES TO {}"
            ).format(psql.Identifier(ro_user))
        )
        await conn.execute(
            psql.SQL(
                "ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT EXECUTE ON FUNCTIONS TO {}"
            ).format(psql.Identifier(ro_user))
        )
        return ro_user
    except psycopg.errors.InsufficientPrivilege as exc:
        logger.debug("Skipping readonly role sync for %s (insufficient privilege): %s", ro_user, exc)
        return None


async def apply_migrations(
    dsn: str | None = None,
    migrations_dir: Path | None = None,
    *,
    force: bool = False,
    connect_timeout: int = 5,
) -> list[str]:
    """
    Execute SQL migration files in lexical order against PostgreSQL 16 under a
    session-level advisory lock, recording applied checksums in `schema_migrations`.

    Skips already-applied migrations by default (`force=False`) so repeated `init-db`
    calls are safely idempotent while still allowing forced re-application when needed.
    """
    conn_str = dsn or settings.require_database_url()
    mig_dir = migrations_dir or settings.migrations_dir
    applied: list[str] = []

    # Sort filenames lexically (`001_...`, `002_...`) so schema dependencies apply in order.
    sql_files = sorted(mig_dir.glob("*.sql"))
    lock_id = 74612026
    connect_kwargs: dict[str, object] = {"autocommit": True}
    if "connect_timeout" not in conn_str:
        connect_kwargs["connect_timeout"] = connect_timeout
    try:
        conn_cm = await psycopg.AsyncConnection.connect(conn_str, **connect_kwargs)
    except psycopg.OperationalError as exc:
        target = format_db_target(conn_str)
        raise RuntimeError(
            f"Could not connect to PostgreSQL at {target} ({type(exc).__name__}: {exc}). "
            "Ensure Docker Desktop is running and start PostgreSQL with: docker compose up -d"
        ) from exc

    async with conn_cm as conn:
        await conn.execute("SELECT pg_advisory_lock(%s)", (lock_id,))
        try:
            await conn.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    filename   TEXT PRIMARY KEY,
                    checksum   TEXT NOT NULL,
                    applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                )
                """
            )
            async with conn.cursor() as cur:
                await cur.execute("SELECT filename, checksum FROM schema_migrations")
                existing = {str(row[0]): str(row[1]) for row in await cur.fetchall()}

            for path in sql_files:
                sql = path.read_text(encoding="utf-8")
                checksum = hashlib.sha256(sql.encode("utf-8")).hexdigest()[:24]
                if not force and path.name in existing and existing[path.name] == checksum:
                    continue
                await conn.execute(sql)
                await conn.execute(
                    """
                    INSERT INTO schema_migrations (filename, checksum, applied_at)
                    VALUES (%s, %s, NOW())
                    ON CONFLICT (filename) DO UPDATE SET
                        checksum = EXCLUDED.checksum,
                        applied_at = NOW()
                    """,
                    (path.name, checksum),
                )
                applied.append(path.name)
            await sync_readonly_role(conn, primary_dsn=conn_str)
        finally:
            await conn.execute("SELECT pg_advisory_unlock(%s)", (lock_id,))
    return applied


async def persist_concept_bundle(
    doc: DocumentRecord,
    sections: Iterable[SectionRecord],
    chunks: Iterable[ChunkRecord],
    dsn: str | None = None,
) -> tuple[int, int]:
    """
    Persist a concept document (Varsity chapter or custom lecture), its TOC tree,
    and its parent/child/table chunks inside a single ACID transaction.

    Args:
        doc: Document-level metadata record (`documents` row).
        sections: Hierarchical TOC sections (`document_sections` rows).
        chunks: Parent, child, and table chunks (`chunks` rows).
        dsn: Optional PostgreSQL DSN override; defaults to `settings.require_database_url()`.

    Returns:
        `(num_sections_written, num_chunks_processed)`.

    Example:
        >>> n_sec, n_chk = await persist_concept_bundle(doc, sections, chunks)  # doctest: +SKIP
    """
    conn_str = dsn or settings.require_database_url()
    # Materialize iterables once so we can both iterate and return exact counts.
    sections_list = list(sections)
    chunks_list = list(chunks)

    async with await psycopg.AsyncConnection.connect(conn_str) as conn:
        async with conn.cursor() as cur:
            # 1. Upsert document metadata (hash updates when source chapter/lecture edits).
            await cur.execute(
                """
                INSERT INTO documents (doc_id, company_id, source_name, doc_type, title, period, url, published_on, hash)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (doc_id) DO UPDATE SET
                    title = EXCLUDED.title,
                    url = EXCLUDED.url,
                    published_on = EXCLUDED.published_on,
                    hash = EXCLUDED.hash
                """,
                (
                    doc.doc_id,
                    doc.company_id,
                    doc.source_name,
                    doc.doc_type,
                    doc.title,
                    doc.period,
                    doc.url,
                    doc.published_on,
                    doc.hash,
                ),
            )

            # 2. Upsert hierarchical TOC sections (`document_sections`) in one batch.
            if sections_list:
                await cur.executemany(
                    """
                    INSERT INTO document_sections (section_id, doc_id, parent_section_id, title, canonical_tag, page_start, page_end, summary)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (section_id) DO UPDATE SET
                        title = EXCLUDED.title,
                        canonical_tag = EXCLUDED.canonical_tag,
                        page_start = EXCLUDED.page_start,
                        page_end = EXCLUDED.page_end,
                        summary = EXCLUDED.summary
                    """,
                    [
                        (
                            sec.section_id,
                            sec.doc_id,
                            sec.parent_section_id,
                            sec.title,
                            sec.canonical_tag,
                            sec.page_start,
                            sec.page_end,
                            sec.summary,
                        )
                        for sec in sections_list
                    ],
                )

            # 3. Insert parent/standalone chunks BEFORE child chunks so the self-referential
            #    `chunks.parent_id -> chunks.chunk_id` foreign key always resolves cleanly.
            #    Note: `ON CONFLICT` keeps chunk text immutable for historical citations while
            #    soft-retiring superseded chunks (`is_active = FALSE`) for the same `doc_id`
            #    so edits never surface stale duplicate passages during retrieval.
            ordered_chunks = sorted(
                chunks_list, key=lambda c: (0 if c.parent_id is None else 1, c.chunk_seq)
            )
            active_chunk_ids = [ch.chunk_id for ch in ordered_chunks]
            if active_chunk_ids:
                await cur.execute(
                    """
                    UPDATE chunks
                    SET is_active = FALSE
                    WHERE doc_id = %s
                      AND NOT (chunk_id = ANY(%s))
                    """,
                    (doc.doc_id, active_chunk_ids),
                )
            if ordered_chunks:
                await cur.executemany(
                    """
                    INSERT INTO chunks (
                        chunk_id, doc_id, collection, source_name, chunk_type, parent_id, chunk_seq,
                        company_id, published_on, fiscal_year, fiscal_quarter, doc_type, section,
                        speaker, speaker_role, chapter_no, page_start, page_end, locator,
                        breadcrumb, context, text_origin, text, kw_tokens, is_active
                    )
                    VALUES (
                        %s, %s, %s, %s, %s, %s, %s,
                        %s, %s, %s, %s, %s, %s,
                        %s, %s, %s, %s, %s, %s,
                        %s, %s, %s, %s, %s, TRUE
                    )
                    ON CONFLICT (chunk_id) DO UPDATE SET
                        is_active = TRUE
                    """,
                    [
                        (
                            ch.chunk_id,
                            ch.doc_id,
                            ch.collection,
                            ch.source_name,
                            ch.chunk_type,
                            ch.parent_id,
                            ch.chunk_seq,
                            ch.company_id,
                            ch.published_on,
                            ch.fiscal_year,
                            ch.fiscal_quarter,
                            ch.doc_type,
                            ch.section,
                            ch.speaker,
                            ch.speaker_role,
                            ch.chapter_no,
                            ch.page_start,
                            ch.page_end,
                            ch.locator,
                            ch.breadcrumb,
                            ch.context,
                            ch.text_origin,
                            ch.text,
                            ch.kw_tokens,
                        )
                        for ch in ordered_chunks
                    ],
                )
        await conn.commit()
    return len(sections_list), len(chunks_list)


async def persist_filing_bundle(
    doc: DocumentRecord,
    sections: Iterable[SectionRecord],
    chunks: Iterable[ChunkRecord],
    dsn: str | None = None,
) -> tuple[int, int]:
    """
    Persist an Annual Report or Earnings Concall filing document, its hierarchical
    TOC (`document_sections`), and its immutable `collection='filings'` chunks
    (with automatic soft-retirement of superseded chunks on re-ingestion).
    """
    return await persist_concept_bundle(doc, sections, chunks, dsn=dsn)


async def list_db_company_symbols(
    *,
    active_only: bool = False,
    dsn: str | None = None,
) -> list[str]:
    """Return all `nse_symbol` values currently registered in PostgreSQL `companies`."""
    conn_str = dsn or settings.require_database_url()
    where_sql = "WHERE status = 'active_nifty50'" if active_only else ""
    async with (
        await psycopg.AsyncConnection.connect(conn_str, row_factory=dict_row) as conn,
        conn.cursor() as cur,
    ):
            await cur.execute(
                f"""
                SELECT nse_symbol
                FROM companies
                {where_sql}
                ORDER BY
                    CASE status
                        WHEN 'active_nifty50' THEN 0
                        WHEN 'former_nifty50' THEN 1
                        ELSE 2
                    END,
                    nse_symbol
                """
            )
            rows = await cur.fetchall()
    return [str(r["nse_symbol"]).strip().upper() for r in rows if r.get("nse_symbol")]


async def get_ingested_filing_hashes(
    *,
    company_id: str | None = None,
    dsn: str | None = None,
) -> set[str]:
    """Return SHA-256 content hashes already persisted in `documents` for `annual_report`/`concall`."""
    conn_str = dsn or settings.require_database_url()
    async with (
        await psycopg.AsyncConnection.connect(conn_str, row_factory=dict_row) as conn,
        conn.cursor() as cur,
    ):
        if company_id:
            await cur.execute(
                """
                SELECT hash
                FROM documents
                WHERE doc_type IN ('annual_report', 'concall')
                  AND company_id = %s
                """,
                (company_id.strip().upper(),),
            )
        else:
            await cur.execute(
                """
                SELECT hash
                FROM documents
                WHERE doc_type IN ('annual_report', 'concall')
                """
            )
        rows = await cur.fetchall()
    return {str(r["hash"]) for r in rows if r.get("hash")}


async def refresh_concepts_corpus_hash(dsn: str | None = None) -> str:
    """
    Compute a deterministic SHA-256 fingerprint across all indexed concept docs
    (Varsity chapters + custom lecture texts/PDFs) and store it in `data_versions`.

    Used by the `Learn` lane cache key so stale cached explanations are bypassed
    whenever a chapter or lecture changes.

    Args:
        dsn: Optional PostgreSQL DSN override; defaults to `settings.require_database_url()`.

    Returns:
        24-character hex digest summarizing the current `concepts` corpus state.

    Example:
        >>> digest = await refresh_concepts_corpus_hash()  # doctest: +SKIP
    """
    conn_str = dsn or settings.require_database_url()
    async with await psycopg.AsyncConnection.connect(conn_str, row_factory=dict_row) as conn:
        async with conn.cursor() as cur:
            # `ORDER BY doc_id` keeps the hash deterministic regardless of Postgres scan order.
            await cur.execute(
                """
                SELECT doc_id, hash FROM documents
                WHERE doc_type IN ('varsity_chapter', 'lecture_text', 'lecture_pdf')
                ORDER BY doc_id
                """
            )
            rows = await cur.fetchall()
            digest = hashlib.sha256(
                "\n".join(f"{r['doc_id']}:{r['hash']}" for r in rows).encode("utf-8")
            ).hexdigest()[:24]
            # Store a short version key (`concepts-<12hex>`) alongside the full 24-char digest.
            await cur.execute(
                """
                INSERT INTO data_versions (version_id, concepts_corpus_hash, notes)
                VALUES (%s, %s, %s)
                ON CONFLICT (version_id) DO UPDATE SET
                    concepts_corpus_hash = EXCLUDED.concepts_corpus_hash,
                    loaded_at = NOW()
                """,
                (f"concepts-{digest[:12]}", digest, f"{len(rows)} concept docs indexed"),
            )
        await conn.commit()
    return digest


async def verify_database_integrity(
    *,
    filings_dir: Path | None = None,
    quarantine_dir: Path = Path("data/quarantine"),
    dsn: str | None = None,
) -> dict[str, object]:
    """
    Cross-verify PostgreSQL relational/vector integrity and local filing PDF health.

    Checks:
      - Prices: no null/non-positive closes, no OHLC `high < low`, no future trade dates,
        and every registered company present on the latest `trade_date`.
      - Financials & Shareholding: no null `available_from`, every company has financials
        and shareholding rows.
      - Chunks & Embeddings: zero orphan chunks, zero orphan embeddings, and 100% of
        active embeddable chunks embedded for the active `embedding_model`/`embedding_version`.
      - Local PDFs: every `.pdf` under `filings_dir` passes `%PDF-` / `%%EOF` validation.

    Returns:
        Structured report dict with `passed`, `summary`, `failures`, `warnings`,
        and `bad_eof_symbols`.
    """
    from fa_rag.ingestion.bse_downloader import is_valid_pdf_file

    conn_str = dsn or settings.require_database_url()
    f_dir = filings_dir or settings.filings_dir
    failures: list[str] = []
    warnings: list[str] = []
    summary: dict[str, object] = {}

    async with (
        await psycopg.AsyncConnection.connect(conn_str, row_factory=dict_row) as conn,
        conn.cursor() as cur,
    ):
        # 1. Core table counts
        counts: dict[str, int] = {}
        for tbl in (
            "companies",
            "prices",
            "corporate_actions",
            "financials",
            "shareholding",
            "rpt_transactions",
            "documents",
            "chunks",
            "chunk_embeddings",
            "metric_coverage_matrix",
        ):
            await cur.execute(psql.SQL("SELECT COUNT(*) AS n FROM {}").format(psql.Identifier(tbl)))
            row = await cur.fetchone()
            counts[tbl] = int(row["n"]) if row else 0
        summary["counts"] = counts

        # 2. Price & OHLC integrity
        await cur.execute(
            """
            SELECT
                MIN(trade_date) AS min_dt,
                MAX(trade_date) AS max_dt,
                COUNT(DISTINCT company_id) AS n_companies,
                COUNT(*) FILTER (WHERE close IS NULL OR close <= 0) AS bad_close,
                COUNT(*) FILTER (WHERE high < low) AS bad_ohlc,
                COUNT(*) FILTER (WHERE trade_date > CURRENT_DATE + 1) AS future_dt
            FROM prices
            """
        )
        p_row = await cur.fetchone() or {}
        summary["prices"] = {
            "min_date": str(p_row["min_dt"]) if p_row.get("min_dt") else None,
            "max_date": str(p_row["max_dt"]) if p_row.get("max_dt") else None,
            "companies": int(p_row.get("n_companies") or 0),
            "bad_close": int(p_row.get("bad_close") or 0),
            "bad_ohlc": int(p_row.get("bad_ohlc") or 0),
            "future_dates": int(p_row.get("future_dt") or 0),
        }
        if int(p_row.get("bad_close") or 0) > 0:
            failures.append(f"prices has {p_row['bad_close']} null/non-positive close rows")
        if int(p_row.get("bad_ohlc") or 0) > 0:
            failures.append(f"prices has {p_row['bad_ohlc']} rows with high < low")
        if int(p_row.get("future_dt") or 0) > 0:
            failures.append(f"prices has {p_row['future_dt']} future trade_date rows")

        await cur.execute(
            """
            SELECT c.company_id
            FROM companies c
            WHERE c.company_id NOT IN (
                SELECT company_id FROM prices
                WHERE trade_date = (SELECT MAX(trade_date) FROM prices)
            )
            ORDER BY c.company_id
            """
        )
        missing_latest_px = [str(r["company_id"]) for r in await cur.fetchall()]
        summary["missing_latest_price_symbols"] = missing_latest_px
        if missing_latest_px:
            failures.append(
                f"companies missing latest Bhavcopy price ({len(missing_latest_px)}): "
                + ", ".join(missing_latest_px)
            )

        # 3. Financials & Shareholding coverage + PIT hygiene
        await cur.execute("SELECT COUNT(*) AS n FROM financials WHERE available_from IS NULL")
        null_pit = int((await cur.fetchone() or {}).get("n") or 0)
        summary["null_financials_available_from"] = null_pit
        if null_pit > 0:
            failures.append(f"financials has {null_pit} rows with NULL available_from")

        await cur.execute(
            """
            SELECT c.company_id
            FROM companies c
            WHERE NOT EXISTS (SELECT 1 FROM financials f WHERE f.company_id = c.company_id)
            ORDER BY c.company_id
            """
        )
        missing_fin = [str(r["company_id"]) for r in await cur.fetchall()]
        if missing_fin:
            failures.append(
                f"companies missing financials ({len(missing_fin)}): {', '.join(missing_fin)}"
            )

        await cur.execute(
            """
            SELECT c.company_id
            FROM companies c
            WHERE NOT EXISTS (SELECT 1 FROM shareholding s WHERE s.company_id = c.company_id)
            ORDER BY c.company_id
            """
        )
        missing_shp = [str(r["company_id"]) for r in await cur.fetchall()]
        if missing_shp:
            failures.append(
                f"companies missing shareholding ({len(missing_shp)}): {', '.join(missing_shp)}"
            )

        # 4. Chunks & Embeddings integrity
        await cur.execute(
            """
            SELECT COUNT(*) AS n
            FROM chunks c
            LEFT JOIN documents d ON d.doc_id = c.doc_id
            WHERE d.doc_id IS NULL
            """
        )
        orphan_chunks = int((await cur.fetchone() or {}).get("n") or 0)
        if orphan_chunks > 0:
            failures.append(f"chunks has {orphan_chunks} orphan rows without a parent document")

        await cur.execute(
            """
            SELECT COUNT(*) AS n
            FROM chunk_embeddings e
            LEFT JOIN chunks c ON c.chunk_id = e.chunk_id
            WHERE c.chunk_id IS NULL
            """
        )
        orphan_emb = int((await cur.fetchone() or {}).get("n") or 0)
        if orphan_emb > 0:
            failures.append(f"chunk_embeddings has {orphan_emb} orphan rows without a chunk")

        await cur.execute(
            """
            SELECT c.collection, COUNT(*) AS n
            FROM chunks c
            LEFT JOIN chunk_embeddings e
              ON e.chunk_id = c.chunk_id
             AND e.embedding_model = %s
             AND e.embedding_version = %s
             AND e.modality = 'text'
            WHERE COALESCE(c.is_active, TRUE) = TRUE
              AND c.chunk_type IN ('child', 'table', 'proposition', 'summary', 'visual')
              AND e.chunk_id IS NULL
            GROUP BY c.collection
            ORDER BY c.collection
            """,
            (settings.embedding_model, settings.embedding_version),
        )
        missing_emb_rows = await cur.fetchall()
        missing_emb = {str(r["collection"]): int(r["n"]) for r in missing_emb_rows}
        summary["missing_active_text_embeddings"] = missing_emb
        for coll, n_miss in missing_emb.items():
            if n_miss > 0:
                failures.append(
                    f"collection '{coll}' has {n_miss} active embeddable chunks missing text embeddings"
                )

        await cur.execute(
            """
            SELECT modality, COUNT(*) AS n
            FROM chunk_embeddings
            GROUP BY modality
            ORDER BY modality
            """
        )
        summary["embeddings_by_modality"] = {
            str(r["modality"]): int(r["n"]) for r in await cur.fetchall()
        }

        # 5. Informational warnings (missing concalls)
        await cur.execute(
            """
            SELECT c.company_id
            FROM companies c
            WHERE NOT EXISTS (
                SELECT 1 FROM documents d
                WHERE d.company_id = c.company_id AND d.doc_type = 'concall'
            )
            ORDER BY c.company_id
            """
        )
        no_concall = [str(r["company_id"]) for r in await cur.fetchall()]
        summary["companies_without_concalls"] = no_concall
        if no_concall:
            warnings.append(
                f"companies with 0 concall transcripts ({len(no_concall)}): "
                + ", ".join(no_concall)
            )

    # 6. Local filing PDF integrity (`%PDF-` + `%%EOF`)
    bad_pdfs: list[str] = []
    bad_eof_symbols: set[str] = set()
    if f_dir.exists():
        for pdf_path in sorted(f_dir.rglob("*.pdf")):
            if not is_valid_pdf_file(pdf_path):
                bad_pdfs.append(str(pdf_path.relative_to(f_dir)))
                bad_eof_symbols.add(pdf_path.parent.name.upper())
    summary["bad_eof_pdfs"] = bad_pdfs
    if bad_pdfs:
        failures.append(
            f"{len(bad_pdfs)} truncated/corrupted PDF(s) on disk (backfill via fetch-bse-fallback): "
            + ", ".join(bad_pdfs[:10])
        )

    # 7. Quarantined XBRL files warning
    if quarantine_dir.exists():
        q_files = sorted(p.name for p in quarantine_dir.glob("*.json"))
        summary["quarantined_xbrl_files"] = len(q_files)
        if q_files:
            warnings.append(f"{len(q_files)} quarantined XBRL report(s) in {quarantine_dir}")
    else:
        summary["quarantined_xbrl_files"] = 0

    return {
        "passed": len(failures) == 0,
        "summary": summary,
        "failures": failures,
        "warnings": warnings,
        "bad_eof_symbols": sorted(bad_eof_symbols),
    }
