"""
Typer CLI entrypoint (`fa-rag`) for Phase 0 database setup and concept ingestion.

Typical local workflow:
  1. `uv run fa-rag init-db`                 -> Apply PostgreSQL 16 + pgvector DDL
  2. `uv run fa-rag ingest-varsity --persist` -> Crawl Varsity FA & store chunks
  3. `uv run fa-rag ingest-lectures --persist`-> Chunk local lectures in data/lectures/
  4. `uv run fa-rag embed-concepts`          -> Populate chunk_embeddings via local Ollama embeddings

Example:
    $ uv run fa-rag seed-companies
    $ uv run fa-rag ask "What is TCS ROE?" --stateless
"""

from __future__ import annotations

import asyncio
import sys
from collections.abc import Coroutine
from datetime import date, datetime
from pathlib import Path
from typing import Annotated, Any, TypeVar

import typer

from fa_rag.config import settings
from fa_rag.db import (
    apply_migrations,
    get_ingested_filing_hashes,
    list_db_company_symbols,
    persist_concept_bundle,
    persist_filing_bundle,
    refresh_concepts_corpus_hash,
    verify_database_integrity,
)
from fa_rag.domain.repository import DomainRepository
from fa_rag.graph.runtime import open_postgres_checkpointer
from fa_rag.graph.workflow import build_phase1_graph
from fa_rag.ingestion.concept_graph import persist_concept_edges
from fa_rag.ingestion.embedder import (
    embed_all_missing_filing_chunks,
    embed_missing_concept_chunks,
    embed_missing_filing_chunks,
)
from fa_rag.ingestion.filings_ingestor import (
    embed_filing_page_images,
    find_filing_path_by_hash,
    ingest_filings_directory,
)
from fa_rag.ingestion.lecture_ingestor import ingest_lectures_directory
from fa_rag.ingestion.market_data import (
    fetch_nse_bhavcopy_days,
    fetch_nse_corporate_actions,
    parse_nse_bhavcopy_file,
)
from fa_rag.ingestion.nse_downloader import (
    NSE_HEADERS,
    _warm_nse_session,
    fetch_multiple_symbols_xbrl,
)
from fa_rag.ingestion.nse_filings_downloader import (
    NSE_PDF_TIMEOUT,
    fetch_symbol_pdf_filings,
)
from fa_rag.ingestion.seed_loader import DEFAULT_SEED_PATH, load_seed_catalog, persist_seed_catalog
from fa_rag.ingestion.varsity_scraper import crawl_varsity_modules
from fa_rag.ingestion.xbrl_loader import (
    ingest_xbrl_directory,
    persist_corporate_actions,
    persist_prices,
    refresh_metric_coverage_matrix,
)
from fa_rag.llm import acheck_embedding_provider, build_embeddings_or_none

app = typer.Typer(help="Fundamental Analysis AI Assistant (v2.6) — Phase 0 CLI")
_T = TypeVar("_T")


def _run_async(coro: Coroutine[Any, Any, _T]) -> _T:
    """
    Execute an async coroutine on a `psycopg`-compatible event loop.

    On Windows, Python defaults to `ProactorEventLoop`, which `psycopg` async rejects
    with `InterfaceError`. Passing `loop_factory=asyncio.SelectorEventLoop` avoids
    both that error and Python 3.14's deprecated `set_event_loop_policy()` API.

    Example:
        >>> result = _run_async(apply_migrations())  # doctest: +SKIP
    """
    if sys.platform == "win32":
        return asyncio.run(coro, loop_factory=asyncio.SelectorEventLoop)
    return asyncio.run(coro)


@app.command("init-db")
def init_db() -> None:
    """Apply PostgreSQL 16 + pgvector migrations and initialize LangGraph checkpoint tables.

    Example:
        $ uv run fa-rag init-db
    """

    async def _run() -> None:
        applied = await apply_migrations()
        async with open_postgres_checkpointer(run_setup=True):
            pass
        mig_msg = (
            f"Applied migrations: {', '.join(applied)}"
            if applied
            else "All migrations already up to date"
        )
        typer.echo(f"{mig_msg} + initialized LangGraph AsyncPostgresSaver tables.")

    try:
        _run_async(_run())
    except RuntimeError as exc:
        typer.echo(f"Database initialization failed: {exc}", err=True)
        raise typer.Exit(code=1) from None


@app.command("ingest-varsity")
def ingest_varsity(
    url: Annotated[
        list[str] | None,
        typer.Option(
            help="Optional Varsity module URL(s) to crawl; defaults to settings.varsity_module_urls "
            "(Fundamental Analysis + Sector Analysis)."
        ),
    ] = None,
    persist: Annotated[bool, typer.Option(help="Persist scraped chunks into PostgreSQL.")] = False,
    limit: Annotated[
        int | None,
        typer.Option(help="Optional cap on chapters per module (for quick tests)."),
    ] = None,
    delay: Annotated[
        float, typer.Option(help="Polite crawl delay in seconds between requests.")
    ] = 1.0,
) -> None:
    """
    Crawl configured Zerodha Varsity modules (Fundamental Analysis + Sector Analysis)
    and split chapters into Parent/Child/Table chunks under `collection='concepts'`.

    By default runs as a dry-run exporting JSON artifacts to `data/varsity/<module_slug>/`
    so you can inspect chunk quality before passing `--persist` to write to PostgreSQL.

    Example:
        $ uv run fa-rag ingest-varsity --limit 2
        $ uv run fa-rag ingest-varsity --persist
    """

    async def _run() -> None:
        target_urls = url or list(settings.varsity_module_urls)
        bundles = await crawl_varsity_modules(
            module_urls=target_urls,
            delay_seconds=delay,
            limit_per_module=limit,
        )
        total_chunks = sum(len(c) for _, _, c in bundles)
        typer.echo(
            f"Scraped {len(bundles)} Varsity chapters across {len(target_urls)} module(s) "
            f"-> {total_chunks} chunks (saved under data/varsity/<module_slug>/)."
        )
        if persist:
            for doc, sections, chunks in bundles:
                await persist_concept_bundle(doc, sections, chunks)
            digest = await refresh_concepts_corpus_hash()
            typer.echo(f"Persisted to PostgreSQL. concepts_corpus_hash={digest}")

    _run_async(_run())


@app.command("ingest-lectures")
def ingest_lectures(
    lectures_dir: Annotated[
        Path,
        typer.Option(help="Directory with .jsonl/.json/.txt/.md/.pdf lecture files."),
    ] = settings.lectures_dir,
    persist: Annotated[bool, typer.Option(help="Persist lecture chunks into PostgreSQL.")] = False,
) -> None:
    """
    Ingest custom lecture JSONL/JSON/texts/PDFs into unified `concepts` collection chunks.

    Exports JSON inspection artifacts to `data/processed_lectures/` and optionally
    writes them to PostgreSQL when `--persist` is enabled.

    Example:
        $ uv run fa-rag ingest-lectures --persist
    """

    async def _run() -> None:
        bundles = ingest_lectures_directory(lectures_dir=lectures_dir)
        if not bundles:
            typer.echo(f"No .jsonl/.json/.txt/.md/.pdf lecture files found in {lectures_dir}")
            return
        total_chunks = sum(len(c) for _, _, c in bundles)
        child_chunks = sum(sum(1 for ch in c if ch.chunk_type == "child") for _, _, c in bundles)
        typer.echo(
            f"Ingested {len(bundles)} lectures -> {child_chunks} child chunks "
            f"({total_chunks} total incl. parents; saved under data/processed_lectures/)."
        )
        if persist:
            for doc, sections, chunks in bundles:
                await persist_concept_bundle(doc, sections, chunks)
            digest = await refresh_concepts_corpus_hash()
            typer.echo(f"Persisted to PostgreSQL. concepts_corpus_hash={digest}")

    _run_async(_run())


@app.command("embed-concepts")
def embed_concepts(
    batch_limit: Annotated[int, typer.Option(help="Max chunks to embed in this run.")] = 500,
    api_batch_size: Annotated[
        int, typer.Option(help="Chunks per embedding request (committed incrementally).")
    ] = 50,
) -> None:
    """Embed missing `concepts` chunks via the active embeddings (768 dims, L2 unit-norm verified).

    Example:
        $ uv run fa-rag embed-concepts --batch-limit 200 --api-batch-size 50
    """

    def _report(done: int, total: int, elapsed: float) -> None:
        typer.echo(f"  [{done}/{total}] committed batch in {elapsed:.2f}s")

    async def _run() -> int:
        await acheck_embedding_provider()
        return await embed_missing_concept_chunks(
            batch_limit=batch_limit,
            api_batch_size=api_batch_size,
            on_progress=_report,
        )

    count = _run_async(_run())
    typer.echo(f"Embedded {count} concept chunks into chunk_embeddings.")


@app.command("fetch-nse-filings")
def fetch_nse_filings(
    symbol: Annotated[
        list[str] | None,
        typer.Option(
            "--symbol",
            "-s",
            help="NSE symbol(s) to fetch (repeatable, e.g. -s TCS -s INFY -s HDFCBANK).",
        ),
    ] = None,
    all_nifty50: Annotated[
        bool, typer.Option(help="Fetch Annual Reports & Concalls for all 61 seeded catalog symbols.")
    ] = False,
    all_db: Annotated[
        bool,
        typer.Option(
            help="Fetch Annual Reports & Concalls for all companies registered in PostgreSQL `companies`."
        ),
    ] = False,
    active_only: Annotated[
        bool,
        typer.Option(
            help="When used with `--all-db`, restrict to `status='active_nifty50'`."
        ),
    ] = False,
    output_dir: Annotated[
        Path, typer.Option(help="Destination folder for PDFs and `.meta.json` sidecars.")
    ] = settings.filings_dir,
    limit_ar: Annotated[
        int, typer.Option(help="Max Annual Report PDFs per symbol (0 to skip).")
    ] = 2,
    limit_concall: Annotated[
        int, typer.Option(help="Max Concall Transcript PDFs per symbol (0 to skip).")
    ] = 4,
    lookback_days: Annotated[
        int, typer.Option(help="Announcement lookback window in days for Concall Transcripts.")
    ] = 450,
    include_agm: Annotated[
        bool, typer.Option(help="Also include AGM/EGM transcripts (excluded by default).")
    ] = False,
    delay: Annotated[
        float, typer.Option(help="Polite delay in seconds between NSE requests.")
    ] = 0.8,
    persist: Annotated[
        bool, typer.Option(help="Parse downloaded PDFs and persist into PostgreSQL + refresh coverage.")
    ] = False,
    embed: Annotated[
        bool, typer.Option(help="Embed all missing filing chunks per symbol via Gemini Embedding 2.")
    ] = False,
    prefer_docling: Annotated[
        bool, typer.Option(help="Use Docling layout/table parser when installed (falls back to pypdf).")
    ] = True,
) -> None:
    """
    Download official Annual Report & Concall Transcript PDFs + PIT `.meta.json` sidecars
    directly from NSE's Annual Reports & Corporate Announcements APIs into `data/filings/<SYMBOL>/`.

    When `--persist` or `--embed` is enabled, runs as a resumable per-symbol pipeline
    (`fetch -> SHA-256 skip check -> parse -> persist -> embed`), checkpointing each
    company directly into PostgreSQL so interrupted runs resume cleanly.

    Example:
        $ uv run fa-rag fetch-nse-filings --all-db --limit-ar 1 --limit-concall 4 --persist --embed --no-prefer-docling
        $ uv run fa-rag fetch-nse-filings -s TCS -s INFY -s HDFCBANK --persist --embed
    """
    import time as _time

    import httpx

    if not (all_db or all_nifty50 or symbol):
        raise typer.BadParameter("Pass at least one --symbol/-s, --all-nifty50, or --all-db.")

    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "fetch_filings.log"

    def _emit(msg: str) -> None:
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    async def _run() -> None:
        if all_db:
            targets = await list_db_company_symbols(active_only=active_only)
        elif all_nifty50:
            targets = [c.nse_symbol for c in load_seed_catalog().companies]
        else:
            targets = [s.strip().upper() for s in (symbol or []) if s.strip()]

        if not targets:
            _emit("No target company symbols resolved.")
            return

        known_ids = set(targets) | {c.company_id for c in load_seed_catalog().companies}
        _emit(
            f"Starting resumable NSE PDF filings pipeline for {len(targets)} symbol(s) -> {output_dir} "
            f"(AR<={limit_ar}, Concall<={limit_concall}, lookback={lookback_days}d, "
            f"persist={persist}, embed={embed}, prefer_docling={prefer_docling}; log: {log_path})"
        )

        tot_ar = tot_cc = tot_skip = tot_fail = tot_docs = tot_chunks = tot_embedded = 0
        total_syms = len(targets)

        async with httpx.AsyncClient(
            headers=NSE_HEADERS,
            timeout=NSE_PDF_TIMEOUT,
            follow_redirects=True,
        ) as client:
            await _warm_nse_session(client)
            for idx, sym in enumerate(targets, start=1):
                t0 = _time.perf_counter()
                try:
                    st = await fetch_symbol_pdf_filings(
                        sym,
                        output_root=output_dir,
                        limit_annual_reports=limit_ar,
                        limit_concalls=limit_concall,
                        lookback_days=lookback_days,
                        delay_seconds=delay,
                        include_agm=include_agm,
                        client=client,
                        on_log=_emit,
                    )
                    tot_ar += st["ar_downloaded"]
                    tot_cc += st["concall_downloaded"]
                    tot_skip += st["skipped_existing"]
                    tot_fail += st["failed"]

                    sym_docs = sym_chunks = sym_emb = sym_img = 0
                    if persist or embed:
                        skip_hashes = await get_ingested_filing_hashes(company_id=sym)
                        bundles = ingest_filings_directory(
                            filings_dir=output_dir / sym,
                            prefer_docling=prefer_docling,
                            skip_hashes=skip_hashes,
                            known_company_ids=known_ids,
                        )
                        for doc, sections, chunks in bundles:
                            await persist_filing_bundle(doc, sections, chunks)
                            sym_docs += 1
                            sym_chunks += len(chunks)
                            if embed and settings.embed_page_images:
                                src_pdf = find_filing_path_by_hash(output_dir / sym, doc.hash)
                                if src_pdf is not None:
                                    sym_img += await embed_filing_page_images(src_pdf, chunks)
                        tot_docs += sym_docs
                        tot_chunks += sym_chunks

                        if embed and sym_chunks > 0:
                            sym_emb = await embed_all_missing_filing_chunks(
                                page_size=500, api_batch_size=50
                            )
                            tot_embedded += sym_emb

                    elapsed = _time.perf_counter() - t0
                    _emit(
                        f"[{idx}/{total_syms}] {sym} DONE: ar={st['ar_downloaded']} "
                        f"concall={st['concall_downloaded']} skipped={st['skipped_existing']} "
                        f"failed={st['failed']} | persisted_docs={sym_docs} chunks={sym_chunks} "
                        f"embedded={sym_emb} page_images={sym_img} ({elapsed:.1f}s)"
                    )
                except Exception as exc:  # noqa: BLE001 - isolate per-symbol failures in batch runs
                    tot_fail += 1
                    _emit(f"[{idx}/{total_syms}] {sym} ERROR (continuing batch): {exc}")
                await asyncio.sleep(delay)

        _emit(
            f"NSE PDF batch complete across {total_syms} symbol(s): "
            f"ar={tot_ar}, concall={tot_cc}, skipped_existing={tot_skip}, failed={tot_fail}, "
            f"persisted_docs={tot_docs}, persisted_chunks={tot_chunks}."
        )

        if persist or embed:
            cov_rows, version_id = await refresh_metric_coverage_matrix()
            _emit(f"Refreshed metric_coverage_matrix ({cov_rows} rows) -> data_version={version_id}")

        if embed:
            # Final sweep embeds any previously un-embedded chunks left over from earlier runs.
            def _emb_prog(done: int, total: int, elapsed: float) -> None:
                _emit(f"  embed sweep [{done}/{total}] committed batch in {elapsed:.2f}s")

            extra_emb = await embed_all_missing_filing_chunks(
                page_size=500, api_batch_size=50, on_progress=_emb_prog
            )
            tot_embedded += extra_emb
            _emit(f"Embedding complete: total_embedded={tot_embedded} filing chunks.")

    _run_async(_run())


@app.command("fetch-bse-fallback")
def fetch_bse_fallback(
    symbol: Annotated[
        list[str] | None,
        typer.Option("--symbol", "-s", help="Company ID / NSE symbol(s) to backfill from BSE."),
    ] = None,
    ar: Annotated[bool, typer.Option(help="Fetch Annual Report PDFs from BSE.")] = True,
    concall: Annotated[bool, typer.Option(help="Fetch Concall Transcript PDFs from BSE.")] = True,
    xbrl: Annotated[bool, typer.Option(help="Fetch XBRL XML attachments from BSE.")] = False,
    limit_ar: Annotated[int, typer.Option(help="Max Annual Reports per symbol.")] = 1,
    limit_concall: Annotated[int, typer.Option(help="Max Concall Transcripts per symbol.")] = 4,
    persist: Annotated[bool, typer.Option(help="Ingest downloaded filings into PostgreSQL.")] = False,
    embed: Annotated[bool, typer.Option(help="Embed newly ingested filing chunks.")] = False,
) -> None:
    """Backfill missing Annual Reports, Concall Transcripts, or XBRLs from BSE India."""
    from fa_rag.ingestion.bse_downloader import fetch_bse_fallback_for_symbols
    from fa_rag.ingestion.embedder import embed_all_missing_filing_chunks
    from fa_rag.ingestion.seed_loader import load_seed_catalog
    from fa_rag.ingestion.xbrl_loader import refresh_metric_coverage_matrix

    catalog = load_seed_catalog()
    bse_map = {c.company_id.upper(): (c.bse_code or "") for c in catalog.companies}
    sym_to_cid = {c.nse_symbol.upper(): c.company_id.upper() for c in catalog.companies}
    requested = [sym_to_cid.get(s.upper(), s.upper()) for s in (symbol or [])]
    targets = [(cid, bse_map.get(cid, "")) for cid in requested if bse_map.get(cid)]
    if not targets:
        typer.echo("No valid symbols with bse_code found.", err=True)
        raise typer.Exit(code=1)

    async def _run() -> None:
        totals = await fetch_bse_fallback_for_symbols(
            targets,
            filings_dir=settings.filings_dir,
            xbrl_dir=Path("data/xbrl"),
            fetch_ar=ar,
            fetch_concall=concall,
            fetch_xbrl=xbrl,
            limit_ar=limit_ar,
            limit_concall=limit_concall,
            progress_cb=lambda msg: typer.echo(msg),
        )
        typer.echo(f"BSE fallback summary: {totals}")
        if persist:
            for cid, _ in targets:
                co_dir = settings.filings_dir / cid
                if co_dir.exists():
                    skip_hashes = await get_ingested_filing_hashes(company_id=cid)
                    bundles = ingest_filings_directory(
                        co_dir,
                        prefer_docling=True,
                        skip_hashes=skip_hashes,
                        known_company_ids={cid},
                    )
                    for doc, sections, chunks in bundles:
                        await persist_filing_bundle(doc, sections, chunks)
                        if embed and settings.embed_page_images:
                            src_pdf = find_filing_path_by_hash(co_dir, doc.hash)
                            if src_pdf is not None:
                                await embed_filing_page_images(src_pdf, chunks)
            if xbrl:
                xbrl_summary = await ingest_xbrl_directory(Path("data/xbrl"), persist=True)
                typer.echo(
                    f"Persisted BSE XBRLs -> Reg-33 passed={xbrl_summary['reg33_passed']} "
                    f"quarantined={xbrl_summary['reg33_quarantined']}, "
                    f"Reg-31={xbrl_summary['reg31_parsed']}, Reg-23(9)={xbrl_summary['reg23_9_parsed']}."
                )
            cov_rows, version_id = await refresh_metric_coverage_matrix()
            typer.echo(f"Refreshed metric_coverage_matrix ({cov_rows} rows) -> {version_id}")
        if embed:
            n_emb = await embed_all_missing_filing_chunks(page_size=500, api_batch_size=50)
            typer.echo(f"Embedded {n_emb} filing chunks.")

    _run_async(_run())


@app.command("ingest-filings")
def ingest_filings(
    filings_dir: Annotated[
        Path,
        typer.Option(
            help="Directory containing Annual Report / Earnings Concall PDFs, Markdown, or text files."
        ),
    ] = settings.filings_dir,
    persist: Annotated[
        bool,
        typer.Option(
            help="Persist filing documents, canonical TOC sections, and chunks into PostgreSQL."
        ),
    ] = False,
    prefer_docling: Annotated[
        bool,
        typer.Option(help="Use Docling layout/table parser when installed (falls back to pypdf)."),
    ] = True,
    embed_page_images_opt: Annotated[
        bool,
        typer.Option(
            "--embed-page-images",
            help="After persisting, render & embed 1-page images for visual/table chunks (Ollama vision).",
        ),
    ] = False,
) -> None:
    """Ingest Annual Reports & Earnings Concalls (Concall Dialogue State-Machine + Table Preserver).

    Example:
        $ uv run fa-rag ingest-filings --filings-dir data/filings --persist
    """

    async def _run() -> None:
        bundles = ingest_filings_directory(
            filings_dir=filings_dir, prefer_docling=prefer_docling
        )
        if not bundles:
            typer.echo(f"No .pdf/.md/.txt filing files found in {filings_dir}")
            return
        total_chunks = sum(len(c) for _, _, c in bundles)
        table_chunks = sum(sum(1 for ch in c if ch.chunk_type == "table") for _, _, c in bundles)
        typer.echo(
            f"Parsed {len(bundles)} filing document(s) -> {total_chunks} chunks "
            f"({table_chunks} intact table chunks)."
        )
        if persist:
            for doc, sections, chunks in bundles:
                await persist_filing_bundle(doc, sections, chunks)
            if embed_page_images_opt:
                await acheck_embedding_provider()
                n_img = 0
                for doc, _sections, chunks in bundles:
                    src_pdf = find_filing_path_by_hash(filings_dir, doc.hash)
                    if src_pdf is not None:
                        n_img += await embed_filing_page_images(src_pdf, chunks)
                typer.echo(f"Embedded {n_img} filing page images into chunk_embeddings.")
            cov_rows, version_id = await refresh_metric_coverage_matrix()
            typer.echo(
                f"Persisted filings & refreshed metric_coverage_matrix ({cov_rows} rows) "
                f"-> data_version={version_id}"
            )

    _run_async(_run())


@app.command("embed-filings")
def embed_filings(
    batch_limit: Annotated[int, typer.Option(help="Max filing chunks to embed in this run.")] = 500,
    api_batch_size: Annotated[
        int, typer.Option(help="Chunks per embedding request (committed incrementally).")
    ] = 50,
) -> None:
    """Embed missing `filings` text chunks (`child`, `table`, `summary`, `visual`) via local embeddings.

    Example:
        $ uv run fa-rag embed-filings --batch-limit 500
    """

    def _report(done: int, total: int, elapsed: float) -> None:
        typer.echo(f"  [{done}/{total}] committed filing batch in {elapsed:.2f}s")

    async def _run() -> int:
        await acheck_embedding_provider()
        return await embed_missing_filing_chunks(
            batch_limit=batch_limit,
            api_batch_size=api_batch_size,
            on_progress=_report,
        )

    count = _run_async(_run())
    typer.echo(f"Embedded {count} filing chunks into chunk_embeddings.")


@app.command("seed-concept-edges")
def seed_concept_edges() -> None:
    """Populate `concept_edges` knowledge graph links from ingested Varsity chapters & lectures.

    Example:
        $ uv run fa-rag seed-concept-edges
    """
    counts = _run_async(persist_concept_edges())
    typer.echo(
        f"Persisted {counts['persisted']} concept_edges rows "
        f"(skipped_missing_doc={counts['skipped_missing_doc']})."
    )


@app.command("seed-companies")
def seed_companies(
    seed_file: Annotated[
        Path, typer.Option(help="Path to Nifty 50 master catalog YAML.")
    ] = DEFAULT_SEED_PATH,
    persist: Annotated[
        bool, typer.Option(help="Persist seeded catalog into PostgreSQL (pass --no-persist to validate only).")
    ] = True,
) -> None:
    """Seed Nifty 50 companies, aliases, holdings, peers, macro anchors & regime breaks.

    Example:
        $ uv run fa-rag seed-companies
    """

    async def _run() -> None:
        catalog = load_seed_catalog(seed_file)
        if not persist:
            typer.echo(
                f"Validated seed catalog ({len(catalog.companies)} companies, "
                f"{len(catalog.macro_anchors)} macro anchors) [dry-run]."
            )
            return
        counts = await persist_seed_catalog(catalog)
        # Recompute coverage matrix so newly seeded companies reflect live DB state.
        cov_rows, version_id = await refresh_metric_coverage_matrix()
        typer.echo(
            f"Seeded {counts['companies']} companies, {counts['aliases']} aliases, "
            f"{counts['crosswalk']} crosswalk rows, {counts['entity_holdings']} holdings, "
            f"{counts['peers']} peer links, {counts['macro_anchors']} macro anchors, "
            f"{counts['methodology_seams']} methodology seams, {counts['events']} new events."
        )
        typer.echo(
            f"Refreshed metric_coverage_matrix ({cov_rows} rows) -> data_version={version_id}"
        )

    _run_async(_run())


@app.command("fetch-nse-xbrl")
def fetch_nse_xbrl(
    symbol: Annotated[
        list[str] | None,
        typer.Option(
            "--symbol",
            "-s",
            help="NSE symbol(s) to fetch (repeatable, e.g. -s RELIANCE -s HDFCBANK).",
        ),
    ] = None,
    all_nifty50: Annotated[
        bool, typer.Option(help="Fetch filings for all 50 seeded Nifty 50 symbols.")
    ] = False,
    output_dir: Annotated[Path, typer.Option(help="Destination folder for XMLs.")] = Path(
        "data/xbrl"
    ),
    limit_integrated: Annotated[
        int, typer.Option(help="Max Integrated Filing Financials XMLs per symbol.")
    ] = 6,
    limit_legacy: Annotated[
        int, typer.Option(help="Max legacy pre-2025 Quarterly Reg-33 XMLs per symbol (0 to skip).")
    ] = 0,
    limit_legacy_annual: Annotated[
        int,
        typer.Option(
            help="Max legacy pre-2025 Annual (12M FY20-FY24) Reg-33 XMLs per symbol (0 to skip)."
        ),
    ] = 0,
    limit_shp: Annotated[int, typer.Option(help="Max quarterly Reg-31 SHP XMLs per symbol.")] = 4,
    limit_rpt: Annotated[
        int,
        typer.Option(
            help="Max legacy standalone Reg-23(9) RPT XMLs per symbol (default 0; post-2025 RPTs are embedded in Integrated Filings)."
        ),
    ] = 0,
    delay: Annotated[
        float, typer.Option(help="Polite delay in seconds between NSE requests.")
    ] = 0.6,
    persist: Annotated[
        bool, typer.Option(help="Immediately parse, reconcile, and load into PostgreSQL.")
    ] = False,
) -> None:
    """
    Download official NSE XBRL XMLs + PIT `.meta.json` sidecars into `data/xbrl/<SYMBOL>/`
    and optionally parse, reconcile, and persist them into PostgreSQL.

    Example:
        $ uv run fa-rag fetch-nse-xbrl -s RELIANCE -s HDFCBANK --persist
        $ uv run fa-rag fetch-nse-xbrl --all-nifty50 --persist
    """
    if all_nifty50:
        targets = [c.nse_symbol for c in load_seed_catalog().companies]
    elif symbol:
        targets = [s.strip().upper() for s in symbol if s.strip()]
    else:
        raise typer.BadParameter("Pass at least one --symbol/-s or --all-nifty50.")

    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "fetch.log"

    def _emit(msg: str) -> None:
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    def _on_symbol_done(
        idx: int, total: int, sym: str, st: dict[str, int], elapsed: float
    ) -> None:
        _emit(
            f"[{idx}/{total}] {sym} DONE: downloaded={st['downloaded']} "
            f"skipped={st['skipped_existing']} failed={st['failed']} ({elapsed:.1f}s)"
        )

    def _on_ingest_progress(idx: int, total: int, fname: str, status_tag: str) -> None:
        _emit(f"  DB ingest [{idx}/{total}] {fname} -> {status_tag}")

    _emit(
        f"Starting NSE XBRL fetch for {len(targets)} symbol(s) -> {output_dir} "
        f"(IF<={limit_integrated}, legacy<={limit_legacy}, SHP<={limit_shp}, RPT<={limit_rpt}, "
        f"delay={delay}s, persist={persist}; live log: {log_path})"
    )

    async def _run() -> None:
        dl = await fetch_multiple_symbols_xbrl(
            targets,
            output_root=output_dir,
            limit_integrated=limit_integrated,
            limit_legacy_reg33=limit_legacy,
            limit_legacy_annual=limit_legacy_annual,
            limit_shp=limit_shp,
            limit_rpt=limit_rpt,
            delay_seconds=delay,
            on_symbol_done=_on_symbol_done,
            on_log=_emit,
        )
        tot_dl = sum(v["downloaded"] for v in dl.values())
        tot_skip = sum(v["skipped_existing"] for v in dl.values())
        tot_fail = sum(v["failed"] for v in dl.values())
        _emit(
            f"NSE XBRL fetch complete across {len(targets)} symbol(s): "
            f"downloaded={tot_dl}, skipped_existing={tot_skip}, failed={tot_fail}."
        )
        if persist:
            _emit(f"Parsing & persisting all XMLs in {output_dir} to PostgreSQL...")
            summary = await ingest_xbrl_directory(
                output_dir, persist=True, on_progress=_on_ingest_progress
            )
            cov_rows, version_id = await refresh_metric_coverage_matrix()
            _emit(
                f"Persisted XBRLs -> Reg-33 passed={summary['reg33_passed']} "
                f"quarantined={summary['reg33_quarantined']}, "
                f"Reg-31={summary['reg31_parsed']}, Reg-23(9)={summary['reg23_9_parsed']}."
            )
            _emit(
                f"Refreshed metric_coverage_matrix ({cov_rows} rows) -> data_version={version_id}"
            )

    _run_async(_run())


@app.command("ingest-xbrl")
def ingest_xbrl(
    xbrl_dir: Annotated[
        Path, typer.Option(help="Directory containing NSE Reg-33 / Reg-23(9) / Reg-31 XBRL XMLs.")
    ] = Path("data/xbrl"),
    persist: Annotated[
        bool, typer.Option(help="Persist reconciled filings into PostgreSQL.")
    ] = False,
) -> None:
    """Parse, reconcile (4 taxonomies), and optionally load NSE Tier-1 XBRL XML filings.

    Example:
        $ uv run fa-rag ingest-xbrl --persist
    """

    async def _run() -> None:
        summary = await ingest_xbrl_directory(xbrl_dir, persist=persist)
        typer.echo(
            f"Scanned {summary['files_scanned']} XMLs -> "
            f"Reg-33 passed={summary['reg33_passed']} quarantined={summary['reg33_quarantined']}, "
            f"Reg-23(9)={summary['reg23_9_parsed']}, Reg-31={summary['reg31_parsed']}, "
            f"skipped_unknown={summary['skipped_unknown_company']}."
        )
        if persist:
            cov_rows, version_id = await refresh_metric_coverage_matrix()
            typer.echo(
                f"Refreshed metric_coverage_matrix ({cov_rows} rows) -> data_version={version_id}"
            )

    _run_async(_run())


@app.command("fetch-bhavcopy")
def fetch_bhavcopy(
    days: Annotated[int, typer.Option(help="Number of recent NSE trading days to fetch.")] = 1,
    end_date: Annotated[
        str | None, typer.Option(help="Optional end date YYYY-MM-DD (defaults to today).")
    ] = None,
    output_dir: Annotated[Path, typer.Option(help="Cache folder for downloaded CSVs.")] = Path(
        "data/prices"
    ),
    persist: Annotated[
        bool, typer.Option(help="Persist parsed Nifty 50 prices into PostgreSQL.")
    ] = False,
) -> None:
    """Download NSE UDiFF CM Bhavcopy ZIP(s), cache CSVs, and optionally load into `prices`.

    Example:
        $ uv run fa-rag fetch-bhavcopy --days 5 --persist
    """
    parsed_end = date.fromisoformat(end_date) if end_date else None

    async def _run() -> None:
        # Filter Bhavcopy rows to seeded Nifty 50 symbols + historical rebrand crosswalk (`ZOMATO -> ETERNAL`, `TATAMOTORS -> TMPV`).
        catalog = load_seed_catalog()
        allowed = {c.nse_symbol for c in catalog.companies}
        xwalk = {c.nse_symbol.upper(): c.company_id.upper() for c in catalog.companies}
        for h in catalog.identifier_history:
            if h.id_type == "nse_symbol":
                xwalk.setdefault(h.id_value.upper(), h.company_id.upper())
        dates, rows = await fetch_nse_bhavcopy_days(
            num_trading_days=days,
            end_date=parsed_end,
            output_dir=output_dir,
            allowed_symbols=allowed,
            symbol_crosswalk=xwalk,
        )
        date_str = ", ".join(d.isoformat() for d in dates) or "none"
        typer.echo(
            f"Fetched {len(dates)} Bhavcopy day(s) [{date_str}] -> {len(rows)} Nifty 50 price rows "
            f"(cached in {output_dir})."
        )
        if persist and rows:
            written = await persist_prices(rows)
            typer.echo(f"Upserted {written} rows into prices.")

    _run_async(_run())


@app.command("fetch-corporate-actions")
def fetch_corporate_actions(
    symbol: Annotated[
        list[str] | None, typer.Option("--symbol", "-s", help="NSE symbol(s) to fetch.")
    ] = None,
    all_nifty50: Annotated[
        bool, typer.Option(help="Fetch corporate actions for all 50 seeded Nifty 50 symbols.")
    ] = False,
    persist: Annotated[
        bool, typer.Option(help="Persist parsed actions into `corporate_actions`.")
    ] = False,
) -> None:
    """Fetch & normalize NSE corporate actions (splits, bonuses, dividends, demergers).

    Example:
        $ uv run fa-rag fetch-corporate-actions -s RELIANCE --persist
    """
    if all_nifty50:
        targets = [c.nse_symbol for c in load_seed_catalog().companies]
    elif symbol:
        targets = [s.strip().upper() for s in symbol if s.strip()]
    else:
        raise typer.BadParameter("Pass at least one --symbol/-s or --all-nifty50.")

    async def _run() -> None:
        catalog = load_seed_catalog()
        xwalk = {c.nse_symbol.upper(): c.company_id.upper() for c in catalog.companies}
        for h in catalog.identifier_history:
            if h.id_type == "nse_symbol":
                xwalk.setdefault(h.id_value.upper(), h.company_id.upper())
        actions = await fetch_nse_corporate_actions(targets, symbol_crosswalk=xwalk)
        typer.echo(f"Parsed {len(actions)} corporate actions across {len(targets)} symbol(s).")
        if persist and actions:
            inserted = await persist_corporate_actions(actions)
            typer.echo(f"Inserted {inserted} new rows into corporate_actions.")

    _run_async(_run())


@app.command("ingest-bhavcopy")
def ingest_bhavcopy(
    csv_path: Annotated[Path, typer.Argument(help="Path to NSE UDiFF or legacy CM Bhavcopy CSV.")],
    persist: Annotated[
        bool, typer.Option(help="Persist parsed OHLCV prices into PostgreSQL.")
    ] = False,
) -> None:
    """Parse an NSE Bhavcopy CSV (UDiFF or legacy format) for seeded Nifty 50 symbols.

    Example:
        $ uv run fa-rag ingest-bhavcopy data/prices/BhavCopy_NSE_CM.csv --persist
    """

    async def _run() -> None:
        catalog = load_seed_catalog()
        allowed = {c.nse_symbol for c in catalog.companies}
        xwalk = {c.nse_symbol.upper(): c.company_id.upper() for c in catalog.companies}
        for h in catalog.identifier_history:
            if h.id_type == "nse_symbol":
                xwalk.setdefault(h.id_value.upper(), h.company_id.upper())
        rows = parse_nse_bhavcopy_file(csv_path, allowed_symbols=allowed, symbol_crosswalk=xwalk)
        typer.echo(f"Parsed {len(rows)} Nifty 50 price rows from {csv_path.name}.")
        if persist and rows:
            written = await persist_prices(rows)
            typer.echo(f"Upserted {written} rows into prices.")

    _run_async(_run())


@app.command("ingest-institutional")
def ingest_institutional_data(
    yaml_path: Annotated[
        Path,
        typer.Argument(
            help="Path to YAML/JSON file containing operational_kpis, guidance_ledger, consensus_estimates, asm_gsm_stages, and/or holding_carrying_values.",
        ),
    ],
) -> None:
    """Ingest curated PIT operational KPIs, management guidance, Street consensus, ASM/GSM flags, and bank carrying costs.

    Example:
        $ uv run fa-rag ingest-institutional data/institutional_snapshot.yaml
    """
    import yaml

    raw = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise typer.BadParameter("Input YAML/JSON must be a top-level mapping.")

    async def _run() -> None:
        async with DomainRepository() as repo:
            c_kpi = await repo.upsert_operational_kpis(list(raw.get("operational_kpis") or []))
            c_guid = await repo.upsert_guidance_ledger(list(raw.get("guidance_ledger") or []))
            c_cons = await repo.upsert_consensus_estimates(list(raw.get("consensus_estimates") or []))
            c_asm = await repo.update_asm_gsm_stages(list(raw.get("asm_gsm_stages") or []))
            c_hold = await repo.update_entity_holding_carrying_values(
                list(raw.get("holding_carrying_values") or [])
            )
        typer.echo(
            f"Ingested institutional data from {yaml_path.name}: "
            f"operational_kpis={c_kpi}, guidance_ledger={c_guid}, consensus_estimates={c_cons}, "
            f"asm_gsm_stages={c_asm}, holding_carrying_values={c_hold}."
        )

    _run_async(_run())


@app.command("refresh-coverage")
def refresh_coverage() -> None:
    """Recompute `metric_coverage_matrix` and bump `data_versions` from live PostgreSQL state.

    Example:
        $ uv run fa-rag refresh-coverage
    """

    async def _run() -> None:
        cov_rows, version_id = await refresh_metric_coverage_matrix()
        typer.echo(
            f"Refreshed metric_coverage_matrix ({cov_rows} rows) -> data_version={version_id}"
        )

    _run_async(_run())


@app.command("verify-db")
def verify_db(
    as_json: Annotated[
        bool, typer.Option("--json", help="Emit machine-readable JSON output for AI harnesses.")
    ] = False,
    filings_dir: Annotated[
        Path, typer.Option(help="Local filings directory to audit for truncated PDFs.")
    ] = settings.filings_dir,
) -> None:
    """Cross-verify PostgreSQL data integrity, embedding completeness, and local PDF health.

    Exits with code 0 when all hard invariants pass, or code 1 if any integrity check fails.

    Example:
        $ uv run fa-rag verify-db
        $ uv run fa-rag verify-db --json
    """
    import json

    report = _run_async(verify_database_integrity(filings_dir=filings_dir))
    if as_json:
        typer.echo(json.dumps(report, indent=2))
    else:
        status = "PASS" if report["passed"] else "FAIL"
        summary = report["summary"]
        assert isinstance(summary, dict)
        counts = summary.get("counts", {})
        prices = summary.get("prices", {})
        modalities = summary.get("embeddings_by_modality", {})
        typer.echo(f"Database Integrity Audit: [{status}]")
        typer.echo(
            f"  Companies={counts.get('companies')} | Prices={counts.get('prices')} "
            f"(latest={prices.get('max_date')}, syms={prices.get('companies')}) | "
            f"CorpActions={counts.get('corporate_actions')}"
        )
        typer.echo(
            f"  Financials={counts.get('financials')} | Shareholding={counts.get('shareholding')} | "
            f"RPT={counts.get('rpt_transactions')} | CoverageRows={counts.get('metric_coverage_matrix')}"
        )
        typer.echo(
            f"  Documents={counts.get('documents')} | Chunks={counts.get('chunks')} | "
            f"Embeddings={counts.get('chunk_embeddings')} {modalities}"
        )
        for warn in report["warnings"]:  # type: ignore[union-attr]
            typer.echo(f"  [WARN] {warn}")
        for fail in report["failures"]:  # type: ignore[union-attr]
            typer.echo(f"  [FAIL] {fail}")
        if report["bad_eof_symbols"]:
            typer.echo(
                "  [HINT] Backfill truncated PDFs from BSE: "
                "uv run fa-rag fetch-bse-fallback "
                + " ".join(f'-s "{s}"' for s in report["bad_eof_symbols"])  # type: ignore[union-attr]
                + " --ar --no-concall --limit-ar 2 --persist --embed"
            )
    if not report["passed"]:
        raise typer.Exit(code=1)


@app.command("ask")
def ask(
    query: Annotated[str, typer.Argument(help="Fundamental analysis question to ask.")],
    thread_id: Annotated[
        str, typer.Option(help="Persistent conversation thread ID (PostgreSQL checkpointer).")
    ] = "cli-default",
    as_of: Annotated[
        str | None,
        typer.Option(help="Optional historical point-in-time date YYYY-MM-DD (defaults to today)."),
    ] = None,
    stateless: Annotated[
        bool, typer.Option(help="Run without PostgreSQL thread checkpoint persistence.")
    ] = False,
) -> None:
    """Ask the Phase 1 LangGraph Fundamental Analysis Assistant (Learn, Lookup, Compare, Screen).

    Example:
        $ uv run fa-rag ask "What is ROE?" --stateless
        $ uv run fa-rag ask "Compare TCS and INFY ROE" --as-of 2025-03-31
    """
    from langchain_core.messages import HumanMessage

    as_of_dt = date.fromisoformat(as_of) if as_of else None

    async def _run() -> None:
        async with DomainRepository(embeddings=build_embeddings_or_none()) as repo:
            payload: dict[str, Any] = {
                "user_query": query,
                "messages": [HumanMessage(content=query)],
            }
            # Only overwrite `as_of_date` when explicitly passed via `--as-of` so
            # persistent threads keep their thread-start pinned `as_of_date` (Spec §6.1).
            if as_of_dt is not None:
                payload["as_of_date"] = as_of_dt

            config: dict[str, Any] = {
                "configurable": {"thread_id": thread_id},
                "recursion_limit": 25,
            }

            if stateless:
                graph = build_phase1_graph(repo=repo, checkpointer=None)
                out = await graph.ainvoke(payload, config=config)
            else:
                # `run_setup=False` assumes `fa-rag init-db` already created checkpoint tables;
                # `durability="async"` overlaps checkpoint writes with response streaming.
                async with open_postgres_checkpointer(run_setup=False) as checkpointer:
                    graph = build_phase1_graph(repo=repo, checkpointer=checkpointer)
                    out = await graph.ainvoke(payload, config=config, durability="async")

        ver = out.get("verification")
        ver_str = (
            f"verifier_passed={ver.passed} regen={out.get('verifier_regen_count', 0)}"
            if ver
            else "zero_llm"
        )
        effective_as_of = out.get("as_of_date") or as_of_dt or date.today()
        typer.echo(f"[lane={out.get('lane')} | as_of={effective_as_of.isoformat()} | {ver_str}]")
        typer.echo("-" * 72)
        typer.echo(out.get("final_response", ""))

    _run_async(_run())


@app.command("report")
def generate_report(
    company: Annotated[str, typer.Argument(help="Company NSE symbol or name (e.g., TCS, HDFCBANK).")],
    as_of: Annotated[
        str | None,
        typer.Option(help="Optional historical point-in-time date YYYY-MM-DD (defaults to today)."),
    ] = None,
    output_md: Annotated[
        Path | None,
        typer.Option(help="Optional path to export the rendered 10-section QGLP Markdown report."),
    ] = None,
    stateless: Annotated[
        bool, typer.Option(help="Run without PostgreSQL thread checkpoint persistence.")
    ] = True,
) -> None:
    """Run the Phase 4 Explicitly Cached 10-Section QGLP Report DAG for a Nifty 50 company.

    Example:
        $ uv run fa-rag report TCS --stateless
        $ uv run fa-rag report HDFCBANK --as-of 2026-11-28 --output-md report_hdfcbank.md
    """
    from langchain_core.messages import HumanMessage

    from fa_rag.evals import score_finresearchbench_report

    as_of_dt = date.fromisoformat(as_of) if as_of else date.today()
    query = f"Analyze {company} full QGLP report"

    async def _run() -> None:
        emb = build_embeddings_or_none()
        async with DomainRepository(embeddings=emb) as repo:
            payload: dict[str, Any] = {
                "user_query": query,
                "messages": [HumanMessage(content=query)],
                "as_of_date": as_of_dt,
            }
            cfg: dict[str, Any] = {
                "configurable": {"thread_id": f"report-{company.lower()}-{as_of_dt.isoformat()}"},
                "recursion_limit": 25,
            }
            if stateless:
                graph = build_phase1_graph(repo=repo, checkpointer=None)
                out = await graph.ainvoke(payload, config=cfg)
            else:
                async with open_postgres_checkpointer(run_setup=False) as checkpointer:
                    graph = build_phase1_graph(repo=repo, checkpointer=checkpointer)
                    out = await graph.ainvoke(payload, config=cfg, durability="async")

        saved = out.get("saved_report")
        md_text = str(out.get("final_response") or "")
        if saved is not None:
            rubric = score_finresearchbench_report(
                saved,
                compute=out.get("compute_output"),
                require_explicit_cache=False,
            )
            typer.echo(
                f"[report_id={saved.report_id} | archetype={saved.analysis_archetype} | "
                f"basis={saved.basis} | explicit_cache={saved.explicit_cache_used} "
                f"(hit_rate={saved.explicit_cache_hit_rate:.0%}) | "
                f"FinResearchBench={rubric['overall_score']:.1%}]"
            )
            typer.echo("-" * 72)
            typer.echo(md_text)
            if output_md is not None:
                output_md.parent.mkdir(parents=True, exist_ok=True)
                output_md.write_text(md_text, encoding="utf-8")
                typer.echo(f"\nSaved Markdown report to {output_md}")
        else:
            typer.echo(
                f"[lane={out.get('lane')} | as_of={as_of_dt.isoformat()} | report_not_generated]"
            )
            typer.echo("-" * 72)
            typer.echo(md_text)

    _run_async(_run())


@app.command("check-alerts")
def check_alerts(
    limit: Annotated[
        int, typer.Option(help="Number of recent query_traces rows to inspect.")
    ] = 200,
) -> None:
    """Evaluate Phase 4 automated telemetry alert thresholds over recent `query_traces`.

    Example:
        $ uv run fa-rag check-alerts --limit 200
    """
    from fa_rag.evals import evaluate_query_trace_alerts

    async def _run() -> None:
        async with DomainRepository(strict_readonly=True) as repo:
            traces = await repo.get_recent_query_traces(limit=limit)
        summary = evaluate_query_trace_alerts(traces)
        typer.echo(
            f"Telemetry Alert Audit (n={summary['total_traces']} traces): "
            f"alerts={len(summary['alerts'])}"
        )
        for k, v in summary["metrics"].items():
            typer.echo(f"  - {k}: {v}")
        for alert in summary["alerts"]:
            typer.echo(f"  [ALERT] {alert}")
        if summary["alerts"]:
            raise typer.Exit(code=1)

    _run_async(_run())


@app.command("eval")
def run_eval(
    golden_file: Annotated[
        Path, typer.Option(help="Path to golden evaluation YAML file.")
    ] = Path("evals/golden_set.yaml"),
    live_llm: Annotated[
        bool,
        typer.Option(
            "--live-llm",
            help="Exercise the configured live LLM endpoints instead of deterministic CI doubles ([MED-06]).",
        ),
    ] = False,
) -> None:
    """Run the golden evaluation harness across all 8 archetypes & invariants (offline by default; pass --live-llm for live canary).

    Example:
        $ uv run fa-rag eval
        $ uv run fa-rag eval --live-llm
    """
    from fa_rag.evals import run_golden_eval_suite

    report = _run_async(run_golden_eval_suite(golden_file, live_llm=live_llm))
    mode_lbl = "LIVE-LLM" if live_llm else "OFFLINE"
    typer.echo(
        f"Golden Eval Suite [{mode_lbl}] ({golden_file}): passed={report['passed']}/{report['total']} "
        f"| failed={report['failed']} | schema_errors={len(report['schema_errors'])}"
    )
    for err in report["schema_errors"]:
        typer.echo(f"  [SCHEMA ERROR] {err}")
    for case in report["results"]:
        mark = "PASS" if case["passed"] else "FAIL"
        typer.echo(f"  [{mark}] {case['id']} ({case['lane']}) — {case['summary']}")
        for fail in case.get("failures", []):
            typer.echo(f"      -> {fail}")
    if report["failed"] > 0 or report["schema_errors"]:
        raise typer.Exit(code=1)


@app.command("mcp")
def run_mcp(
    transport: Annotated[
        str,
        typer.Option(help="MCP transport: 'stdio' (default, immune to DNS rebinding) or 'http'."),
    ] = "stdio",
    host: Annotated[
        str,
        typer.Option(help="Loopback bind host for HTTP mode (127.0.0.1 or ::1 ONLY)."),
    ] = "127.0.0.1",
    port: Annotated[int, typer.Option(help="Loopback port for HTTP mode.")] = 8765,
) -> None:
    """Start the secure read-only Phase 3 Local MCP Server (`stdio` default or loopback HTTP).

    Example:
        $ uv run fa-rag mcp
        $ uv run fa-rag mcp --transport http --host 127.0.0.1 --port 8765
    """
    from fa_rag.mcp_server import (
        run_http_mcp_server,
        run_stdio_mcp_server,
        validate_loopback_bind,
    )

    mode = transport.strip().lower()
    if mode not in ("stdio", "http"):
        raise typer.BadParameter("transport must be 'stdio' or 'http'")

    async def _run() -> None:
        emb = build_embeddings_or_none()
        async with DomainRepository(embeddings=emb, strict_readonly=True) as repo:
            if mode == "stdio":
                await run_stdio_mcp_server(repo)
            else:
                validate_loopback_bind(host)
                token = (
                    settings.mcp_bearer_token.get_secret_value().strip()
                    if settings.mcp_bearer_token is not None
                    else ""
                )
                if not token:
                    raise typer.BadParameter(
                        "MCP_BEARER_TOKEN must be set in .env before running --transport http."
                    )
                typer.echo(
                    f"Starting loopback-only read-only MCP HTTP server on http://{host}:{port}/mcp",
                    err=True,
                )
                await run_http_mcp_server(repo, host=host, port=port, bearer_token=token)

    _run_async(_run())


@app.command("serve")
def serve_api(
    host: Annotated[str, typer.Option(help="Bind host (defaults to loopback 127.0.0.1).")] = "127.0.0.1",
    port: Annotated[int, typer.Option(help="HTTP port for FastAPI + React UI.")] = 8000,
    reload: Annotated[bool, typer.Option(help="Enable uvicorn auto-reload (development only).")] = False,
) -> None:
    """Start the FastAPI streaming backend and built React UI (if present under frontend/dist).

    Example:
        $ uv run fa-rag serve --host 127.0.0.1 --port 8000
    """
    import uvicorn

    if sys.platform == "win32":
        # `psycopg` async requires SelectorEventLoop on Windows; configure before uvicorn boots.
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

    typer.echo(f"Starting Fundamental Analysis AI Assistant API on http://{host}:{port}")
    uvicorn.run(
        "fa_rag.api:app",
        host=host,
        port=port,
        reload=reload,
        loop="asyncio",
    )


if __name__ == "__main__":
    app()
