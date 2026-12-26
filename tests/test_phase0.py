from __future__ import annotations

import math
from datetime import date
from pathlib import Path

import pytest
import yaml

from fa_rag.ingestion.chunking import (
    compute_concepts_corpus_hash,
    extract_kw_tokens,
    parse_lecture_text_blocks,
)
from fa_rag.ingestion.embedder import (
    format_document_for_embedding,
    format_query_for_embedding,
    l2_normalize_and_assert,
)
from fa_rag.ingestion.lecture_ingestor import (
    ingest_lecture_file,
    ingest_prechunked_lecture_file,
)
from fa_rag.ingestion.varsity_scraper import (
    extract_varsity_chapter_urls,
    parse_varsity_chapter_html,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_sql_migration_invariants() -> None:
    sql = (REPO_ROOT / "db" / "migrations" / "001_initial_schema.sql").read_text(encoding="utf-8")
    # Verify IMMUTABLE coalesce expression (never STABLE concat_ws inside GENERATED ALWAYS AS)
    assert "concat_ws(" not in sql
    assert "coalesce(breadcrumb, '') || ' ' || coalesce(context, '') || ' ' || text" in sql
    # Verify separated chunk_embeddings + immutable chunks + unified 'concepts' collection
    assert "CREATE TABLE IF NOT EXISTS chunk_embeddings" in sql
    assert "collection IN ('concepts', 'filings')" in sql
    assert "text_origin IN ('pdf_text', 'docling_table', 'vlm_markdown', 'html', 'plain_text')" in sql
    # Verify 4 Indian XBRL taxonomies & PIT tables
    for token in (
        "bank_igaap",
        "insurer_irdai_indas117",
        "index_membership",
        "entity_holdings",
        "rpt_transactions",
        "shares_outstanding",
        "share_basis_date",
        "pit_adjusted_prices",
        "pit_adjusted_per_share",
        "pit_adjusted_shares",
    ):
        assert token in sql, f"Missing expected schema element: {token}"


def test_metric_registry_and_archetypes_valid() -> None:
    metrics_doc = yaml.safe_load((REPO_ROOT / "config" / "metric_registry.yaml").read_text(encoding="utf-8"))
    arch_doc = yaml.safe_load((REPO_ROOT / "config" / "archetype_skills.yaml").read_text(encoding="utf-8"))
    eval_doc = yaml.safe_load((REPO_ROOT / "evals" / "golden_set.yaml").read_text(encoding="utf-8"))

    assert metrics_doc["metrics"]["beneish_m_score"]["flag_threshold"] == -1.78
    assert metrics_doc["metrics"]["ev_to_ebitda_reported"]["blocked_if_company_flag"] == "has_nbfc_subsidiary"
    assert arch_doc["archetypes"]["bank"]["default_basis"] == "standalone"
    assert arch_doc["archetypes"]["nbfc"]["default_basis"] == "consolidated"
    assert arch_doc["archetypes"]["conglomerate_sotp"]["default_holdco_discount_pct"] == 20.0
    assert len(eval_doc["cases"]) >= 8


def test_extract_kw_tokens_indian_finance() -> None:
    sample = "Compare EV/EBITDA, P/E, Ind-AS 116 leases, Q2FY26 GNPA, and SEBI Reg 23(9) RPTs."
    kw = extract_kw_tokens(sample)
    for expected in ("EV/EBITDA", "EV_EBITDA", "P/E", "P_E", "IND-AS116", "Q2FY26", "GNPA", "REG23(9)", "RPT"):
        assert expected in kw


def test_varsity_html_parser_preserves_tables_and_hierarchy() -> None:
    from fa_rag.ingestion.varsity_scraper import parse_varsity_module_html

    # Mirrors the real Zerodha Varsity `varsity2` module page DOM, including the
    # navbar link to Varsity Junior (`/varsity/chapter/episode-1-ideas-by-the-lake/`)
    # that MUST be excluded from Fundamental Analysis chapters.
    module_html = """
    <html><body>
      <header id="header">
        <nav class="nine columns nav inv">
          <ul id="main" class="menu">
            <li><a href="https://zerodha.com/varsity/modules/">Modules</a></li>
            <li><a href="https://zerodha.com/varsity/chapter/episode-1-ideas-by-the-lake/">Junior</a></li>
          </ul>
        </nav>
      </header>
      <section class="single-module">
        <header>
          <div class="module-tag"><span class="module-number">3</span></div>
          <h1 class="title">Fundamental Analysis</h1>
          <div class="row module-opts">
            <a href="https://zerodha-common.s3.ap-south-1.amazonaws.com/Varsity/Modules/Module%203_Fundamental%20Analysis.pdf">Download PDF</a>
          </div>
        </header>
        <section class="chapter-list">
          <ul class="noul">
            <li class="item">
              <h3 class="title">
                <a class="inv" href="https://zerodha.com/varsity/chapter/introduction-fundamental-analysis/">
                  1. Introduction to Fundamental Analysis
                </a>
              </h3>
              <div class="excerpt"><p>The chapter lays a foundation to Fundamental Analysis.</p></div>
            </li>
            <li class="item">
              <h3 class="title">
                <a class="inv" href="https://zerodha.com/varsity/chapter/understanding-pl-statement-part1/#comments">
                  4. Understanding the P&amp;L Statement (Part 1)
                </a>
              </h3>
              <div class="excerpt"><p>Revenue side of the profit and loss statement.</p></div>
            </li>
          </ul>
        </section>
      </section>
    </body></html>
    """
    base_url = "https://zerodha.com/varsity/module/fundamental-analysis/"
    mod_index = parse_varsity_module_html(module_html, base_url)
    assert mod_index.module_number == 3
    assert mod_index.module_title == "Fundamental Analysis"
    assert mod_index.pdf_url is not None and mod_index.pdf_url.endswith("Analysis.pdf")
    assert len(mod_index.chapters) == 2
    assert mod_index.chapters[0].chapter_no == 1
    assert mod_index.chapters[0].title == "Introduction to Fundamental Analysis"
    assert mod_index.chapters[0].excerpt == "The chapter lays a foundation to Fundamental Analysis."
    assert mod_index.chapters[1].chapter_no == 4
    assert mod_index.chapters[1].title == "Understanding the P&L Statement (Part 1)"

    urls = extract_varsity_chapter_urls(module_html, base_url)
    assert urls == [
        "https://zerodha.com/varsity/chapter/introduction-fundamental-analysis/",
        "https://zerodha.com/varsity/chapter/understanding-pl-statement-part1/",
    ]
    assert all("episode-1-ideas-by-the-lake" not in u for u in urls)

    chapter_html = """
    <html><body>
      <header id="header"><nav><a href="https://zerodha.com/varsity/">Home</a></nav></header>
      <section class="single-chapter">
        <header>
          <div class="row"><ul><li>1 Introduction</li><li>2 Mindset</li></ul></div>
          <div class="row title-wrap">
            <h1 class="title">9. The Financial Ratio Analysis (Part 1)</h1>
          </div>
        </header>
        <section class="chapter-body text">
          <div class="post">
            <h2>Return on Equity (ROE)</h2>
            <p>ROE measures net profit relative to shareholders equity. Always check DuPont leverage.</p>
            <table>
              <tr><th>Metric</th><th>Formula</th></tr>
              <tr><td>ROE</td><td>PAT / Net Worth</td></tr>
            </table>
            <h3>EV/EBITDA Multiple</h3>
            <p>Enterprise Value captures debt and minority interest for non-financial firms.</p>
          </div>
        </section>
        <div class="text-center chapter-nav-links"><a href="/prev/">Prev</a></div>
        <section class="comments compact">
          <ol class="comment-list"><li>Reader says: Great chapter! Reply</li></ol>
        </section>
      </section>
    </body></html>
    """
    doc, sections, chunks = parse_varsity_chapter_html(
        chapter_html,
        url="https://zerodha.com/varsity/chapter/financial-ratio-analysis/",
        chapter_no=9,
        published_on=date(2026, 11, 28),
    )
    assert doc.source_name == "zerodha_varsity"
    assert doc.doc_type == "varsity_chapter"
    assert doc.title == "The Financial Ratio Analysis (Part 1)"
    assert len(sections) == 2
    assert all("Reader says" not in c.text for c in chunks)
    assert all("1 Introduction" not in c.text for c in chunks)
    table_chunks = [c for c in chunks if c.chunk_type == "table"]
    assert len(table_chunks) == 1
    assert "| ROE | PAT / Net Worth |" in table_chunks[0].text
    assert table_chunks[0].context is None
    assert table_chunks[0].collection == "concepts"
    # Verify monotonic chunk_seq and module-scoped doc_id
    seqs = [c.chunk_seq for c in chunks]
    assert seqs == sorted(seqs) and len(set(seqs)) == len(seqs)
    assert doc.doc_id == "varsity:fundamental-analysis:09:financial-ratio-analysis"

    # Verify Module 15: Sector Analysis (no PDF link, distinct module_slug doc_id)
    from fa_rag.config import settings

    assert "https://zerodha.com/varsity/module/fundamental-analysis/" in settings.varsity_module_urls
    assert "https://zerodha.com/varsity/module/sector-analysis/" in settings.varsity_module_urls

    sector_html = """
    <html><body>
      <header id="header">
        <nav><ul id="main"><li><a href="https://zerodha.com/varsity/chapter/episode-1-ideas-by-the-lake/">Junior</a></li></ul></nav>
      </header>
      <section class="single-module">
        <header>
          <div class="module-tag"><span class="module-number">15</span></div>
          <h1 class="title">Sector Analysis</h1>
          <div class="row module-opts"><div class="six columns">&nbsp;</div></div>
        </header>
        <section class="chapter-list">
          <ul class="noul">
            <li class="item">
              <h3 class="title"><a class="inv" href="https://zerodha.com/varsity/chapter/banking-part-2/">9. Banking (Part 2)</a></h3>
              <div class="excerpt"><p>How to Analyse a Bank?</p></div>
            </li>
          </ul>
        </section>
      </section>
    </body></html>
    """
    sec_index = parse_varsity_module_html(
        sector_html, "https://zerodha.com/varsity/module/sector-analysis/"
    )
    assert sec_index.module_number == 15
    assert sec_index.module_title == "Sector Analysis"
    assert sec_index.pdf_url is None
    assert len(sec_index.chapters) == 1
    assert sec_index.chapters[0].chapter_no == 9
    assert sec_index.chapters[0].title == "Banking (Part 2)"

    sec_doc, _, _ = parse_varsity_chapter_html(
        chapter_html,
        url="https://zerodha.com/varsity/chapter/banking-part-2/",
        chapter_no=9,
        published_on=date(2026, 11, 28),
        module_slug="sector-analysis",
    )
    assert sec_doc.doc_id == "varsity:sector-analysis:09:banking-part-2"


def test_lecture_ingestor_handles_structured_and_transcript_text(tmp_path: Path) -> None:
    # 1. Structured Markdown lecture
    md_file = tmp_path / "lecture_01_roic_and_moats.md"
    md_file.write_text(
        "# Capital Allocation\nROIC ex-goodwill measures organic unit economics.\n\n"
        "## Moat Longevity\nLook at reinvestment rate and Ind-AS 116 lease adjustments.\n",
        encoding="utf-8",
    )
    doc_md, secs_md, chunks_md = ingest_lecture_file(md_file, published_on=date(2026, 11, 28))
    assert doc_md.source_name == "custom_lecture"
    assert doc_md.doc_type == "lecture_text"
    assert len(secs_md) == 2
    assert all(c.collection == "concepts" and c.text_origin == "plain_text" for c in chunks_md)
    assert all(c.speaker_role == "instructor" for c in chunks_md)

    # 2. Unstructured transcript with timestamps
    txt_file = tmp_path / "lecture_02_forensics_transcript.txt"
    txt_file.write_text(
        "[00:01:10] Welcome everyone. Today we discuss CFO/EBITDA conversion in Indian companies.\n"
        "[00:04:45] Watch out for high CWIP and related party loans under SEBI Reg 23(9).\n",
        encoding="utf-8",
    )
    blocks = parse_lecture_text_blocks(txt_file.read_text(encoding="utf-8"), default_title="Forensics")
    assert len(blocks) == 1
    assert blocks[0].locator == "00:01:10-00:04:45"

    doc_txt, _, chunks_txt = ingest_lecture_file(txt_file, published_on=date(2026, 11, 28))
    assert any(c.locator == "00:01:10-00:04:45" for c in chunks_txt)

    # Corpus hash changes deterministically with included docs
    h1 = compute_concepts_corpus_hash([doc_md])
    h2 = compute_concepts_corpus_hash([doc_md, doc_txt])
    assert h1 != h2 and len(h2) == 24


def test_prechunked_lecture_jsonl_ingestion(tmp_path: Path) -> None:
    """
    Verify the user's 11-lecture (82-chunk) JSONL dataset ingests cleanly into `concepts`
    and automatically skips duplicate raw `Transcript*.txt` files covered by `source_file`.
    """
    from fa_rag.ingestion.lecture_ingestor import ingest_lectures_directory

    jsonl_path = REPO_ROOT / "data" / "lectures" / "fa_course_lectures.jsonl"
    if not jsonl_path.exists():
        pytest.skip("local-only lecture dataset (data/ is gitignored); absent in CI")
    bundles = ingest_prechunked_lecture_file(jsonl_path, published_on=date(2019, 10, 1))

    assert len(bundles) == 11
    all_children = [ch for _, _, chunks in bundles for ch in chunks if ch.chunk_type == "child"]
    all_parents = [ch for _, _, chunks in bundles for ch in chunks if ch.chunk_type == "parent"]

    assert len(all_children) == 82
    assert len(all_parents) >= 11

    # Spot-check original chunk_id preservation, stripped bracket header -> context, topics -> kw_tokens
    first = all_children[0]
    assert first.chunk_id == "fa_lecture01_01"
    assert first.collection == "concepts"
    assert first.source_name == "custom_lecture"
    assert first.chapter_no == 1
    assert first.parent_id is not None
    assert not first.text.startswith("[Fundamental Analysis Course")
    assert first.context is not None and "Lecture 1 of 11" in first.context
    assert "qualitative analysis" in first.kw_tokens

    # Check EV/EBITDA lecture chunk keeps slash & underscore FTS tokens
    ev_chunk = next(c for c in all_children if c.chunk_id == "fa_lecture09_01")
    assert "EV/EBITDA" in ev_chunk.kw_tokens and "EV_EBITDA" in ev_chunk.kw_tokens
    assert all(ch.text_origin == "plain_text" for ch in all_children)

    # Verify directory-level deduplication skips Transcript1.txt..Transcript11.txt when
    # fa_course_lectures.jsonl already covers them via `source_file`
    dir_bundles = ingest_lectures_directory(
        lectures_dir=REPO_ROOT / "data" / "lectures",
        output_dir=tmp_path / "processed",
        published_on=date(2019, 10, 1),
    )
    assert len(dir_bundles) == 11
    dir_children = [ch for _, _, chs in dir_bundles for ch in chs if ch.chunk_type == "child"]
    assert len(dir_children) == 82


def test_l2_normalize_and_assert() -> None:
    raw = [3.0, 4.0] + [0.0] * 1534
    unit = l2_normalize_and_assert(raw, expected_dims=1536)
    assert len(unit) == 1536
    assert abs(math.hypot(*unit) - 1.0) < 1e-5
    assert format_document_for_embedding("ROCE formula", title="Varsity Ch 14") == (
        "title: Varsity Ch 14 | text: ROCE formula"
    )
    assert format_document_for_embedding("No title text") == "title: none | text: No title text"
    assert format_query_for_embedding("What is ROCE?") == "task: search result | query: What is ROCE?"


def test_settings_never_hardcode_db_credentials() -> None:
    from fa_rag.config import Settings

    s = Settings(_env_file=None, database_url=None, database_readonly_url=None, gemini_api_key=None)
    assert s.database_url is None
    assert s.database_readonly_url is None
    try:
        s.require_database_url()
        raise AssertionError("Expected RuntimeError when DATABASE_URL is unset")
    except RuntimeError as exc:
        assert "DATABASE_URL" in str(exc)


def test_langchain_gemini_factories_and_no_direct_google_sdk_imports() -> None:
    """Verify codebase uses langchain-google-genai + langgraph rather than direct google.genai imports."""
    from langgraph.errors import NodeTimeoutError

    from fa_rag.graph.runtime import (
        intake_retry_policy,
        intake_timeout_policy,
        should_retry_intake_error,
    )
    from fa_rag.llm import build_embeddings, build_fast_llm, build_pro_llm

    # Ensure zero direct `google.genai` imports in src/fa_rag/
    for py_file in (REPO_ROOT / "src" / "fa_rag").rglob("*.py"):
        src = py_file.read_text(encoding="utf-8")
        assert "from google import genai" not in src, f"Direct google-genai import found in {py_file}"
        assert "import google.genai" not in src, f"Direct google-genai import found in {py_file}"

    from fa_rag.llm import OllamaMultimodalEmbeddings

    emb = build_embeddings()
    assert isinstance(emb, OllamaMultimodalEmbeddings)
    assert emb.model == "embeddinggemma-2:440m"
    assert emb.dimensions == 768

    gemini_emb = build_embeddings(
        provider="gemini",
        api_key="test-key-not-real",
        model="gemini-embedding-2",
        output_dimensionality=1536,
    )
    assert gemini_emb.model == "gemini-embedding-2"
    assert gemini_emb.output_dimensionality == 1536

    from langchain_google_genai import ChatGoogleGenerativeAI
    from langchain_openai import ChatOpenAI
    from pydantic import SecretStr

    from fa_rag.config import settings

    # Verify all 3 switchable chat providers (`gemini` | `tokenharbor` | `opencode`)
    orig = (
        settings.llm_provider,
        settings.gemini_api_key,
        settings.tokenharbor_api_key,
        settings.opencode_base_url,
        settings.opencode_api_key,
        settings.opencode_fast_reasoning_effort,
        settings.opencode_pro_reasoning_effort,
    )
    try:
        # 1. Gemini (without Opencode configured -> bare ChatGoogleGenerativeAI)
        settings.llm_provider = "gemini"
        settings.gemini_api_key = SecretStr("test-gemini-key")
        settings.opencode_base_url = None
        settings.opencode_api_key = None
        g_fast = build_fast_llm()
        assert isinstance(g_fast, ChatGoogleGenerativeAI)
        assert g_fast.model == settings.gemini_fast_model
        assert g_fast.temperature == 0.0

        # 2. TokenHarbor with Opencode configured -> automatic Opencode fallback
        settings.llm_provider = "tokenharbor"
        settings.tokenharbor_api_key = SecretStr("th-test-key")
        settings.opencode_base_url = "https://opencode.example.com/v1"
        settings.opencode_api_key = SecretStr("oc-test-key")
        settings.opencode_fast_reasoning_effort = "none"
        settings.opencode_pro_reasoning_effort = "none"
        from langchain_core.runnables.fallbacks import RunnableWithFallbacks

        th_fast = build_fast_llm()
        assert isinstance(th_fast, RunnableWithFallbacks)
        assert isinstance(th_fast.runnable, ChatOpenAI)
        assert th_fast.runnable.model_name == settings.tokenharbor_fast_model
        assert th_fast.runnable.openai_api_base == settings.tokenharbor_base_url
        assert len(th_fast.fallbacks) == 1
        assert isinstance(th_fast.fallbacks[0], ChatOpenAI)
        assert th_fast.fallbacks[0].model_name == settings.opencode_fast_model
        assert th_fast.fallbacks[0].use_responses_api is False
        assert th_fast.fallbacks[0].reasoning_effort == "none"

        # 3. Opencode primary (`use_responses_api=False`, `reasoning_effort="none"`, no self-fallback)
        settings.llm_provider = "opencode"
        oc_pro = build_pro_llm(reasoning_effort="low")
        assert isinstance(oc_pro, ChatOpenAI)
        assert oc_pro.model_name == settings.opencode_pro_model
        assert oc_pro.openai_api_base == "https://opencode.example.com/v1"
        assert oc_pro.use_responses_api is False
        assert oc_pro.reasoning_effort == "none"
    finally:
        (
            settings.llm_provider,
            settings.gemini_api_key,
            settings.tokenharbor_api_key,
            settings.opencode_base_url,
            settings.opencode_api_key,
            settings.opencode_fast_reasoning_effort,
            settings.opencode_pro_reasoning_effort,
        ) = orig

    # Verify LangGraph 1.2 intake TimeoutPolicy & RetryPolicy exclude NodeTimeoutError
    tp = intake_timeout_policy()
    rp = intake_retry_policy()
    assert tp.run_timeout == 2.0
    assert rp.max_attempts == 2
    assert (
        should_retry_intake_error(
            NodeTimeoutError("coupled_intake", 2.01, kind="run", run_timeout=2.0)
        )
        is False
    )


async def test_ollama_multimodal_embeddings_payloads() -> None:
    """Ollama text batches use string inputs; images use unprefixed `{image: b64}` (768 dims)."""
    import base64
    import json

    import httpx

    from fa_rag.llm import OllamaMultimodalEmbeddings

    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode("utf-8"))
        seen.append(payload)
        inputs = payload["input"]
        count = len(inputs) if isinstance(inputs, list) else 1
        return httpx.Response(200, json={"embeddings": [[0.1] * 768 for _ in range(count)]})

    emb = OllamaMultimodalEmbeddings(
        model="embeddinggemma-2:440m",
        base_url="http://127.0.0.1:11434",
        transport=httpx.MockTransport(handler),
    )
    assert emb.embed_query("task: search result | query: ROCE?") == [0.1] * 768
    assert seen[-1]["model"] == "embeddinggemma-2:440m"
    assert seen[-1]["input"] == "task: search result | query: ROCE?"

    docs = await emb.aembed_documents(["title: Ratios | text: ROCE", "title: none | text: ROE"])
    assert docs == [[0.1] * 768, [0.1] * 768]
    assert seen[-1]["input"] == ["title: Ratios | text: ROCE", "title: none | text: ROE"]

    vec = await emb.aembed_image(b"\x89PNG-fake")
    assert vec == [0.1] * 768
    assert seen[-1]["input"] == {"image": base64.b64encode(b"\x89PNG-fake").decode("ascii")}


def test_db_connection_error_is_actionable_and_masks_credentials(
    monkeypatch: object,
) -> None:
    import asyncio

    import psycopg
    import pytest

    from fa_rag.db import apply_migrations, format_db_target

    secret_dsn = "postgresql://fa_user:SUPER_SECRET_PW@127.0.0.1:5433/fa_rag"
    assert format_db_target(secret_dsn) == "127.0.0.1:5433/fa_rag"
    assert "SUPER_SECRET_PW" not in format_db_target(secret_dsn)

    async def _fail_connect(*args: object, **kwargs: object) -> object:
        assert kwargs.get("connect_timeout") == 5
        raise psycopg.OperationalError("connection timeout expired")

    monkeypatch.setattr(psycopg.AsyncConnection, "connect", _fail_connect)  # type: ignore[attr-defined]
    with pytest.raises(RuntimeError, match="docker compose up -d") as exc_info:
        asyncio.run(apply_migrations(dsn=secret_dsn))
    assert "127.0.0.1:5433/fa_rag" in str(exc_info.value)
    assert "SUPER_SECRET_PW" not in str(exc_info.value)


def test_sync_readonly_role_provisions_login_and_readonly_defaults() -> None:
    import asyncio
    from contextlib import asynccontextmanager

    from fa_rag.db import sync_readonly_role

    executed: list[str] = []

    class _FakeCursor:
        async def execute(self, query: object, params: object = None) -> None:
            executed.append(str(query))

        async def fetchone(self) -> tuple[int]:
            return (1,)

    class _FakeConn:
        @asynccontextmanager
        async def cursor(self) -> object:
            yield _FakeCursor()

        async def execute(self, query: object, params: object = None) -> None:
            executed.append(repr(query))

    role = asyncio.run(
        sync_readonly_role(
            _FakeConn(),  # type: ignore[arg-type]
            primary_dsn="postgresql://fa_rag:rw_pw@127.0.0.1:5433/fa_rag",
            readonly_dsn="postgresql://fa_rag_ro:ro_pw@127.0.0.1:5433/fa_rag",
        )
    )
    assert role == "fa_rag_ro"
    joined = " ".join(executed)
    assert "ALTER ROLE" in joined
    assert "default_transaction_read_only = on" in joined
    assert "GRANT SELECT ON ALL TABLES IN SCHEMA public" in joined
