"""
Core document, TOC section, and Parent/Child/Table chunking primitives.

Design invariants (v2.6):
- **Parent-Child hierarchy:** Child chunks (~200-380 tokens) keep cross-encoder
  reranking inside the 512-token sweet spot without truncation, while Parent chunks
  (~800-1,350 tokens) and `chunk_seq` neighbor windows (`[child-1, child, child+1]`)
  preserve surrounding context for Answer synthesis.
- **Clean raw text for QuotedFigure verification:** `chunks.text` holds only raw
  verbatim source text or Markdown tables. Situating metadata lives strictly in
  `chunks.context` (never polluted with external financial digits).
- **Table integrity:** Tables are emitted as standalone `chunk_type='table'` records
  with `context=None` so rows and headers are never sliced apart mid-table.
- **Indian finance FTS tokenization:** `extract_kw_tokens()` populates `kw_tokens`
  for PostgreSQL's `simple` dictionary (weight 'A'), preserving slashes (`EV/EBITDA`),
  periods (`Q2FY26`), and SEBI/Ind-AS codes (`Reg 23(9)`, `Ind-AS 116`) that the
  `english` snowball stemmer would otherwise mangle or split.
"""

from __future__ import annotations

import hashlib
import re
from datetime import date
from typing import Literal

from pydantic import BaseModel, Field

# Curated Indian financial & accounting acronyms/tokens for weight-'A' PostgreSQL `simple` FTS.
# Lookahead `(?=\W|$)` on `Reg...` ensures `Reg 23(9)` captures the parenthesized sub-clause
# rather than stopping before `(9)` like `\b` would.
_FIN_TOKEN_PATTERNS = [
    r"\bP/E\b",
    r"\bP/B\b",
    r"\bP/ABV\b",
    r"\bEV/EBITDA\b",
    r"\bEV/EBIT\b",
    r"\bEV/Sales\b",
    r"\bEV/Tonne\b",
    r"\bCFO/EBITDA\b",
    r"\bCFO/PAT\b",
    r"\bD/E\b",
    r"\b(?:ROE|ROCE|ROIC|RNOA|ROIIC|ROA|OPM|NPM|EBITDA|EBIT|NOPAT|NOA|NFA|PAT|PBT|EPS|DPS|BVPS|FCF|CFO|WACC|DCF|SOTP|CAGR|TTM|QGLP|CCC|DSO|CWIP|RPT|CARO|SEBI|IRDAI|RBI|CASA|NIM|GNPA|NNPA|PCR|CRAR|PPOP|AUM|VNB|ARPU|SSSG|TCV)s?\b",
    r"\bInd[-\s]?AS\s*\d+\b",
    r"\bQ[1-4]\s*FY\s*\d{2,4}\b",
    r"\bFY\s*\d{2,4}\b",
    r"\bReg(?:ulation)?\s*\d+(?:\(\d+\))?(?=\W|$)",
    r"\bSchedule\s+III\b",
    r"\bBeneish\b",
    r"\bDuPont\b",
]
_FIN_TOKEN_REGEX = re.compile("|".join(_FIN_TOKEN_PATTERNS), flags=re.IGNORECASE)
# Split on sentence-ending punctuation followed by whitespace + sentence starter.
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\"'])")
# Match lecture timestamps such as `[00:14:20]` or `14:20` to build citation locators.
_TIMESTAMP_RE = re.compile(r"\[?(\d{1,2}:\d{2}(?::\d{2})?)\]?")


class DocumentRecord(BaseModel):
    """Canonical metadata row matching PostgreSQL `documents`."""

    doc_id: str
    company_id: str | None = None
    source_name: Literal["zerodha_varsity", "custom_lecture", "nse", "bse", "company_ir"]
    doc_type: Literal[
        "xbrl_reg33",
        "xbrl_reg23_9",
        "xbrl_reg31",
        "xbrl_reg34",
        "annual_report",
        "concall",
        "varsity_chapter",
        "lecture_text",
        "lecture_pdf",
    ]
    title: str
    period: str | None = None
    url: str | None = None
    published_on: date
    hash: str


class SectionRecord(BaseModel):
    """Hierarchical TOC node matching PostgreSQL `document_sections` (RIT-RAG / Self-Route)."""

    section_id: str
    doc_id: str
    parent_section_id: str | None = None
    title: str
    canonical_tag: str | None = None
    page_start: int | None = None
    page_end: int | None = None
    summary: str | None = None


class ChunkRecord(BaseModel):
    """Immutable text chunk row matching PostgreSQL `chunks` (vectors live in `chunk_embeddings`)."""

    chunk_id: str
    doc_id: str
    collection: Literal["concepts", "filings"]
    source_name: str
    chunk_type: Literal["child", "parent", "proposition", "summary", "table", "visual"]
    parent_id: str | None = None
    chunk_seq: int
    company_id: str | None = None
    published_on: date
    fiscal_year: str | None = None
    fiscal_quarter: str | None = None
    doc_type: str
    section: str | None = None
    speaker: str | None = None
    speaker_role: Literal["management", "analyst", "moderator", "instructor"] | None = None
    chapter_no: int | None = None
    page_start: int | None = None
    page_end: int | None = None
    locator: str | None = None
    breadcrumb: str | None = None
    context: str | None = None
    text_origin: Literal["pdf_text", "docling_table", "vlm_markdown", "html", "plain_text"]
    text: str
    kw_tokens: str = ""


class RawSectionBlock(BaseModel):
    """Intermediate parser output representing one logical section, filing note, or dialogue turn."""

    title: str
    text: str
    tables: list[str] = Field(default_factory=list)
    visuals: list[tuple[str, int]] = Field(default_factory=list)  # (vlm_markdown, page_no)
    canonical_tag: str | None = None
    speaker: str | None = None
    speaker_role: Literal["management", "analyst", "moderator", "instructor"] | None = None
    table_origin: Literal["pdf_text", "docling_table", "vlm_markdown", "html", "plain_text"] | None = None
    summary: str | None = None
    page_start: int | None = None
    page_end: int | None = None
    locator: str | None = None


def estimate_tokens(text: str) -> int:
    """
    Fast deterministic token approximation (~1.33 tokens per whitespace word).

    Used at chunking time instead of a heavy model tokenizer so chunk boundaries
    remain fast, offline, and identical across environments.

    Example:
        >>> estimate_tokens("EV/EBITDA multiple is 12x")
        6
        >>> estimate_tokens("")
        1
    """
    words = len(text.split())
    # Clamp to >= 1 so empty/whitespace inputs never yield zero-token chunks.
    return max(1, int(words * 1.33))


def make_chunk_id(doc_id: str, chunk_type: str, chunk_seq: int, text: str) -> str:
    """
    Generate a deterministic, immutable `chunk_id` hashed from document/sequence/content.

    Because `chunk_embeddings` references `chunks.chunk_id` via FK, keeping `chunk_id`
    stable across runs preserves historical `FindingSpec` and `QuotedFigure` links.

    Example:
        >>> cid = make_chunk_id("varsity:fa:01:intro", "child", 2, "Return on Equity")
        >>> cid.startswith("varsity:fa:01:intro:child:2:")
        True
    """
    # 16 hex chars (64 bits) keeps PK/FK keys compact while avoiding per-doc collisions.
    h = hashlib.sha256(f"{doc_id}|{chunk_type}|{chunk_seq}|{text}".encode()).hexdigest()[:16]
    return f"{doc_id}:{chunk_type}:{chunk_seq}:{h}"


def extract_kw_tokens(text: str) -> str:
    """
    Extract normalized financial terms for PostgreSQL `simple`-dictionary weight-A FTS.

    Emits both slash-intact (`EV/EBITDA`) and underscore-normalized (`EV_EBITDA`) forms
    so user queries match regardless of punctuation tokenization differences.

    Example:
        >>> extract_kw_tokens("EV/EBITDA in Q2 FY26 under Reg 23(9)")
        'EV/EBITDA EV_EBITDA Q2FY26 REG23(9)'
    """
    matches = _FIN_TOKEN_REGEX.findall(text)
    if not matches:
        return ""
    # Normalize whitespace and deduplicate while preserving original discovery order.
    seen: set[str] = set()
    ordered: list[str] = []
    for m in matches:
        # Collapse spaces (e.g. "Q2 FY26" -> "Q2FY26", "Ind AS 116" -> "INDAS116")
        # so spacing differences between queries and filings still match.
        norm = re.sub(r"\s+", "", m.upper())
        for token in (norm, norm.replace("/", "_")):
            if token and token not in seen:
                seen.add(token)
                ordered.append(token)
    return " ".join(ordered)


def compute_concepts_corpus_hash(docs: list[DocumentRecord]) -> str:
    """
    Compute a deterministic SHA-256 fingerprint over all concept documents.

    Sorted by `doc_id` so file/crawl order never alters the resulting corpus hash.

    Example:
        >>> len(compute_concepts_corpus_hash([]))
        24
    """
    pairs = sorted((d.doc_id, d.hash) for d in docs)
    return hashlib.sha256("\n".join(f"{k}:{v}" for k, v in pairs).encode("utf-8")).hexdigest()[:24]


def split_into_sentence_windows(
    text: str,
    target_tokens: int = 280,
    max_tokens: int = 380,
) -> list[str]:
    """
    Group sentences into windows bounded by `[target_tokens, max_tokens]` without
    ever slicing mid-sentence.

    If adding the next sentence would overshoot `max_tokens` (or meaningfully overshoot
    `target_tokens` once `target_tokens` has already been reached), the buffer flushes first.

    Example:
        >>> split_into_sentence_windows("First sentence. Second sentence.", target_tokens=20)
        ['First sentence. Second sentence.']
    """
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    sentences: list[str] = []
    for para in paragraphs:
        sents = [s.strip() for s in _SENTENCE_SPLIT_RE.split(para) if s.strip()]
        sentences.extend(sents)

    if not sentences:
        return []

    windows: list[str] = []
    buf: list[str] = []
    buf_tok = 0

    for sent in sentences:
        s_tok = estimate_tokens(sent)
        # Allow up to +60 tokens past target_tokens so a short trailing sentence stays
        # with its window instead of creating a tiny orphan fragment.
        if buf and (
            buf_tok + s_tok > max_tokens
            or (buf_tok >= target_tokens and buf_tok + s_tok > target_tokens + 60)
        ):
            windows.append(" ".join(buf))
            buf = [sent]
            buf_tok = s_tok
        else:
            buf.append(sent)
            buf_tok += s_tok

    if buf:
        windows.append(" ".join(buf))
    return windows


def build_parent_child_chunks(
    doc: DocumentRecord,
    blocks: list[RawSectionBlock],
    *,
    collection: Literal["concepts", "filings"] = "concepts",
    text_origin: Literal["pdf_text", "docling_table", "vlm_markdown", "html", "plain_text"],
    chapter_no: int | None = None,
    speaker_role: Literal["management", "analyst", "moderator", "instructor"] | None = None,
    fiscal_year: str | None = None,
    fiscal_quarter: str | None = None,
    include_situating_context: bool = True,
    parent_max_tokens: int = 1350,
    child_target_tokens: int = 280,
    child_max_tokens: int = 380,
) -> tuple[list[SectionRecord], list[ChunkRecord]]:
    """
    Convert parsed `RawSectionBlock`s into:
      1. `SectionRecord` entries for `document_sections` (TOC navigation / Self-Route)
      2. Parent chunks (800-1,350 tokens) for full-context expansion
      3. Child chunks (200-380 tokens) with situating `context` for precise retrieval/rerank
      4. Standalone Table chunks (`chunk_type='table'`, `context=None`) kept intact

    Every chunk receives a strictly monotonic `chunk_seq` within `doc_id` so CRAG
    neighbor-window trimming (`[child-1, child, child+1]`) works via SQL range queries.

    Example:
        >>> doc = DocumentRecord(
        ...     doc_id="lecture:demo",
        ...     source_name="custom_lecture",
        ...     doc_type="lecture_text",
        ...     title="Demo Lecture",
        ...     published_on=date(2025, 1, 1),
        ...     hash="abc123",
        ... )
        >>> blocks = [RawSectionBlock(title="ROCE", text="ROCE measures capital efficiency.")]
        >>> sections, chunks = build_parent_child_chunks(doc, blocks, text_origin="plain_text")
        >>> [c.chunk_type for c in chunks]
        ['parent', 'child']
    """
    sections: list[SectionRecord] = []
    chunks: list[ChunkRecord] = []
    seq = 0
    seen_sec_titles: dict[tuple[str, str | None], SectionRecord] = {}

    for block in blocks:
        eff_tag = block.canonical_tag or (
            "lecture_topic" if doc.source_name == "custom_lecture" else None
        )
        sec_key = (block.title, eff_tag)
        if sec_key not in seen_sec_titles:
            sec_id = f"{doc.doc_id}:sec:{len(sections) + 1}"
            sec_rec = SectionRecord(
                section_id=sec_id,
                doc_id=doc.doc_id,
                title=block.title,
                canonical_tag=eff_tag,
                page_start=block.page_start,
                page_end=block.page_end,
                summary=block.summary,
            )
            sections.append(sec_rec)
            seen_sec_titles[sec_key] = sec_rec
        else:
            existing_sec = seen_sec_titles[sec_key]
            if block.page_end is not None and (
                existing_sec.page_end is None or block.page_end > existing_sec.page_end
            ):
                existing_sec.page_end = block.page_end

        eff_role = block.speaker_role if block.speaker_role is not None else speaker_role
        eff_speaker = block.speaker
        breadcrumb = f"{doc.title} > {block.title}"
        if eff_speaker:
            breadcrumb = f"{breadcrumb} ({eff_speaker})"

        # Split oversized sections into ~1,000-1,350 token parent groups before emitting children
        # so parent expansion stays within token budgets during synthesis.
        clean_block_text = block.text.strip()
        parent_texts = (
            [clean_block_text]
            if not clean_block_text or estimate_tokens(clean_block_text) <= parent_max_tokens
            else split_into_sentence_windows(
                clean_block_text, target_tokens=1000, max_tokens=parent_max_tokens
            )
        )

        for p_idx, p_text in enumerate(parent_texts, start=1):
            if not p_text:
                continue
            seq += 1
            p_breadcrumb = (
                breadcrumb if len(parent_texts) == 1 else f"{breadcrumb} (Part {p_idx})"
            )
            parent_id = make_chunk_id(doc.doc_id, "parent", seq, p_text)
            chunks.append(
                ChunkRecord(
                    chunk_id=parent_id,
                    doc_id=doc.doc_id,
                    collection=collection,
                    source_name=doc.source_name,
                    chunk_type="parent",
                    parent_id=None,
                    chunk_seq=seq,
                    company_id=doc.company_id,
                    published_on=doc.published_on,
                    fiscal_year=fiscal_year,
                    fiscal_quarter=fiscal_quarter,
                    doc_type=doc.doc_type,
                    section=block.title,
                    speaker=eff_speaker,
                    speaker_role=eff_role,
                    chapter_no=chapter_no,
                    page_start=block.page_start,
                    page_end=block.page_end,
                    locator=block.locator,
                    breadcrumb=p_breadcrumb,
                    context=None,  # Parent chunks do not need situating prefix
                    text_origin=text_origin,
                    text=p_text,
                    kw_tokens=extract_kw_tokens(f"{p_breadcrumb} {p_text}"),
                )
            )

            child_windows = split_into_sentence_windows(
                p_text, target_tokens=child_target_tokens, max_tokens=child_max_tokens
            )
            for c_text in child_windows:
                seq += 1
                # Deterministic structural situating context: situates orphan chunks during
                # retrieval without injecting external financial digits (Governing Rule 1).
                situating_ctx = (
                    (
                        f"From {doc.source_name.replace('_', ' ')} document '{doc.title}', "
                        f"section '{block.title}'."
                    )
                    if include_situating_context
                    else None
                )
                child_id = make_chunk_id(doc.doc_id, "child", seq, c_text)
                chunks.append(
                    ChunkRecord(
                        chunk_id=child_id,
                        doc_id=doc.doc_id,
                        collection=collection,
                        source_name=doc.source_name,
                        chunk_type="child",
                        parent_id=parent_id,
                        chunk_seq=seq,
                        company_id=doc.company_id,
                        published_on=doc.published_on,
                        fiscal_year=fiscal_year,
                        fiscal_quarter=fiscal_quarter,
                        doc_type=doc.doc_type,
                        section=block.title,
                        speaker=eff_speaker,
                        speaker_role=eff_role,
                        chapter_no=chapter_no,
                        page_start=block.page_start,
                        page_end=block.page_end,
                        locator=block.locator,
                        breadcrumb=p_breadcrumb,
                        context=situating_ctx,
                        text_origin=text_origin,
                        text=c_text,
                        kw_tokens=extract_kw_tokens(f"{p_breadcrumb} {c_text}"),
                    )
                )

        # Keep every table intact as a standalone table chunk (`context=None`).
        # `001_initial_schema.sql` uses `coalesce(context, '')` inside `search_tsv` so
        # NULL `context` never suppresses FTS indexing on tables.
        tbl_origin = block.table_origin or text_origin
        for t_idx, table_md in enumerate(block.tables, start=1):
            t_clean = table_md.strip()
            if not t_clean:
                continue
            seq += 1
            t_breadcrumb = f"{breadcrumb} > Table {t_idx}"
            t_page = block.page_start
            chunks.append(
                ChunkRecord(
                    chunk_id=make_chunk_id(doc.doc_id, "table", seq, t_clean),
                    doc_id=doc.doc_id,
                    collection=collection,
                    source_name=doc.source_name,
                    chunk_type="table",
                    parent_id=None,
                    chunk_seq=seq,
                    company_id=doc.company_id,
                    published_on=doc.published_on,
                    fiscal_year=fiscal_year,
                    fiscal_quarter=fiscal_quarter,
                    doc_type=doc.doc_type,
                    section=block.title,
                    speaker=eff_speaker,
                    speaker_role=eff_role,
                    chapter_no=chapter_no,
                    page_start=t_page,
                    page_end=t_page if t_page is not None else block.page_end,
                    locator=block.locator,
                    breadcrumb=t_breadcrumb,
                    context=None,
                    text_origin=tbl_origin,
                    text=t_clean,
                    kw_tokens=extract_kw_tokens(f"{t_breadcrumb} {t_clean}"),
                )
            )

        # Optional 1-page visual chart/table markdown transcriptions (`page_start == page_end`)
        for v_idx, (vis_md, vis_page) in enumerate(block.visuals, start=1):
            v_clean = vis_md.strip()
            if not v_clean:
                continue
            seq += 1
            v_breadcrumb = f"{breadcrumb} > Visual {v_idx} (p. {vis_page})"
            chunks.append(
                ChunkRecord(
                    chunk_id=make_chunk_id(doc.doc_id, "visual", seq, v_clean),
                    doc_id=doc.doc_id,
                    collection=collection,
                    source_name=doc.source_name,
                    chunk_type="visual",
                    parent_id=None,
                    chunk_seq=seq,
                    company_id=doc.company_id,
                    published_on=doc.published_on,
                    fiscal_year=fiscal_year,
                    fiscal_quarter=fiscal_quarter,
                    doc_type=doc.doc_type,
                    section=block.title,
                    speaker=None,
                    speaker_role=None,
                    chapter_no=chapter_no,
                    page_start=vis_page,
                    page_end=vis_page,
                    locator=f"p. {vis_page}",
                    breadcrumb=v_breadcrumb,
                    context=None,
                    text_origin="vlm_markdown",
                    text=v_clean,
                    kw_tokens=extract_kw_tokens(f"{v_breadcrumb} {v_clean}"),
                )
            )

    return sections, chunks


def parse_lecture_text_blocks(raw_text: str, default_title: str) -> list[RawSectionBlock]:
    """
    Parse a lecture `.txt` or `.md` file into coherent `RawSectionBlock`s.

    Two modes:
      1. **Structured notes/slides:** When at least 2 headings (`# / ## / ###`,
         `Slide N:`, or `Topic N:`) are detected, split cleanly on heading boundaries.
      2. **Raw transcript / plain prose:** Group lines into ~900-1,150 token segments,
         preferring blank-line paragraph breaks once above 850 tokens, and recording
         `[HH:MM:SS]` timestamp spans (or `lines X-Y` fallback) in `locator`.

    Example:
        >>> md = "# Intro\\nWelcome.\\n## Ratios\\nROE and ROCE."
        >>> [b.title for b in parse_lecture_text_blocks(md, "Course")]
        ['Intro', 'Ratios']
    """
    lines = raw_text.splitlines()
    heading_re = re.compile(
        r"^\s*(?:#{1,3}\s+(.+)|Slide\s+\d+\s*[:\-]\s*(.+)|Topic\s+\d+\s*[:\-]\s*(.+))$",
        re.IGNORECASE,
    )

    heading_indices: list[tuple[int, str]] = []
    for i, line in enumerate(lines):
        m = heading_re.match(line)
        if m:
            title = next(g for g in m.groups() if g is not None).strip()
            heading_indices.append((i, title))

    # Require >= 2 headings so a single top-level title on a long raw transcript does
    # not collapse the entire document into one oversized section block.
    if len(heading_indices) >= 2:
        blocks: list[RawSectionBlock] = []
        # Capture any introductory text appearing before the first explicit heading.
        if heading_indices[0][0] > 0:
            preamble = "\n".join(lines[: heading_indices[0][0]]).strip()
            if preamble:
                blocks.append(
                    RawSectionBlock(
                        title=f"{default_title} — Overview",
                        text=preamble,
                        locator=f"lines 1-{heading_indices[0][0]}",
                    )
                )
        for idx, (start_line, title) in enumerate(heading_indices):
            end_line = heading_indices[idx + 1][0] if idx + 1 < len(heading_indices) else len(lines)
            body = "\n".join(lines[start_line + 1 : end_line]).strip()
            if not body:
                continue
            ts = _TIMESTAMP_RE.findall(body)
            locator = f"{ts[0]}-{ts[-1]}" if len(ts) >= 2 else f"lines {start_line + 1}-{end_line}"
            blocks.append(RawSectionBlock(title=title, text=body, locator=locator))
        return blocks

    # Unstructured transcript / plain prose fallback: group into ~900-1,150 token topic segments.
    blocks = []
    buf_lines: list[tuple[int, str]] = []
    buf_tokens = 0
    seg_no = 0

    def flush() -> None:
        nonlocal seg_no, buf_lines, buf_tokens
        if not buf_lines:
            return
        seg_no += 1
        start_ln = buf_lines[0][0]
        end_ln = buf_lines[-1][0]
        body = "\n".join(ln for _, ln in buf_lines).strip()
        ts = _TIMESTAMP_RE.findall(body)
        locator = f"{ts[0]}-{ts[-1]}" if len(ts) >= 2 else f"lines {start_ln}-{end_ln}"
        blocks.append(
            RawSectionBlock(
                title=f"Segment {seg_no}",
                text=body,
                locator=locator,
            )
        )
        buf_lines = []
        buf_tokens = 0

    for ln_no, line in enumerate(lines, start=1):
        stripped = line.strip()
        if not stripped:
            # Prefer flushing at natural blank-line boundaries once segment is >= 850 tokens.
            if buf_tokens >= 850:
                flush()
            continue
        t = estimate_tokens(stripped)
        if buf_lines and buf_tokens + t > 1150:
            flush()
        buf_lines.append((ln_no, stripped))
        buf_tokens += t

    flush()
    return blocks
