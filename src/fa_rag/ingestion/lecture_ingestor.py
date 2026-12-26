"""
Ingestion pipeline for custom user-provided fundamental analysis lectures.

Supports BOTH:
  1. **Pre-chunked lecture JSONL / JSON files** (`.jsonl`, `.json`) such as
     `data/lectures/fa_course_lectures.jsonl` with fields:
     `chunk_id`, `lecture_no`, `lecture_title`, `source_file`, `section`, `topics`, `text`.
     - Preserves every curated chunk boundary and original `chunk_id` verbatim.
     - Separates any leading `[Course — Lecture ... | Section: ...]` bracket header
       from `text` into `chunks.context` (plus curated `topics`) so `chunks.text` stays
       pure verbatim prose for `QuotedFigure` span matching.
     - Merges curated `topics` directly into `kw_tokens` (PostgreSQL weight-'A' FTS).
     - Groups consecutive chunks per lecture into ~1,000-token `parent` chunks so
       parent expansion and `[child-1, child, child+1]` neighbor windows work identically
       for both Zerodha Varsity chapters and pre-chunked lectures.
  2. **Raw lecture files** (`.txt`, `.md`, `.pdf`) split via `parse_lecture_text_blocks`
     or Docling (MIT) / `pypdf`.

All lecture outputs route into `collection='concepts'` with `source_name='custom_lecture'`
alongside Zerodha Varsity FA (`source_name='zerodha_varsity'`).
"""

from __future__ import annotations

import functools
import hashlib
import json
import re
from collections import defaultdict
from datetime import date
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field
from pypdf import PdfReader

from fa_rag.config import settings
from fa_rag.ingestion.chunking import (
    ChunkRecord,
    DocumentRecord,
    RawSectionBlock,
    SectionRecord,
    build_parent_child_chunks,
    estimate_tokens,
    extract_kw_tokens,
    make_chunk_id,
    parse_lecture_text_blocks,
)

SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf", ".jsonl", ".json"}
_LEADING_BRACKET_HEADER_RE = re.compile(r"^\s*\[([^\]]+)\]\s*\n+(.+)$", re.DOTALL)
# Historical pre-2020 course recording date so back-dated PIT concept queries remain accurate.
DEFAULT_PRECHUNKED_LECTURE_DATE = date(2019, 10, 1)


class PreChunkedLectureItem(BaseModel):
    """Schema validating each record in a pre-chunked lecture JSONL / JSON file."""

    chunk_id: str
    collection: str = "lecture_transcripts"
    source_type: str = "lecture"
    lecture_no: int
    lecture_title: str
    source_file: str | None = None
    section: str
    topics: list[str] = Field(default_factory=list)
    text: str


def _slugify(name: str) -> str:
    """
    Normalize a lecture filename stem into a stable URL/ID slug.

    Example:
        >>> _slugify("Lecture 01: ROE & ROCE")
        'lecture-01-roe-roce'
    """
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-") or "lecture"


def _split_header_and_body(raw_text: str) -> tuple[str | None, str]:
    """
    Separate an optional leading `[Fundamental Analysis Course — ...]` header line
    from the verbatim lecture body so `chunks.text` remains pure source prose while
    `chunks.context` carries the course/lecture/section situational prefix.

    Example:
        >>> _split_header_and_body("[Course — Lec 1]\\nROCE measures capital efficiency.")
        ('Course — Lec 1', 'ROCE measures capital efficiency.')
    """
    m = _LEADING_BRACKET_HEADER_RE.match(raw_text.strip())
    if m:
        return m.group(1).strip(), m.group(2).strip()
    return None, raw_text.strip()


def _merge_kw_tokens(text: str, topics: list[str]) -> str:
    """
    Combine automatic Indian-finance acronym extraction with the lecture's curated
    `topics` list for PostgreSQL `simple`-dictionary weight-'A' FTS.

    Example:
        >>> _merge_kw_tokens("Check EV/EBITDA", ["ROCE", "EV/EBITDA"])
        'EV/EBITDA EV_EBITDA ROCE'
    """
    tokens: list[str] = []
    seen: set[str] = set()

    def _add(tok: str) -> None:
        clean = tok.strip()
        if clean and clean.lower() not in seen:
            seen.add(clean.lower())
            tokens.append(clean)

    for t in extract_kw_tokens(text).split():
        _add(t)
    for topic in topics:
        # Preserve multi-word topic terms as space-separated simple lexemes + slash variants
        _add(topic)
        if "/" in topic:
            _add(topic.replace("/", "_"))
    return " ".join(tokens)


def _load_prechunked_items(file_path: Path) -> list[PreChunkedLectureItem]:
    """
    Read either JSONL (one object per line) or a JSON array into validated models.

    Example:
        >>> # items = _load_prechunked_items(Path("data/lectures/fa_course_lectures.jsonl"))
    """
    raw = file_path.read_text(encoding="utf-8", errors="replace").strip()
    if not raw:
        return []
    # Sniff leading `[` so `.json` array files and `.jsonl` line-delimited files share one loader.
    if raw.startswith("["):
        data = json.loads(raw)
        return [PreChunkedLectureItem.model_validate(obj) for obj in data]

    items: list[PreChunkedLectureItem] = []
    for ln_no, line in enumerate(raw.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            obj = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON on line {ln_no} of {file_path}: {exc}") from exc
        items.append(PreChunkedLectureItem.model_validate(obj))
    return items


def ingest_prechunked_lecture_file(
    file_path: Path,
    *,
    published_on: date | None = None,
    parent_max_tokens: int = 1150,
    _preloaded_items: list[PreChunkedLectureItem] | None = None,
) -> list[tuple[DocumentRecord, list[SectionRecord], list[ChunkRecord]]]:
    """
    Ingest a pre-chunked `.jsonl` / `.json` lecture dataset, grouping records by
    `lecture_no` into one `(DocumentRecord, SectionRecord[], ChunkRecord[])` bundle
    per lecture while preserving original `chunk_id`s and curated `topics`.

    Example:
        >>> # path = Path("data/lectures/fa_course_lectures.jsonl")
        >>> # doc, sections, chunks = ingest_prechunked_lecture_file(path)[0]
    """
    items = _preloaded_items if _preloaded_items is not None else _load_prechunked_items(file_path)
    if not items:
        return []

    by_lecture: dict[int, list[PreChunkedLectureItem]] = defaultdict(list)
    for item in items:
        by_lecture[item.lecture_no].append(item)

    bundles: list[tuple[DocumentRecord, list[SectionRecord], list[ChunkRecord]]] = []
    pub_date = published_on or DEFAULT_PRECHUNKED_LECTURE_DATE

    for lecture_no in sorted(by_lecture):
        lec_items = by_lecture[lecture_no]
        lec_title = lec_items[0].lecture_title
        doc_id = f"lecture:fa-course-{lecture_no:02d}"

        # Deterministic content hash over all child chunks of this lecture.
        canonical_payload = "\n".join(f"{it.chunk_id}|{it.section}|{it.text}" for it in lec_items)
        content_hash = hashlib.sha256(canonical_payload.encode("utf-8")).hexdigest()[:24]

        doc = DocumentRecord(
            doc_id=doc_id,
            company_id=None,
            source_name="custom_lecture",
            doc_type="lecture_text",
            title=f"Lecture {lecture_no}: {lec_title}",
            period=None,
            url=None,
            published_on=pub_date,
            hash=content_hash,
        )

        # Build TOC `document_sections` entries (one per unique section in order).
        sections: list[SectionRecord] = []
        seen_sections: set[str] = set()
        for it in lec_items:
            if it.section not in seen_sections:
                seen_sections.add(it.section)
                sections.append(
                    SectionRecord(
                        section_id=f"{doc_id}:sec:{len(sections) + 1}",
                        doc_id=doc_id,
                        title=it.section,
                        canonical_tag="lecture_topic",
                        summary=", ".join(it.topics) if it.topics else None,
                    )
                )

        # Group consecutive pre-chunked children into ~1,000-1,150 token Parent chunks
        # so parent expansion & CRAG neighbor windows work identically to Varsity chapters.
        # Split header/body once per item instead of 3x.
        parent_groups: list[list[tuple[PreChunkedLectureItem, str | None, str]]] = []
        cur_group: list[tuple[PreChunkedLectureItem, str | None, str]] = []
        cur_tokens = 0
        for it in lec_items:
            header, body = _split_header_and_body(it.text)
            tok = estimate_tokens(body)
            if cur_group and cur_tokens + tok > parent_max_tokens:
                parent_groups.append(cur_group)
                cur_group = [(it, header, body)]
                cur_tokens = tok
            else:
                cur_group.append((it, header, body))
                cur_tokens += tok
        if cur_group:
            parent_groups.append(cur_group)

        chunks: list[ChunkRecord] = []
        seq = 0
        for p_idx, group in enumerate(parent_groups, start=1):
            section_span = (
                group[0][0].section
                if len(group) == 1
                else f"{group[0][0].section} .. {group[-1][0].section}"
            )
            parent_text = "\n\n".join(f"## {it.section}\n{body}" for it, _, body in group)
            all_topics = [t for it, _, _ in group for t in it.topics]
            seq += 1
            parent_id = make_chunk_id(doc_id, "parent", seq, parent_text)
            p_breadcrumb = f"{doc.title} > Part {p_idx}: {section_span}"
            chunks.append(
                ChunkRecord(
                    chunk_id=parent_id,
                    doc_id=doc_id,
                    collection="concepts",
                    source_name="custom_lecture",
                    chunk_type="parent",
                    parent_id=None,
                    chunk_seq=seq,
                    company_id=None,
                    published_on=pub_date,
                    doc_type="lecture_text",
                    section=section_span,
                    speaker_role="instructor",
                    chapter_no=lecture_no,
                    locator=f"{group[0][0].chunk_id}..{group[-1][0].chunk_id}",
                    breadcrumb=p_breadcrumb,
                    context=None,
                    text_origin="plain_text",
                    text=parent_text,
                    kw_tokens=_merge_kw_tokens(parent_text, all_topics),
                )
            )

            # Emit each curated child chunk preserving its original `chunk_id` verbatim.
            for it, header, body in group:
                seq += 1
                topic_str = f" Topics: {', '.join(it.topics)}." if it.topics else ""
                ctx_prefix = header or f"{doc.title} | Section: {it.section}"
                situating_ctx = f"{ctx_prefix}.{topic_str}"
                src_ref = f" ({it.source_file})" if it.source_file else ""
                chunks.append(
                    ChunkRecord(
                        chunk_id=it.chunk_id,
                        doc_id=doc_id,
                        collection="concepts",
                        source_name="custom_lecture",
                        chunk_type="child",
                        parent_id=parent_id,
                        chunk_seq=seq,
                        company_id=None,
                        published_on=pub_date,
                        doc_type="lecture_text",
                        section=it.section,
                        speaker_role="instructor",
                        chapter_no=lecture_no,
                        locator=f"Lecture {lecture_no}{src_ref} — {it.chunk_id}",
                        breadcrumb=f"{doc.title} > {it.section}",
                        context=situating_ctx,
                        text_origin="plain_text",
                        text=body,
                        kw_tokens=_merge_kw_tokens(f"{it.section} {body}", it.topics),
                    )
                )

        bundles.append((doc, sections, chunks))
    return bundles


@functools.lru_cache(maxsize=1)
def _get_docling_converter() -> Any:
    from docling.document_converter import DocumentConverter  # type: ignore

    return DocumentConverter()


def _parse_pdf_to_blocks(pdf_path: Path, default_title: str) -> tuple[list[RawSectionBlock], str]:
    """
    Parse a lecture PDF into `RawSectionBlock`s.

    Prefers MIT-licensed `docling` (when the `[pdf]` extra is installed) to recover
    structured headings and tables as Markdown; falls back to `pypdf` page-by-page
    text extraction when Docling is not installed.

    Example:
        >>> # blocks, raw_md = _parse_pdf_to_blocks(Path("notes.pdf"), "Valuation Notes")
    """
    try:
        converter = _get_docling_converter()
        conv = converter.convert(str(pdf_path))
        md = conv.document.export_to_markdown()
        blocks = parse_lecture_text_blocks(md, default_title=default_title)
        return blocks, md
    except ImportError:
        # Fallback when optional `[pdf]` (docling) extra is not installed: emit one block/page.
        reader = PdfReader(str(pdf_path))
        blocks: list[RawSectionBlock] = []
        full_pages: list[str] = []
        for idx, page in enumerate(reader.pages, start=1):
            txt = (page.extract_text() or "").strip()
            if not txt:
                continue
            full_pages.append(txt)
            blocks.append(
                RawSectionBlock(
                    title=f"Page {idx}",
                    text=txt,
                    page_start=idx,
                    page_end=idx,
                    locator=f"page {idx}",
                )
            )
        return blocks, "\n\n".join(full_pages)


def ingest_lecture_file(
    file_path: Path,
    published_on: date | None = None,
) -> tuple[DocumentRecord, list[SectionRecord], list[ChunkRecord]]:
    """
    Ingest a single raw `.txt`, `.md`, or `.pdf` lecture file into `DocumentRecord`,
    `SectionRecord`s, and `ChunkRecord`s tagged with `source_name='custom_lecture'`.
    (For pre-chunked `.jsonl`/`.json` files that span multiple lectures, call
    `ingest_prechunked_lecture_file()` or `ingest_lectures_directory()`.)

    Example:
        >>> # doc, sections, chunks = ingest_lecture_file(Path("data/lectures/notes.md"))
    """
    ext = file_path.suffix.lower()
    if ext not in {".txt", ".md", ".pdf"}:
        raise ValueError(
            f"Unsupported raw lecture extension '{ext}'; use ingest_prechunked_lecture_file for .json/.jsonl"
        )

    title = file_path.stem.replace("_", " ").replace("-", " ").strip().title()
    slug = _slugify(file_path.stem)

    if ext == ".pdf":
        blocks, canonical_text = _parse_pdf_to_blocks(file_path, default_title=title)
        doc_type: Literal["lecture_text", "lecture_pdf"] = "lecture_pdf"
        text_origin: Literal["plain_text", "pdf_text"] = "pdf_text"
    else:
        canonical_text = file_path.read_text(encoding="utf-8", errors="replace").strip()
        blocks = parse_lecture_text_blocks(canonical_text, default_title=title)
        doc_type = "lecture_text"
        text_origin = "plain_text"

    content_hash = hashlib.sha256(canonical_text.encode("utf-8")).hexdigest()[:24]
    doc_id = f"lecture:{slug}"

    doc = DocumentRecord(
        doc_id=doc_id,
        company_id=None,
        source_name="custom_lecture",
        doc_type=doc_type,
        title=title,
        period=None,
        url=None,
        published_on=published_on or date.today(),
        hash=content_hash,
    )

    sections, chunks = build_parent_child_chunks(
        doc,
        blocks,
        collection="concepts",
        text_origin=text_origin,
        chapter_no=None,
        speaker_role="instructor",
    )
    return doc, sections, chunks


def ingest_lectures_directory(
    lectures_dir: Path | None = None,
    output_dir: Path | None = None,
    published_on: date | None = None,
) -> list[tuple[DocumentRecord, list[SectionRecord], list[ChunkRecord]]]:
    """
    Scan `data/lectures/` for `.jsonl`, `.json`, `.txt`, `.md`, and `.pdf` lecture files,
    normalize them into unified `collection='concepts'` bundles, and export JSON inspection
    artifacts to `data/processed_lectures/`.

    Deduplication rule:
      Pre-chunked `.jsonl`/`.json` files are processed FIRST. Any raw `.txt`/`.md`/`.pdf`
      file in the same directory whose filename (case-insensitive) is already referenced in
      a pre-chunked item's `source_file` field (e.g., `Transcript1.txt` .. `Transcript11.txt`
      covered by `fa_course_lectures.jsonl`) is automatically skipped so raw transcripts
      never duplicate curated pre-chunked lectures in the RAG index.

    Example:
        >>> # bundles = ingest_lectures_directory()
    """
    src_dir = lectures_dir or settings.lectures_dir
    out_dir = output_dir or (settings.data_dir / "processed_lectures")
    out_dir.mkdir(parents=True, exist_ok=True)

    if not src_dir.exists():
        return []

    all_files = sorted(
        p for p in src_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    prechunked_files = [p for p in all_files if p.suffix.lower() in {".jsonl", ".json"}]
    raw_files = [p for p in all_files if p.suffix.lower() not in {".jsonl", ".json"}]

    # Track raw source filenames already represented in pre-chunked JSONL/JSON files
    # (case-insensitive so `transcript10.txt` matches `"source_file": "Transcript10.txt"`).
    covered_source_files: set[str] = set()
    results: list[tuple[DocumentRecord, list[SectionRecord], list[ChunkRecord]]] = []

    for path in prechunked_files:
        loaded_items = _load_prechunked_items(path)
        for item in loaded_items:
            if item.source_file:
                covered_source_files.add(Path(item.source_file).name.lower())
        results.extend(
            ingest_prechunked_lecture_file(
                path, published_on=published_on, _preloaded_items=loaded_items
            )
        )

    for path in raw_files:
        if path.name.lower() in covered_source_files:
            continue
        results.append(ingest_lecture_file(path, published_on=published_on))

    # Remove stale `lecture-*.json` inspection files from earlier runs before writing fresh ones
    expected_artifacts = {f"{_slugify(doc.doc_id)}.json" for doc, _, _ in results}
    for old_file in out_dir.glob("lecture-*.json"):
        if old_file.name not in expected_artifacts:
            old_file.unlink()

    for doc, sections, chunks in results:
        artifact = out_dir / f"{_slugify(doc.doc_id)}.json"
        artifact.write_text(
            json.dumps(
                {
                    "document": doc.model_dump(mode="json"),
                    "sections": [s.model_dump(mode="json") for s in sections],
                    "chunks": [c.model_dump(mode="json") for c in chunks],
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
    return results
