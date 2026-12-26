"""
Phase 2 Ingestion Pipeline for Annual Reports & Earnings Concalls (`collection='filings'`).

Design invariants (v2.6):
1. **Concall Dialogue State-Machine Pre-Parser (`parse_concall_transcript_pages`):**
   - Runs BEFORE chunking on earnings call transcripts (`doc_type='concall'`).
   - Extracts Page-1 / preamble *"Management Participants"* & *"Moderator"* rosters.
   - Detects the exact transition boundary from `prepared_remarks` to `analyst_qa`.
   - Classifies every speaker turn as `management | analyst | moderator` while keeping
     `chunks.text` verbatim for span-exact `QuotedFigure` verification.
2. **Annual Report TOC & Table-Intact Parser (`parse_annual_report_pages`):**
   - Uses **Docling (MIT, `DocumentConverter` + `TableFormer`)** automatically when
     installed (`uv sync --extra pdf`), falling back deterministically to `pypdf` +
     multi-column financial table detection so CI and lightweight local runs need no GPU.
   - Maps statutory Indian headings to Spec §4.2 `canonical_tag` values (`mda`,
     `boards_report`, `auditor_caro`, `related_party`, `contingent_liabilities`,
     `schedule_iii_ageing`, `msme_dues`, `segment_note`).
   - Preserves every table whole (`chunk_type='table'`, `context=None`, `page_start == page_end`)
     so `search_tsv` (`concat_ws`) indexes every table with zero NULL-wipeout rows.
"""

from __future__ import annotations

import functools
import hashlib
import importlib.util
import json
import logging
import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Literal

from pypdf import PdfReader

from fa_rag.config import settings
from fa_rag.ingestion.chunking import (
    ChunkRecord,
    DocumentRecord,
    RawSectionBlock,
    SectionRecord,
    build_parent_child_chunks,
)
from fa_rag.ingestion.nse_downloader import compute_effective_pit_date, parse_nse_broadcast_date
from fa_rag.ingestion.seed_loader import load_seed_catalog

SUPPORTED_FILING_EXTENSIONS = {".pdf", ".md", ".txt"}
logger = logging.getLogger(__name__)

CanonicalSectionTag = Literal[
    "mda",
    "boards_report",
    "auditor_caro",
    "related_party",
    "contingent_liabilities",
    "schedule_iii_ageing",
    "msme_dues",
    "segment_note",
    "prepared_remarks",
    "analyst_qa",
]

# =====================================================================
# 1. CANONICAL ANNUAL REPORT TOC TAG CLASSIFIER
# =====================================================================

_SECTION_TAG_RULES: tuple[tuple[CanonicalSectionTag, re.Pattern[str]], ...] = (
    (
        "auditor_caro",
        re.compile(
            r"\b(?:independent\s+auditor|auditors?['’]?\s+report|caro\s*20\d{2}|"
            r"companies\s*\(\s*auditor['’]?s?\s+report\s*\)\s+order|"
            r"annexure\s+[ab12]\s+to\s+the\s+independent)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "schedule_iii_ageing",
        re.compile(
            r"\b(?:ageing\s+schedule|trade\s+receivables?\s+ageing|trade\s+payables?\s+ageing|"
            r"cwip\s+ageing|capital\s+work[- ]in[- ]progress\s+ageing)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "msme_dues",
        re.compile(
            r"\b(?:micro\s+and\s+small\s+enterprises|micro,\s*small\s+and\s+medium|\bmsme\b|"
            r"dues\s+to\s+micro)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "related_party",
        re.compile(
            r"\b(?:related\s+party\s+(?:disclosures?|transactions?)|ind[- ]?as\s*24|"
            r"transactions\s+with\s+related\s+parties)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "contingent_liabilities",
        re.compile(
            r"\b(?:contingent\s+liabilit(?:y|ies)|commitments?\s+and\s+contingenc|"
            r"ind[- ]?as\s*37|claims?\s+against\s+the\s+company|disputed\s+tax)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "segment_note",
        re.compile(
            r"\b(?:segment\s+(?:reporting|information|revenue|results)|operating\s+segments|"
            r"ind[- ]?as\s*108)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "mda",
        re.compile(
            r"\b(?:management\s+discussion\s+(?:and|&)\s+analysis|\bmd&a\b)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "boards_report",
        re.compile(
            r"\b(?:board['’]?s?\s+report|directors['’]?\s+report)\b",
            re.IGNORECASE,
        ),
    ),
)


def classify_canonical_section_tag(text: str) -> CanonicalSectionTag | None:
    """Map an Indian Annual Report heading or note title to a Spec §4.2 `canonical_tag`."""
    for tag, pat in _SECTION_TAG_RULES:
        if pat.search(text):
            return tag
    return None


# =====================================================================
# 2. CONCALL DIALOGUE STATE-MACHINE PRE-PARSER
# =====================================================================

_HONORIFIC_RE = re.compile(r"^\s*(?:mr|ms|mrs|dr|shri|smt)\.?\s+", re.IGNORECASE)
_MGMT_ROSTER_HEADER_RE = re.compile(
    r"^\s*(?:management(?:\s+participants?)?|company\s+representatives?|represented\s+by|"
    r"corporate\s+participants?)\s*:?\s*$",
    re.IGNORECASE,
)
_MOD_ROSTER_HEADER_RE = re.compile(
    r"^\s*(?:moderator|operator|conference\s+host)s?\s*:?\s*$",
    re.IGNORECASE,
)
_ANALYST_ROSTER_HEADER_RE = re.compile(
    r"^\s*(?:analysts?|research\s+analysts?|questioners?|external\s+participants?)\s*:?\s*$",
    re.IGNORECASE,
)
_QA_TRANSITION_RE = re.compile(
    r"(?:question[- ]and[- ]answer\s+session|q\s*&\s*a\s+session|"
    r"we\s+will\s+now\s+begin\s+the\s+question|open\s+the\s+floor\s+for\s+questions|"
    r"first\s+question\s+is\s+from\s+the\s+line\s+of|we\s+can\s+now\s+take\s+questions)",
    re.IGNORECASE,
)
_SPEAKER_TURN_RE = re.compile(
    r"^\s*([A-Z][A-Za-z .,'()&/-]{1,72}?)\s*:\s*(.*)$"
)
_NON_SPEAKER_LABELS = frozenset(
    {
        "date",
        "time",
        "note",
        "disclaimer",
        "subject",
        "company",
        "symbol",
        "isin",
        "venue",
        "call duration",
        "transcript",
        "management",
        "management participants",
        "company representatives",
        "corporate participants",
        "analysts",
        "participants",
    }
)
_MGMT_TITLE_RE = re.compile(
    r"\b(?:ceo|cfo|coo|cto|cio|md|managing\s+director|chief\s+\w+\s+officer|"
    r"executive\s+director|whole[- ]time\s+director|president|chairman|"
    r"investor\s+relations|head\s+of\s+finance|group\s+cfo|vp|vice\s+president)\b",
    re.IGNORECASE,
)
_ANALYST_FIRM_RE = re.compile(
    r"\b(?:securities|equities|capital|institutional|broking|research|mutual\s+fund|"
    r"asset\s+management|\bamc\b|partners|advisors|investments|kotak|motilal|ambit|"
    r"jefferies|morgan|goldman|clsa|ubs|citi|bofa|nomura|hsbc|jpmorgan|icici\s+sec|"
    r"hdfc\s+sec|axis\s+cap|iifl|nuvama|edelweiss|emkay|jm\s+financial)\b",
    re.IGNORECASE,
)
_MODERATOR_NAME_RE = re.compile(
    r"^(?:moderator|operator|chorus\s+call|conference\s+operator|host)\b",
    re.IGNORECASE,
)


def _normalize_person_name(raw_name: str) -> str:
    """Strip honorifics, parenthetical roles, and extra spaces for roster matching."""
    base = re.split(r"[\(\-–—,:]", raw_name, maxsplit=1)[0]
    base = _HONORIFIC_RE.sub("", base).strip().lower()
    return re.sub(r"\s+", " ", base)


@dataclass
class ConcallRoster:
    """Extracted Page-1 participant roster from an Indian earnings call transcript."""

    management_names: set[str] = field(default_factory=set)
    management_surnames: set[str] = field(default_factory=set)
    moderator_names: set[str] = field(default_factory=set)
    analyst_names: set[str] = field(default_factory=set)

    def register_management(self, raw_line: str) -> None:
        norm = _normalize_person_name(raw_line)
        if len(norm) >= 3 and norm not in _NON_SPEAKER_LABELS:
            self.management_names.add(norm)
            parts = [p for p in norm.split() if len(p) >= 3]
            if parts:
                self.management_surnames.add(parts[-1])

    def register_moderator(self, raw_line: str) -> None:
        norm = _normalize_person_name(raw_line)
        if len(norm) >= 3:
            self.moderator_names.add(norm)

    def register_analyst(self, raw_line: str) -> None:
        norm = _normalize_person_name(raw_line)
        if len(norm) >= 3:
            self.analyst_names.add(norm)


def extract_concall_participant_roster(pages: list[tuple[int, str]]) -> ConcallRoster:
    """
    Extract Page-1 / preamble Management, Moderator, and Analyst rosters before dialogue starts.

    Handles both block-header rosters (`Management Participants:` followed by bulleted/indented
    lines) and inline `Name - CEO & MD` lines on pages 1-2.
    """
    roster = ConcallRoster()
    mode: Literal["none", "mgmt", "mod", "analyst"] = "none"

    for page_no, page_text in pages[:2]:
        _ = page_no
        for raw_ln in page_text.splitlines():
            ln = raw_ln.strip().lstrip("•*-–— ").strip()
            if not ln:
                continue
            # Stop roster scanning once actual dialogue turns begin (e.g., `Moderator: Ladies and gentlemen...`)
            m_turn = _SPEAKER_TURN_RE.match(ln)
            if m_turn and len(m_turn.group(2).split()) >= 6:
                lbl_low = m_turn.group(1).strip().lower()
                if lbl_low not in ("management", "moderator", "participants", "company representatives"):
                    return roster

            if _MGMT_ROSTER_HEADER_RE.match(ln):
                mode = "mgmt"
                continue
            if _MOD_ROSTER_HEADER_RE.match(ln):
                mode = "mod"
                continue
            if _ANALYST_ROSTER_HEADER_RE.match(ln):
                mode = "analyst"
                continue

            # Inline `Management: Name1 (CEO), Name2 (CFO)` on one line
            if ln.lower().startswith(("management:", "management participants:", "company representatives:")):
                rhs = ln.split(":", 1)[1]
                for part in re.split(r"[;|]", rhs):
                    if part.strip():
                        roster.register_management(part.strip())
                mode = "mgmt"
                continue

            if mode == "mgmt":
                roster.register_management(ln)
            elif mode == "mod":
                roster.register_moderator(ln)
            elif mode == "analyst":
                roster.register_analyst(ln)
            elif re.search(r"[-–—,:]", ln) and _MGMT_TITLE_RE.search(ln) and len(ln) <= 110:
                roster.register_management(ln)

    return roster


def classify_concall_speaker_role(
    speaker_label: str,
    *,
    roster: ConcallRoster,
    in_qa_section: bool,
    utterance: str = "",
) -> Literal["management", "analyst", "moderator"]:
    """Deterministically classify a concall speaker turn as `management`, `analyst`, or `moderator`."""
    clean_lbl = speaker_label.strip()
    norm = _normalize_person_name(clean_lbl)
    tokens = [t for t in norm.split() if len(t) >= 3]
    surname = tokens[-1] if tokens else ""

    if _MODERATOR_NAME_RE.search(clean_lbl) or norm in roster.moderator_names:
        return "moderator"
    if (
        norm in roster.management_names
        or (surname and surname in roster.management_surnames and norm not in roster.analyst_names)
        or _MGMT_TITLE_RE.search(clean_lbl)
    ):
        return "management"
    if norm in roster.analyst_names or _ANALYST_FIRM_RE.search(clean_lbl):
        return "analyst"
    if not in_qa_section:
        # Non-moderator speakers during opening/prepared remarks are company management
        return "management"
    # In Q&A, an unidentified non-management speaker is an analyst
    return "analyst"


def parse_concall_transcript_pages(
    pages: list[tuple[int, str]],
) -> tuple[ConcallRoster, list[RawSectionBlock]]:
    """
    Run the Concall Dialogue State-Machine Pre-Parser across `(page_no, page_text)` tuples.

    Returns `(roster, section_blocks)` where each dialogue turn / speaker block carries:
    - `canonical_tag`: `'prepared_remarks'` or `'analyst_qa'`
    - `speaker`: exact speaker name
    - `speaker_role`: `'management' | 'analyst' | 'moderator'`
    - `page_start` / `page_end`: exact PDF page citations
    - `text`: verbatim transcript text (never altered, keeping `QuotedFigure` spans exact)
    """
    roster = extract_concall_participant_roster(pages)
    in_qa = False
    blocks: list[RawSectionBlock] = []

    curr_speaker: str | None = None
    curr_role: Literal["management", "analyst", "moderator"] | None = None
    curr_section_tag: Literal["prepared_remarks", "analyst_qa"] = "prepared_remarks"
    curr_lines: list[str] = []
    curr_p_start: int | None = None
    curr_p_end: int | None = None
    dialogue_started = False

    def _flush_turn() -> None:
        nonlocal curr_speaker, curr_role, curr_lines, curr_p_start, curr_p_end
        body = "\n".join(curr_lines).strip()
        if curr_speaker and body:
            sec_title = (
                "Analyst Q&A" if curr_section_tag == "analyst_qa" else "Prepared Remarks"
            )
            role = curr_role or classify_concall_speaker_role(
                curr_speaker,
                roster=roster,
                in_qa_section=(curr_section_tag == "analyst_qa"),
                utterance=body,
            )
            blocks.append(
                RawSectionBlock(
                    title=sec_title,
                    text=body,
                    canonical_tag=curr_section_tag,
                    speaker=curr_speaker,
                    speaker_role=role,
                    page_start=curr_p_start,
                    page_end=curr_p_end,
                    locator=f"p. {curr_p_start}" if curr_p_start == curr_p_end else f"pp. {curr_p_start}-{curr_p_end}",
                )
            )
        curr_speaker = None
        curr_role = None
        curr_lines = []
        curr_p_start = None
        curr_p_end = None

    for page_no, page_text in pages:
        for raw_ln in page_text.splitlines():
            stripped = raw_ln.strip()
            if not stripped:
                continue

            # Detect Q&A boundary cue either standalone or inside a Moderator line
            qa_triggered = bool(_QA_TRANSITION_RE.search(stripped))

            m_turn = _SPEAKER_TURN_RE.match(stripped)
            is_valid_turn = False
            if m_turn:
                cand_speaker = m_turn.group(1).strip()
                cand_low = cand_speaker.lower()
                # Guard against metadata headers like `Date: Oct 18, 2026` on Page 1
                if (
                    cand_low not in _NON_SPEAKER_LABELS
                    and len(cand_speaker.split()) <= 8
                    and not cand_low.startswith(("http", "note ", "table ", "fy", "q1", "q2", "q3", "q4"))
                ):
                    # Before dialogue starts, require non-empty spoken text (>= 2 words) so
                    # Page-1 roster headers like `Moderator:` are never mistaken for dialogue turns.
                    spoken_rhs = m_turn.group(2).strip()
                    if dialogue_started or (
                        len(spoken_rhs.split()) >= 2
                        and (
                            _MODERATOR_NAME_RE.search(cand_speaker)
                            or _normalize_person_name(cand_speaker) in roster.management_names
                            or len(spoken_rhs.split()) >= 4
                        )
                    ):
                        is_valid_turn = True

            if is_valid_turn and m_turn is not None:
                _flush_turn()
                dialogue_started = True
                if qa_triggered:
                    in_qa = True
                curr_section_tag = "analyst_qa" if in_qa else "prepared_remarks"
                curr_speaker = m_turn.group(1).strip()
                spoken = m_turn.group(2).strip()
                curr_role = classify_concall_speaker_role(
                    curr_speaker,
                    roster=roster,
                    in_qa_section=in_qa,
                    utterance=spoken,
                )
                curr_lines = [f"{curr_speaker}: {spoken}" if spoken else f"{curr_speaker}:"]
                curr_p_start = page_no
                curr_p_end = page_no
            else:
                if qa_triggered and not in_qa:
                    _flush_turn()
                    in_qa = True
                    curr_section_tag = "analyst_qa"
                if dialogue_started and curr_speaker is not None:
                    curr_lines.append(stripped)
                    curr_p_end = page_no

    _flush_turn()

    # Fallback if an unstructured transcript had no `Speaker:` colons at all
    if not blocks:
        full_text = "\n\n".join(p_txt.strip() for _, p_txt in pages if p_txt.strip())
        if full_text:
            p_first = pages[0][0] if pages else 1
            p_last = pages[-1][0] if pages else 1
            blocks.append(
                RawSectionBlock(
                    title="Prepared Remarks",
                    text=full_text,
                    canonical_tag="prepared_remarks",
                    speaker_role="management",
                    page_start=p_first,
                    page_end=p_last,
                    locator=f"pp. {p_first}-{p_last}",
                )
            )

    return roster, blocks


# =====================================================================
# 3. ANNUAL REPORT TOC & TABLE-INTACT PARSER (DOCLING + PYPDF FALLBACK)
# =====================================================================

_AR_HEADING_RE = re.compile(
    r"^\s*(?:"
    r"#{1,3}\s+(.+)|"
    r"(?:Note\s+\d+[A-Z]?\s*[:.\-–—]\s*.+)|"
    r"(?:Annexure\s+[A-Z0-9]+\s+to\s+the\s+Independent\s+Auditor.+)|"
    r"(?:Independent\s+Auditor['’]?s?\s+Report)|"
    r"(?:Management\s+Discussion\s+(?:and|&)\s+Analysis)|"
    r"(?:Board['’]?s?\s+Report|Directors['’]?\s+Report)|"
    r"(?:Related\s+Party\s+Disclosures?)|"
    r"(?:Contingent\s+Liabilities\s*(?:and\s+Commitments)?)|"
    r"(?:Segment\s+Reporting|Operating\s+Segments)"
    r")\s*$",
    re.IGNORECASE,
)

# Multi-column PDF financial table row: label followed by >= 2 spaced numeric columns
_ALIGNED_NUMERIC_ROW_RE = re.compile(
    r"^\s*\S.*?(?:\s{2,}|\t)(?:[₹$]?\s*\(?[-+]?\d[\d,]*(?:\.\d+)?\)?%?)(?:\s{2,}|\t)"
    r"(?:[₹$]?\s*\(?[-+]?\d[\d,]*(?:\.\d+)?\)?%?|[-–—])"
)


def extract_tables_and_prose_from_page(page_text: str) -> tuple[str, list[str]]:
    """
    Separate Markdown pipe tables AND multi-column whitespace-aligned PDF financial tables
    from narrative prose on a single page without ever splitting a table mid-row.
    """
    lines = page_text.splitlines()
    prose_lines: list[str] = []
    tables: list[str] = []

    i = 0
    n = len(lines)
    while i < n:
        ln = lines[i]
        stripped = ln.strip()

        # Case 1: Markdown pipe table (`| Col A | Col B |`)
        if stripped.startswith("|") and stripped.count("|") >= 2:
            tbl_buf = [stripped]
            i += 1
            while i < n and lines[i].strip().startswith("|") and lines[i].strip().count("|") >= 2:
                tbl_buf.append(lines[i].strip())
                i += 1
            if len(tbl_buf) >= 2:
                tables.append("\n".join(tbl_buf))
            else:
                prose_lines.extend(tbl_buf)
            continue

        # Case 2: Multi-column whitespace-aligned financial table (>= 2 consecutive numeric rows)
        if _ALIGNED_NUMERIC_ROW_RE.match(ln):
            start_idx = i
            raw_rows: list[str] = []
            # Include an immediately preceding column-header line if spaced with >= 2 columns
            if prose_lines and len(re.split(r"\s{2,}|\t", prose_lines[-1].strip())) >= 3:
                header_candidate = prose_lines.pop()
                raw_rows.append(header_candidate)
            while i < n and (_ALIGNED_NUMERIC_ROW_RE.match(lines[i]) or (raw_rows and not lines[i].strip() and i + 1 < n and _ALIGNED_NUMERIC_ROW_RE.match(lines[i + 1]))):
                if lines[i].strip():
                    raw_rows.append(lines[i].strip())
                i += 1
            if len(raw_rows) >= 2 and (i - start_idx) >= 2:
                md_rows: list[str] = []
                for r_idx, r_txt in enumerate(raw_rows):
                    cols = [c.strip() for c in re.split(r"\s{2,}|\t", r_txt) if c.strip()]
                    md_rows.append("| " + " | ".join(cols) + " |")
                    if r_idx == 0:
                        md_rows.append("| " + " | ".join("---" for _ in cols) + " |")
                tables.append("\n".join(md_rows))
                continue
            prose_lines.extend(raw_rows)
            continue

        prose_lines.append(ln)
        i += 1

    return "\n".join(prose_lines).strip(), tables


def parse_annual_report_pages(
    pages: list[tuple[int, str]],
    *,
    default_title: str = "Annual Report",
    table_origin: Literal["pdf_text", "docling_table", "vlm_markdown", "html", "plain_text"] = "docling_table",
) -> list[RawSectionBlock]:
    """
    Segment Annual Report `(page_no, page_text)` pages into TOC-tagged `RawSectionBlock`s
    keeping single-page table chunks intact (`page_start == page_end`).
    """
    blocks: list[RawSectionBlock] = []
    curr_title = f"{default_title} — Overview"
    curr_tag: CanonicalSectionTag | None = classify_canonical_section_tag(curr_title)

    for page_no, page_text in pages:
        if not page_text or not page_text.strip():
            continue
        # Scan lines on this page so mid-page statutory headings open a fresh section block
        segments_on_page: list[tuple[str, CanonicalSectionTag | None, list[str]]] = []
        buf: list[str] = []

        for ln in page_text.splitlines():
            stripped = ln.strip()
            m_h = _AR_HEADING_RE.match(stripped)
            inferred_tag = classify_canonical_section_tag(stripped) if len(stripped) <= 95 else None
            is_heading = bool(m_h) or (
                inferred_tag is not None
                and len(stripped.split()) <= 12
                and not stripped.endswith(".")
                and not stripped.startswith("|")
            )
            if is_heading:
                if buf:
                    segments_on_page.append((curr_title, curr_tag, buf))
                    buf = []
                heading_clean = stripped.lstrip("#").strip()
                curr_title = heading_clean
                curr_tag = classify_canonical_section_tag(heading_clean) or inferred_tag
            else:
                buf.append(ln)

        if buf:
            segments_on_page.append((curr_title, curr_tag, buf))

        for sec_title, sec_tag, seg_lines in segments_on_page:
            seg_text = "\n".join(seg_lines).strip()
            if not seg_text:
                continue
            prose, page_tables = extract_tables_and_prose_from_page(seg_text)
            if not prose and not page_tables:
                continue
            blocks.append(
                RawSectionBlock(
                    title=sec_title,
                    text=prose,
                    tables=page_tables,
                    canonical_tag=sec_tag,
                    table_origin=table_origin,
                    summary=f"{sec_title} (p. {page_no})",
                    page_start=page_no,
                    page_end=page_no,
                    locator=f"p. {page_no}",
                )
            )

    return blocks


@functools.lru_cache(maxsize=1)
def _get_docling_converter() -> Any:
    from docling.document_converter import DocumentConverter  # type: ignore[import-not-found]

    return DocumentConverter()


def _render_grid_as_markdown_table(grid: list[list[Any]]) -> str:
    """Convert a geometric PDF table grid into a clean GFM pipe table."""
    clean_rows: list[list[str]] = []
    for row in grid:
        if not row:
            continue
        cells = [re.sub(r"\s+", " ", str(c or "")).strip().replace("|", "\\|") for c in row]
        if any(cells):
            clean_rows.append(cells)
    if len(clean_rows) < 2:
        return ""
    width = max(len(r) for r in clean_rows)
    if width < 2:
        return ""
    padded = [r + [""] * (width - len(r)) for r in clean_rows]
    lines = [
        "| " + " | ".join(padded[0]) + " |",
        "| " + " | ".join(["---"] * width) + " |",
    ]
    for r in padded[1:]:
        lines.append("| " + " | ".join(r) + " |")
    return "\n".join(lines)


def _extract_pdf_with_pdfplumber(file_path: Path) -> tuple[list[tuple[int, str]], int, int]:
    """
    Geometric middle-tier PDF extractor (`pdfplumber`) preserving Schedule III / CARO tables
    as GFM Markdown tables without duplicating table text in body prose ([MED-03]).

    Returns `(pages, total_pages, low_text_pages)`.
    """
    import pdfplumber  # type: ignore[import-not-found]

    pages: list[tuple[int, str]] = []
    low_text_pages = 0
    with pdfplumber.open(str(file_path)) as pdf:
        total_pages = len(pdf.pages)
        for idx, page in enumerate(pdf.pages, start=1):
            md_tables: list[str] = []
            table_bboxes: list[tuple[float, float, float, float]] = []
            try:
                for tbl in page.find_tables() or []:
                    md_t = _render_grid_as_markdown_table(tbl.extract() or [])
                    if md_t:
                        md_tables.append(md_t)
                        if getattr(tbl, "bbox", None):
                            table_bboxes.append(tuple(float(v) for v in tbl.bbox))
            except Exception as exc:  # noqa: BLE001 - single-page table extraction never aborts PDF
                logger.debug(
                    "pdfplumber table extraction skipped on page %d of %s: %s",
                    idx,
                    file_path.name,
                    exc,
                )

            if table_bboxes:
                def _outside_tables(obj: dict[str, Any], _bboxes: list[tuple[float, float, float, float]] = table_bboxes) -> bool:
                    x0 = obj.get("x0")
                    top = obj.get("top")
                    x1 = obj.get("x1")
                    bottom = obj.get("bottom")
                    if x0 is None or top is None or x1 is None or bottom is None:
                        return True
                    cx = (float(x0) + float(x1)) / 2.0
                    cy = (float(top) + float(bottom)) / 2.0
                    return not any(bx0 <= cx <= bx1 and btop <= cy <= bbot for bx0, btop, bx1, bbot in _bboxes)

                base_txt = (page.filter(_outside_tables).extract_text(layout=False) or "").strip()
            else:
                base_txt = (page.extract_text(layout=False) or "").strip()

            combined = base_txt
            if md_tables:
                combined = (base_txt + "\n\n" + "\n\n".join(md_tables)).strip()
            if len(re.sub(r"\s+", "", combined)) < 40:
                low_text_pages += 1
            if combined:
                pages.append((idx, combined))
    return pages, total_pages, low_text_pages


def extract_pages_from_file(
    file_path: Path,
    *,
    prefer_docling: bool = True,
) -> tuple[list[tuple[int, str]], Literal["pdf_text", "docling_table", "plain_text"]]:
    """
    Extract 1-based `(page_no, page_text)` tuples from `.pdf`, `.md`, or `.txt`.

    Extraction hierarchy on PDFs ([MED-03]):
    1. Docling (`DocumentConverter`) when installed and `prefer_docling=True`.
    2. Geometric table-preserving `pdfplumber` when installed (converts Schedule III /
       CARO tables into Markdown pipe tables).
    3. `pypdf.PdfReader` fallback with scanned/image-only PDF detection warnings.
    """
    ext = file_path.suffix.lower()
    if ext in (".md", ".txt"):
        raw = file_path.read_text(encoding="utf-8", errors="replace")
        page_marker_re = re.compile(
            r"(?:<!--\s*page:\s*(\d+)\s*-->|^===\s*Page\s+(\d+)\s*===$|\f)",
            re.IGNORECASE | re.MULTILINE,
        )
        markers = list(page_marker_re.finditer(raw))
        if not markers:
            return [(1, raw)], "plain_text"
        pages: list[tuple[int, str]] = []
        pos = 0
        curr_pg = 1
        for m in markers:
            chunk = raw[pos : m.start()].strip()
            if chunk:
                pages.append((curr_pg, chunk))
            explicit_pg = m.group(1) or m.group(2)
            curr_pg = int(explicit_pg) if explicit_pg else (curr_pg + 1)
            pos = m.end()
        tail = raw[pos:].strip()
        if tail:
            pages.append((curr_pg, tail))
        return pages or [(1, raw)], "plain_text"

    if ext == ".pdf":
        if prefer_docling and importlib.util.find_spec("docling") is not None:
            try:
                converter = _get_docling_converter()
                conv_res = converter.convert(str(file_path))
                pb_marker = "<!-- fa_rag_page_break -->"
                md_export = conv_res.document.export_to_markdown(
                    page_break_placeholder=pb_marker
                )
                if md_export and md_export.strip():
                    docling_pages = [
                        (pg_idx, pg_txt.strip())
                        for pg_idx, pg_txt in enumerate(md_export.split(pb_marker), start=1)
                        if pg_txt.strip()
                    ]
                    if docling_pages:
                        return docling_pages, "docling_table"
            except Exception as exc:  # noqa: BLE001 - graceful fallback to geometric/pypdf
                logger.debug("Docling PDF conversion fallback: %s", exc)

        if importlib.util.find_spec("pdfplumber") is not None:
            try:
                plumber_pages, total_p, low_p = _extract_pdf_with_pdfplumber(file_path)
                if total_p >= 3 and (low_p / total_p) >= 0.80:
                    logger.warning(
                        "Scanned/image-only PDF detected (%s: %d/%d pages have <40 chars); "
                        "install docling/OCR or VLM transcription before indexing.",
                        file_path.name,
                        low_p,
                        total_p,
                    )
                if plumber_pages:
                    return plumber_pages, "pdf_text"
            except Exception as exc:  # noqa: BLE001 - graceful fallback to pypdf
                logger.debug("pdfplumber extraction fallback to pypdf: %s", exc)

        reader = PdfReader(str(file_path))
        pdf_pages: list[tuple[int, str]] = []
        total_pages = len(reader.pages)
        low_text_pages = 0
        for idx, page in enumerate(reader.pages, start=1):
            txt = page.extract_text() or ""
            if len(re.sub(r"\s+", "", txt)) < 40:
                low_text_pages += 1
            if txt.strip():
                pdf_pages.append((idx, txt))
        if total_pages >= 3 and (low_text_pages / total_pages) >= 0.80:
            logger.warning(
                "Scanned/image-only PDF detected (%s: %d/%d pages have <40 chars); "
                "table/text recall will be degraded without OCR/VLM transcription.",
                file_path.name,
                low_text_pages,
                total_pages,
            )
        return pdf_pages, "pdf_text"

    raise ValueError(f"Unsupported filing extension: {file_path.suffix}")


# =====================================================================
# 4. END-TO-END FILING DOCUMENT BUNDLE BUILDER
# =====================================================================

_PERIOD_TOKEN_RE = re.compile(r"\b(Q[1-4]FY\d{2}|H[12]FY\d{2}|FY\d{2})\b", re.IGNORECASE)


def _infer_filing_metadata(
    file_path: Path,
    *,
    known_company_ids: set[str],
    company_id: str | None = None,
    doc_type: Literal["annual_report", "concall"] | None = None,
    period: str | None = None,
    published_on: date | None = None,
) -> tuple[str, Literal["annual_report", "concall"], str, str | None, str | None, date, str | None]:
    """
    Resolve `(company_id, doc_type, period, fiscal_year, fiscal_quarter, published_on, url)`
    from explicit args, an optional `<file>.meta.json` sidecar, parent directory, or filename.
    """
    sidecar = file_path.with_suffix(file_path.suffix + ".meta.json")
    alt_sidecar = file_path.with_suffix(".meta.json")
    meta: dict[str, str] = {}
    for sc in (sidecar, alt_sidecar):
        if sc.exists():
            meta = json.loads(sc.read_text(encoding="utf-8"))
            break

    symbol_to_cid: dict[str, str] = {}
    try:
        cat = load_seed_catalog()
        for c in cat.companies:
            symbol_to_cid[c.nse_symbol.upper()] = c.company_id.upper()
        for hist in cat.identifier_history:
            if hist.id_type == "nse_symbol":
                symbol_to_cid.setdefault(hist.id_value.upper(), hist.company_id.upper())
    except Exception as exc:  # noqa: BLE001 - allow unit tests without seed file
        logger.debug("Skipping seed symbol crosswalk lookup: %s", exc)

    cid = (company_id or meta.get("company_id") or "").strip().upper()
    if cid in symbol_to_cid:
        cid = symbol_to_cid[cid]
    if not cid:
        parent_name = file_path.parent.name.upper()
        if parent_name in known_company_ids:
            cid = parent_name
        elif parent_name in symbol_to_cid:
            cid = symbol_to_cid[parent_name]
        else:
            stem_tok = re.split(r"[_\-\s]", file_path.stem.upper())[0]
            if stem_tok in known_company_ids:
                cid = stem_tok
            elif stem_tok in symbol_to_cid:
                cid = symbol_to_cid[stem_tok]
    if not cid:
        raise ValueError(f"Could not infer company_id for filing {file_path}")

    raw_dtype = (doc_type or meta.get("doc_type") or "").strip().lower()
    if raw_dtype in ("annual_report", "concall"):
        resolved_dtype: Literal["annual_report", "concall"] = raw_dtype  # type: ignore[assignment]
    else:
        low_name = file_path.name.lower()
        resolved_dtype = (
            "concall"
            if any(k in low_name for k in ("concall", "transcript", "earnings_call", "q1", "q2", "q3", "q4"))
            else "annual_report"
        )

    per = (period or meta.get("period") or "").strip().upper()
    if not per:
        m_p = _PERIOD_TOKEN_RE.search(file_path.name)
        per = m_p.group(1).upper() if m_p else "FY26"

    fiscal_quarter: str | None = per if per.startswith("Q") else None
    fiscal_year: str | None = f"FY{per[-2:]}" if "FY" in per else None

    if published_on is not None:
        pub_dt = published_on
    elif meta.get("broadcast_timestamp"):
        fallback_dt = parse_nse_broadcast_date(meta.get("published_on") or meta["broadcast_timestamp"])
        pub_dt, _ = compute_effective_pit_date(meta["broadcast_timestamp"], fallback_dt)
    elif meta.get("published_on"):
        pub_dt = date.fromisoformat(meta["published_on"][:10])
    else:
        # Conservative post-period PIT default when no sidecar date is supplied
        fy_num = 2000 + int(fiscal_year[-2:]) if fiscal_year else 2026
        pub_dt = date(fy_num, 6, 30) if resolved_dtype == "annual_report" else date(fy_num, 2, 15)

    return cid, resolved_dtype, per, fiscal_year, fiscal_quarter, pub_dt, meta.get("source_url")


def ingest_filing_file(
    file_path: Path,
    *,
    company_id: str | None = None,
    doc_type: Literal["annual_report", "concall"] | None = None,
    period: str | None = None,
    published_on: date | None = None,
    source_name: Literal["nse", "bse", "company_ir"] = "nse",
    prefer_docling: bool = True,
    include_situating_context: bool = True,
    known_company_ids: set[str] | None = None,
    content_hash: str | None = None,
) -> tuple[DocumentRecord, list[SectionRecord], list[ChunkRecord]]:
    """
    Ingest a single Annual Report or Earnings Concall file into a validated
    `(DocumentRecord, SectionRecord[], ChunkRecord[])` bundle under `collection='filings'`.
    """
    known_ids = known_company_ids or {c.company_id for c in load_seed_catalog().companies}
    cid, dtype, per, fy, fq, pub_dt, url = _infer_filing_metadata(
        file_path,
        known_company_ids=known_ids,
        company_id=company_id,
        doc_type=doc_type,
        period=period,
        published_on=published_on,
    )

    pages, raw_origin = extract_pages_from_file(file_path, prefer_docling=prefer_docling)
    resolved_hash = content_hash or compute_filing_content_hash(file_path)
    doc_id = f"filing:{dtype}:{cid}:{per}:{resolved_hash[:8]}"
    title_label = (
        f"{cid} {per} Earnings Concall Transcript"
        if dtype == "concall"
        else f"{cid} {per} Annual Report"
    )

    doc = DocumentRecord(
        doc_id=doc_id,
        company_id=cid,
        source_name=source_name,
        doc_type=dtype,
        title=title_label,
        period=per,
        url=url,
        published_on=pub_dt,
        hash=resolved_hash,
    )

    text_origin: Literal["pdf_text", "docling_table", "vlm_markdown", "html", "plain_text"] = (
        "plain_text" if raw_origin == "plain_text" else "pdf_text"
    )
    # Only true Docling parser output receives `docling_table` trust; pypdf whitespace-split
    # fallback tables remain `pdf_text` so downstream verifiers do not over-trust regex columns.
    table_origin: Literal["pdf_text", "docling_table", "vlm_markdown", "html", "plain_text"] = (
        "docling_table"
        if raw_origin == "docling_table"
        else ("pdf_text" if raw_origin == "pdf_text" else "plain_text")
    )

    if dtype == "concall":
        _, blocks = parse_concall_transcript_pages(pages)
    else:
        blocks = parse_annual_report_pages(
            pages, default_title=title_label, table_origin=table_origin
        )

    sections, chunks = build_parent_child_chunks(
        doc,
        blocks,
        collection="filings",
        text_origin=text_origin,
        fiscal_year=fy,
        fiscal_quarter=fq,
        include_situating_context=include_situating_context,
    )

    # For scanned/image-only PDFs (>=80% pages without extractable text), emit 1-page
    # `visual` chunks so multimodal page-image embedding (EmbeddingGemma 2) indexes every page.
    if file_path.suffix.lower() == ".pdf" and settings.embed_page_images:
        try:
            reader = PdfReader(str(file_path))
            total_pdf_pages = len(reader.pages)
        except Exception:  # noqa: BLE001
            total_pdf_pages = 0
        covered_pages = {p_no for p_no, txt in pages if len(re.sub(r"\s+", "", txt)) >= 40}
        if total_pdf_pages >= 3 and (len(covered_pages) / total_pdf_pages) <= 0.20:
            next_seq = max((c.chunk_seq for c in chunks), default=0) + 1
            for pg_no in range(1, total_pdf_pages + 1):
                if pg_no in covered_pages:
                    continue
                chunks.append(
                    ChunkRecord(
                        chunk_id=f"{doc_id}:visual:{pg_no}:{hashlib.sha256(f'{doc_id}:p{pg_no}'.encode()).hexdigest()[:16]}",
                        doc_id=doc_id,
                        collection="filings",
                        source_name=source_name,
                        chunk_type="visual",
                        parent_id=None,
                        chunk_seq=next_seq,
                        company_id=cid,
                        published_on=pub_dt,
                        fiscal_year=fy,
                        fiscal_quarter=fq,
                        doc_type=dtype,
                        section="Scanned Pages (Visual Index)",
                        page_start=pg_no,
                        page_end=pg_no,
                        locator=f"p.{pg_no}",
                        breadcrumb=f"{title_label} > Scanned Page {pg_no}",
                        context=None,
                        text_origin="pdf_text",
                        text=f"{title_label} — Scanned Page {pg_no} (indexed via multimodal page_image embedding)",
                    )
                )
                next_seq += 1

    return doc, sections, chunks


def render_pdf_page_png(file_path: Path, page_number: int, *, dpi: int = 150) -> bytes | None:
    """Rasterize one 1-based PDF page to PNG bytes via PyMuPDF (`uv sync --extra pdf`).

    Returns `None` (logged at debug/warning) when PyMuPDF is unavailable, the
    page is out of range, or rendering fails — page-image embedding is a
    best-effort enhancement over the text embeddings, never a hard dependency.
    """
    if importlib.util.find_spec("pymupdf") is None and importlib.util.find_spec("fitz") is None:
        logger.debug("PyMuPDF not installed; skipping page-image render for %s", file_path.name)
        return None
    try:
        try:
            import pymupdf as fitz  # PyMuPDF (optional `pdf` extra)
        except ImportError:
            import fitz  # type: ignore[no-redef]

        with fitz.open(file_path) as pdf:
            if not 1 <= page_number <= len(pdf):
                logger.warning(
                    "Page %s out of range for %s (%s pages)", page_number, file_path.name, len(pdf)
                )
                return None
            pixmap = pdf.load_page(page_number - 1).get_pixmap(dpi=dpi)
            return pixmap.tobytes("png")
    except Exception as exc:  # noqa: BLE001 - isolate corrupt/encrypted PDFs
        logger.warning("Failed to render page %s of %s: %s", page_number, file_path.name, exc)
        return None


def find_filing_path_by_hash(filings_dir: Path, content_hash: str) -> Path | None:
    """Locate the local PDF whose SHA-256 fingerprint matches a persisted `documents.hash`."""
    if not filings_dir.exists() or not content_hash:
        return None
    for path in sorted(filings_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() == ".pdf" and not path.name.endswith(".meta.json"):
            try:
                if compute_filing_content_hash(path) == content_hash:
                    return path
            except OSError:
                continue
    return None


async def embed_filing_page_images(
    file_path: Path,
    chunks: list[ChunkRecord],
    *,
    embeddings: Any = None,
) -> int:
    """Render & embed 1-page images for single-page `visual`/`table` chunks (`modality='page_image'`).

    One vector is computed per unique page (local EmbeddingGemma 2 `440m` vision
    encoder) and upserted for every targeted chunk on that page. Failures are
    isolated per page so a missing renderer/server never blocks text ingestion.
    Returns the number of `page_image` rows written.
    """
    if not settings.embed_page_images or file_path.suffix.lower() != ".pdf":
        return 0
    targets = [
        ch
        for ch in chunks
        if ch.chunk_type in ("visual", "table")
        and ch.page_start is not None
        and ch.page_start == ch.page_end
    ]
    if not targets:
        return 0
    from fa_rag.ingestion.embedder import embed_page_image, upsert_page_image_embedding
    from fa_rag.llm import build_embeddings

    active_embeddings = embeddings or build_embeddings()
    pages: dict[int, list[ChunkRecord]] = {}
    for ch in targets:
        assert ch.page_start is not None  # narrowed by the filter above
        pages.setdefault(ch.page_start, []).append(ch)

    written = 0
    for page_number, page_chunks in sorted(pages.items()):
        png = render_pdf_page_png(file_path, page_number)
        if png is None:
            continue
        try:
            vector = await embed_page_image(active_embeddings, png)
        except Exception as exc:  # noqa: BLE001 - page images are best-effort
            logger.warning("Page-image embedding failed for %s p.%s: %s", file_path.name, page_number, exc)
            continue
        for ch in page_chunks:
            await upsert_page_image_embedding(ch.chunk_id, vector)
            written += 1
    return written


def compute_filing_content_hash(file_path: Path) -> str:
    """Compute the 24-char SHA-256 content hash used as `documents.hash` via streaming I/O."""
    with file_path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()[:24]


def ingest_filings_directory(
    filings_dir: Path,
    *,
    prefer_docling: bool = True,
    include_situating_context: bool = True,
    skip_hashes: set[str] | None = None,
    known_company_ids: set[str] | None = None,
) -> list[tuple[DocumentRecord, list[SectionRecord], list[ChunkRecord]]]:
    """Scan `data/filings/` recursively and parse all Annual Reports & Concalls, skipping known hashes."""
    if not filings_dir.exists():
        return []
    known_ids = known_company_ids or {c.company_id for c in load_seed_catalog().companies}
    bundles: list[tuple[DocumentRecord, list[SectionRecord], list[ChunkRecord]]] = []
    for path in sorted(filings_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_FILING_EXTENSIONS:
            continue
        if path.name.endswith(".meta.json"):
            continue
        file_hash = compute_filing_content_hash(path)
        if skip_hashes and file_hash in skip_hashes:
            continue
        try:
            bundles.append(
                ingest_filing_file(
                    path,
                    prefer_docling=prefer_docling,
                    include_situating_context=include_situating_context,
                    known_company_ids=known_ids,
                    content_hash=file_hash,
                )
            )
        except Exception as exc:  # noqa: BLE001 - isolate corrupt/encrypted PDFs
            logger.warning("Skipping unreadable filing %s: %s", path.name, exc)
    return bundles
