"""
Polite scraper & HTML-to-Markdown parser for Zerodha Varsity Fundamental Analysis.

DOM structure (Zerodha Varsity `varsity2` WordPress theme):
- Module index page (`https://zerodha.com/varsity/module/fundamental-analysis/`):
  - Site chrome sits in `<header id="header">` (which contains a navbar link to
    Varsity Junior at `/varsity/chapter/episode-1-ideas-by-the-lake/` that MUST NOT
    be mistaken for a Fundamental Analysis chapter!) and `<footer id="footer">`.
  - Module body sits inside `<section class="single-module">`:
    - `<span class="module-number">3</span>`
    - `<header><h1 class="title">Fundamental Analysis</h1></header>`
    - `.module-opts a[href$='.pdf']` (official Varsity module PDF link)
    - `<section class="chapter-list"><ul class="noul"><li class="item">` containing:
      - `<h3 class="title"><a class="inv" href="https://zerodha.com/varsity/chapter/...">1. Title</a></h3>`
      - `<div class="excerpt"><p>...</p></div>`
- Chapter pages (`https://zerodha.com/varsity/chapter/<slug>/`):
  - Wrap the chapter title inside `<header><h1 class="title">...</h1></header>` inside
    the content column, so only the global site `<header id="header">` (not inner
    semantic `<header>` elements) should be stripped before extracting `<h1>`.

Design invariants (v2.6):
- Rate-limited HTTP crawling (`delay_seconds`, explicit `User-Agent`) for
  personal/educational POC use only.
- Strips comments, global header/nav, forms, and scripts so reader-comment noise never
  pollutes `chunks.text`.
- Converts HTML `<table>` elements into GitHub-flavored Markdown tables emitted as
  intact `chunk_type='table'` records (and skips nested table tags when walking
  prose elements so table cell text isn't duplicated inside narrative paragraphs).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
from datetime import date
from pathlib import Path
from urllib.parse import urljoin, urlparse

import httpx
from bs4 import BeautifulSoup, Tag
from pydantic import BaseModel, Field

from fa_rag.config import settings
from fa_rag.ingestion.chunking import (
    ChunkRecord,
    DocumentRecord,
    RawSectionBlock,
    SectionRecord,
    build_parent_child_chunks,
)

USER_AGENT = "FA-RAG-Educational-POC/0.1 (single-user personal learning; polite crawler)"
_WS_RE = re.compile(r"\s+")
_CHAPTER_PREFIX_RE = re.compile(r"^\s*(\d+)\.\s*(.+)$")


class VarsityChapterLink(BaseModel):
    """Structured metadata for one chapter discovered on a Varsity module index page."""

    chapter_no: int
    title: str
    url: str
    excerpt: str | None = None


class VarsityModuleIndex(BaseModel):
    """Parsed metadata + ordered chapter list from a Zerodha Varsity module page."""

    module_number: int | None = None
    module_title: str
    module_url: str
    pdf_url: str | None = None
    chapters: list[VarsityChapterLink] = Field(default_factory=list)


def _normalize_url(href: str, base_url: str) -> str:
    """
    Resolve a possibly relative Varsity URL, strip `#fragment`, and normalize trailing `/`.

    Example:
        >>> _normalize_url("/varsity/chapter/intro#comments", "https://zerodha.com/varsity/")
        'https://zerodha.com/varsity/chapter/intro/'
    """
    return urljoin(base_url, href.split("#")[0].rstrip("/") + "/")


def html_table_to_markdown(table: Tag) -> str:
    """
    Convert an HTML `<table>` into GitHub-flavored Markdown, padding ragged rows so
    every row aligns cleanly with the header column count.

    Example:
        >>> soup = BeautifulSoup("<table><tr><th>Ratio</th><th>Value</th></tr>"
        ...                      "<tr><td>ROE</td><td>18%</td></tr></table>", "lxml")
        >>> html_table_to_markdown(soup.find("table"))
        '| Ratio | Value |\\n| --- | --- |\\n| ROE | 18% |'
    """
    rows: list[list[str]] = []
    for tr in table.find_all("tr"):
        # Escape literal pipes inside cells so they never split Markdown columns.
        cells = [
            _WS_RE.sub(" ", cell.get_text(" ", strip=True)).replace("|", "\\|")
            for cell in tr.find_all(["th", "td"])
        ]
        if any(cells):
            rows.append(cells)
    if not rows:
        return ""
    # Pad ragged rows (e.g. from colspan or missing <td>) to match the widest row.
    col_count = max(len(r) for r in rows)
    padded = [r + [""] * (col_count - len(r)) for r in rows]
    header = "| " + " | ".join(padded[0]) + " |"
    sep = "| " + " | ".join(["---"] * col_count) + " |"
    body = ["| " + " | ".join(r) + " |" for r in padded[1:]]
    return "\n".join([header, sep, *body])


def parse_varsity_module_html(module_html: str, base_url: str) -> VarsityModuleIndex:
    """
    Parse the Zerodha Varsity module index page (`section.single-module` +
    `section.chapter-list`) into a `VarsityModuleIndex` containing module metadata,
    official PDF download URL, and ordered `VarsityChapterLink` records.

    Crucially, chapter discovery is scoped to `section.chapter-list` (never global
    `<header id="header">` / `<nav>`), which prevents unrelated links like Varsity
    Junior (`/varsity/chapter/episode-1-ideas-by-the-lake/`) from leaking into the
    Fundamental Analysis chapter list.

    Example:
        >>> # mod_url = "https://zerodha.com/varsity/module/fundamental-analysis/"
        >>> # len(parse_varsity_module_html(html, mod_url).chapters)
    """
    soup = BeautifulSoup(module_html, "lxml")

    module_root = soup.select_one("section.single-module") or soup

    # Module number (`<span class="module-number">3</span>`) and title (`<h1 class="title">`)
    mod_num_el = module_root.select_one(".module-number")
    module_number: int | None = None
    if mod_num_el:
        digits = re.search(r"\d+", mod_num_el.get_text(strip=True))
        if digits:
            module_number = int(digits.group(0))

    mod_title_el = module_root.select_one("header h1.title, h1.title, h1")
    module_title = (
        _WS_RE.sub(" ", mod_title_el.get_text(" ", strip=True))
        if mod_title_el
        else "Fundamental Analysis"
    )

    # Official module PDF link inside `.module-opts` (if present)
    pdf_el = module_root.select_one(".module-opts a[href$='.pdf'], .module-opts a[href*='.pdf']")
    pdf_url = urljoin(base_url, str(pdf_el["href"])) if pdf_el and pdf_el.get("href") else None

    chapters: list[VarsityChapterLink] = []
    seen_urls: set[str] = set()

    # Primary path: exact Varsity2 theme DOM (`section.chapter-list ul.noul li.item`)
    list_items = module_root.select("section.chapter-list li.item")
    if list_items:
        for fallback_idx, item in enumerate(list_items, start=1):
            anchor = item.select_one("h3.title a[href*='/varsity/chapter/'], a[href*='/varsity/chapter/']")
            if not anchor or not anchor.get("href"):
                continue
            full_url = _normalize_url(str(anchor["href"]), base_url)
            if full_url in seen_urls:
                continue
            seen_urls.add(full_url)

            raw_label = _WS_RE.sub(" ", anchor.get_text(" ", strip=True))
            m = _CHAPTER_PREFIX_RE.match(raw_label)
            if m:
                ch_no = int(m.group(1))
                ch_title = m.group(2).strip()
            else:
                ch_no = fallback_idx
                ch_title = raw_label or f"Chapter {fallback_idx}"

            excerpt_el = item.select_one("div.excerpt")
            excerpt: str | None = None
            if excerpt_el:
                cleaned_excerpt = _WS_RE.sub(" ", excerpt_el.get_text(" ", strip=True)).strip()
                excerpt = cleaned_excerpt or None

            chapters.append(
                VarsityChapterLink(
                    chapter_no=ch_no,
                    title=ch_title,
                    url=full_url,
                    excerpt=excerpt,
                )
            )
    else:
        # Fallback for simplified/legacy HTML: strip site header/nav/footer from existing `soup`
        # so navbar links (such as Varsity Junior) can never pollute the chapter list.
        for sel in ("header#header", "nav", "footer", "#footer"):
            for node in soup.select(sel):
                node.decompose()
        for anchor in soup.select("a[href*='/varsity/chapter/']"):
            href = anchor.get("href")
            if not href:
                continue
            full_url = _normalize_url(str(href), base_url)
            if full_url in seen_urls:
                continue
            seen_urls.add(full_url)
            raw_label = _WS_RE.sub(" ", anchor.get_text(" ", strip=True))
            m = _CHAPTER_PREFIX_RE.match(raw_label)
            ch_no = int(m.group(1)) if m else len(chapters) + 1
            ch_title = m.group(2).strip() if m else (raw_label or f"Chapter {ch_no}")
            chapters.append(VarsityChapterLink(chapter_no=ch_no, title=ch_title, url=full_url))

    return VarsityModuleIndex(
        module_number=module_number,
        module_title=module_title,
        module_url=base_url,
        pdf_url=pdf_url,
        chapters=chapters,
    )


def extract_varsity_chapter_urls(module_html: str, base_url: str) -> list[str]:
    """
    Extract deduplicated Fundamental Analysis chapter URLs in module order from the
    Varsity module index page (`section.chapter-list`), excluding site navbar/footer links.

    Example:
        >>> # mod_url = "https://zerodha.com/varsity/module/fundamental-analysis/"
        >>> # urls = extract_varsity_chapter_urls(html, mod_url)
    """
    return [ch.url for ch in parse_varsity_module_html(module_html, base_url).chapters]


def _select_first(root: BeautifulSoup | Tag, selectors: tuple[str, ...]) -> Tag | None:
    """
    Return the first element matching the highest-priority CSS selector in `selectors`.

    Unlike a single comma-separated `root.select_one("a, b")` call (which returns the
    earliest matching element in *document* order and can therefore pick an outer
    `<section class="single-chapter">` wrapper before its inner `div.post`), looping in
    priority order guarantees the most specific content container always wins.

    Example:
        >>> soup = BeautifulSoup("<section><div class='post'>Hi</div></section>", "lxml")
        >>> _select_first(soup, ("div.post", "section")).name
        'div'
    """
    for sel in selectors:
        found = root.select_one(sel)
        if found is not None:
            return found
    return None


def _module_slug_from_url(module_url: str) -> str:
    """
    Extract a stable module slug from a Varsity module URL (e.g. `sector-analysis`).

    Example:
        >>> _module_slug_from_url("https://zerodha.com/varsity/module/sector-analysis/")
        'sector-analysis'
    """
    parts = [p for p in urlparse(module_url).path.strip("/").split("/") if p]
    raw = parts[-1] if parts else "varsity-module"
    return re.sub(r"[^a-z0-9]+", "-", raw.lower()).strip("-") or "varsity-module"


def parse_varsity_chapter_html(
    html: str,
    url: str,
    chapter_no: int,
    published_on: date | None = None,
    fallback_title: str | None = None,
    module_slug: str = "fundamental-analysis",
) -> tuple[DocumentRecord, list[SectionRecord], list[ChunkRecord]]:
    """
    Clean a Zerodha Varsity chapter HTML page into a `DocumentRecord`, TOC
    `SectionRecord`s, and `ChunkRecord`s under `collection='concepts'`.

    Example:
        >>> # doc, sections, chunks = parse_varsity_chapter_html(
        >>> #     html, "https://zerodha.com/varsity/chapter/mindset/", chapter_no=1
        >>> # )
    """
    soup = BeautifulSoup(html, "lxml")

    # Strip global site chrome, mobile banners, scripts, chapter-nav links, and WordPress
    # reader comments (`section.comments`, `ol.comment-list`, `#respond`) BEFORE walking
    # content so reader Q&A comments never pollute Varsity canon.
    # Note: we decompose `header#header` (global navbar), NOT every inner `<header>` tag,
    # because `varsity2` wraps the chapter `<h1>` inside `<section class="single-chapter"><header>`.
    for sel in (
        "script",
        "style",
        "nav",
        "header#header",
        ".acop-mobile-banner",
        "footer",
        "#footer",
        "form",
        "section.comments",
        ".comments",
        ".comment-list",
        "#respond",
        ".comment-respond",
        "#comments",
        ".comments-area",
        ".chapter-nav-links",
        ".chapter-nav",
        ".module-opts",
    ):
        for node in soup.select(sel):
            node.decompose()

    title_el = _select_first(
        soup,
        (
            "section.single-chapter .title-wrap h1",
            "section.single-chapter h1.title",
            "section.single-chapter h1",
            "h1.chapter-title",
            "article h1",
            "h1.title",
            "h1",
        ),
    )
    raw_title = (
        _WS_RE.sub(" ", title_el.get_text(" ", strip=True))
        if title_el
        else (fallback_title or f"Varsity FA Chapter {chapter_no}")
    )
    # Strip any redundant leading "4. " numbering from the chapter heading if present
    prefix_match = _CHAPTER_PREFIX_RE.match(raw_title)
    title = prefix_match.group(2).strip() if prefix_match else raw_title

    # Scope strictly to the chapter body (`section.chapter-body div.post`) in priority order
    # so chapter-switcher dropdowns inside `section.single-chapter > header` are excluded.
    content_root = (
        _select_first(
            soup,
            (
                "section.chapter-body div.post",
                "section.chapter-body",
                "div.post",
                "article .entry-content",
                "article .post",
                "main article",
                "article",
            ),
        )
        or soup.body
        or soup
    )

    blocks: list[RawSectionBlock] = []
    current_title = "Introduction"
    current_paras: list[str] = []
    current_tables: list[str] = []

    def flush() -> None:
        nonlocal current_paras, current_tables
        text = "\n\n".join(p for p in current_paras if p).strip()
        if text or current_tables:
            blocks.append(
                RawSectionBlock(
                    title=current_title,
                    # Provide non-empty fallback text when a section contains only tables.
                    text=text or f"Table section: {current_title}",
                    tables=list(current_tables),
                )
            )
        current_paras = []
        current_tables = []

    for el in content_root.find_all(
        ["h2", "h3", "p", "ul", "ol", "table", "blockquote"], recursive=True
    ):
        # Skip <p>/<ul>/<ol> nested inside a <table>; `html_table_to_markdown` captures them.
        if el.name != "table" and el.find_parent("table") is not None:
            continue
        if el.name in ("h2", "h3"):
            heading = _WS_RE.sub(" ", el.get_text(" ", strip=True))
            if heading:
                flush()
                current_title = heading
        elif el.name == "table":
            md = html_table_to_markdown(el)
            if md:
                current_tables.append(md)
        elif el.name in ("ul", "ol"):
            items = [
                f"- {_WS_RE.sub(' ', li.get_text(' ', strip=True))}"
                for li in el.find_all("li", recursive=False)
                if li.get_text(strip=True)
            ]
            if items:
                current_paras.append("\n".join(items))
        else:
            txt = _WS_RE.sub(" ", el.get_text(" ", strip=True))
            if txt:
                current_paras.append(txt)

    flush()

    # Hash canonical extracted markdown/text (rather than volatile raw HTML timestamps/ads)
    # so re-crawling unchanged chapters produces the exact same `concepts_corpus_hash`.
    canonical_body = "\n".join(f"## {b.title}\n{b.text}\n" + "\n".join(b.tables) for b in blocks)
    content_hash = hashlib.sha256(canonical_body.encode("utf-8")).hexdigest()[:24]
    slug = urlparse(url).path.strip("/").split("/")[-1] or f"ch-{chapter_no:02d}"
    clean_module_slug = re.sub(r"[^a-z0-9]+", "-", module_slug.lower()).strip("-") or "module"
    doc_id = f"varsity:{clean_module_slug}:{chapter_no:02d}:{slug}"

    doc = DocumentRecord(
        doc_id=doc_id,
        company_id=None,
        source_name="zerodha_varsity",
        doc_type="varsity_chapter",
        title=title,
        period=None,
        url=url,
        published_on=published_on or date.today(),
        hash=content_hash,
    )
    sections, chunks = build_parent_child_chunks(
        doc,
        blocks,
        collection="concepts",
        text_origin="html",
        chapter_no=chapter_no,
    )
    return doc, sections, chunks


async def crawl_varsity_modules(
    module_urls: list[str] | None = None,
    output_dir: Path | None = None,
    delay_seconds: float = 1.0,
    limit_per_module: int | None = None,
) -> list[tuple[DocumentRecord, list[SectionRecord], list[ChunkRecord]]]:
    """
    Politely crawl one or more Zerodha Varsity modules (by default Fundamental Analysis
    and Sector Analysis from `settings.varsity_module_urls`) and save per-module
    `module_index.json` + `chapter_XX.json` snapshots under `data/varsity/<module_slug>/`.

    Example:
        >>> # results = await crawl_varsity_modules(limit_per_module=2)
    """
    targets = module_urls or list(settings.varsity_module_urls)
    base_out_dir = output_dir or (settings.data_dir / "varsity")
    base_out_dir.mkdir(parents=True, exist_ok=True)

    results: list[tuple[DocumentRecord, list[SectionRecord], list[ChunkRecord]]] = []

    async with httpx.AsyncClient(
        headers={"User-Agent": USER_AGENT},
        follow_redirects=True,
        timeout=20.0,
    ) as client:
        req_count = 0
        for target_url in targets:
            if req_count > 0 and delay_seconds > 0:
                await asyncio.sleep(delay_seconds)
            index_resp = await client.get(target_url)
            index_resp.raise_for_status()
            req_count += 1

            module_index = parse_varsity_module_html(index_resp.text, target_url)
            mod_slug = _module_slug_from_url(target_url)
            mod_out_dir = base_out_dir / mod_slug
            mod_out_dir.mkdir(parents=True, exist_ok=True)

            # Save module TOC snapshot (chapters, excerpts, official PDF URL if any).
            (mod_out_dir / "module_index.json").write_text(
                json.dumps(module_index.model_dump(mode="json"), indent=2, ensure_ascii=False),
                encoding="utf-8",
            )

            chapter_links = module_index.chapters
            if limit_per_module is not None:
                chapter_links = chapter_links[:limit_per_module]

            for ch in chapter_links:
                if delay_seconds > 0:
                    await asyncio.sleep(delay_seconds)
                resp = await client.get(ch.url)
                resp.raise_for_status()
                req_count += 1

                doc, sections, chunks = parse_varsity_chapter_html(
                    resp.text,
                    ch.url,
                    chapter_no=ch.chapter_no,
                    fallback_title=ch.title,
                    module_slug=mod_slug,
                )
                results.append((doc, sections, chunks))

                # Persist JSON snapshot per chapter for offline inspection before DB writes.
                chapter_file = mod_out_dir / f"chapter_{ch.chapter_no:02d}.json"
                chapter_file.write_text(
                    json.dumps(
                        {
                            "module": {
                                "module_number": module_index.module_number,
                                "module_title": module_index.module_title,
                                "module_slug": mod_slug,
                                "module_url": target_url,
                            },
                            "document": doc.model_dump(mode="json"),
                            "excerpt": ch.excerpt,
                            "sections": [s.model_dump(mode="json") for s in sections],
                            "chunks": [c.model_dump(mode="json") for c in chunks],
                        },
                        indent=2,
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )

    return results


async def crawl_varsity_fa(
    base_url: str | None = None,
    output_dir: Path | None = None,
    delay_seconds: float = 1.0,
    limit: int | None = None,
) -> list[tuple[DocumentRecord, list[SectionRecord], list[ChunkRecord]]]:
    """
    Backwards-compatible helper: crawl either a specific `base_url` or all configured
    `settings.varsity_module_urls` (Fundamental Analysis + Sector Analysis).

    Example:
        >>> # results = await crawl_varsity_fa(limit=1)
    """
    urls = [base_url] if base_url else None
    return await crawl_varsity_modules(
        module_urls=urls,
        output_dir=output_dir,
        delay_seconds=delay_seconds,
        limit_per_module=limit,
    )
