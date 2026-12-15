"""Canonical parsing and token-aware chunking for the production RAG v4 pipeline.

Parses Hugo/Markdown documentation into structured sections and emits chunk
records compatible with the kubeflow_docs Milvus schema, plus parser/chunker
version metadata for downstream workers.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Iterable, Sequence

from hugo_ingest import parse_frontmatter, process_html_table

PARSER_VERSION = "1.0.0"
CHUNKER_VERSION = "1.0.0"
SECTION_PATH_SEP = " > "
DEFAULT_TARGET_TOKENS = 350
DEFAULT_OVERLAP_TOKENS = 50
MAX_CONTENT_TEXT_CHARS = 2000
CHARS_PER_TOKEN = 4

HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
# CommonMark fence opener: 3+ backticks or tildes, optional spaces, then an
# info string. The first word of the info string is the language; the rest
# (e.g. Hugo attributes like {linenos=true}) is ignored. Backtick info strings
# may not contain backticks, so inline ```code``` lines are not fences. A `|`
# right after the fence marks a table cell (fences inside converted HTML
# tables), not an opener; pipes later in the info string are allowed. The
# marker group must take the whole run of fence characters, so `~~~~ |` cannot
# match as a shorter `~~~` fence with language `~`.
FENCE_START_RE = re.compile(r"^(?!`+[^`]+`)(`{3,}(?!`)|~{3,}(?!~))(?![ \t]*\|)[ \t]*([^\s{]*).*$")
GFM_TABLE_ROW_RE = re.compile(r"^\s*\|")
# Converted HTML tables (process_html_table) can put a multi-line fenced code
# block in a cell, so one table row spans many lines: "| ```python", the code,
# then "``` | ```python" ... "``` |". A cell fence opens only when a cell starts
# with a fence marker and the line ends after its info string; it closes only on
# a line that starts with a matching marker followed by a cell separator.
CELL_FENCE_OPEN_RE = re.compile(r"\|[ \t]*(`{3,}|~{3,})[^`~|]*$")
ALERT_RE = re.compile(
    r"\{\{%\s*alert\b[^%]*%\}\}(.*?)\{\{%\s*/alert\s*%\}\}",
    re.DOTALL | re.IGNORECASE,
)
LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")
INLINE_CODE_RE = re.compile(r"`[^`\n]+`")
# The first alternative must start at "{{%": a bare "{{" would let a "{{< ... >}}"
# shortcode match lazily up to the next "%}}" and delete all text in between.
HUGO_SHORTCODE_RE = re.compile(r"\{\{%.*?%\}\}|\{\{.*?\}\}", re.DOTALL)
IMG_TAG_RE = re.compile(r'<img[^>]*alt="([^"]*)"[^>]*>', re.IGNORECASE)
MD_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\([^)]+\)")
ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
RELEASE_DATE_HTML_RE = re.compile(
    r"<th[^>]*>\s*Release Date\s*</th>\s*<td>\s*(\d{4}-\d{2}-\d{2})\s*</td>",
    re.IGNORECASE | re.DOTALL,
)
RELEASE_DATE_GFM_RE = re.compile(
    r"^\s*\|\s*Release Date\s*\|\s*(\d{4}-\d{2}-\d{2})\s*\|",
    re.MULTILINE | re.IGNORECASE,
)
FRONTMATTER_RELEASE_DATE_KEYS = ("release_date", "releaseDate", "ga_date")


@dataclass
class LinkRef:
    text: str
    url: str

    def to_dict(self) -> dict[str, str]:
        return {"text": self.text, "url": self.url}


@dataclass
class CanonicalBlock:
    block_type: str
    content: str
    links: list[LinkRef] = field(default_factory=list)
    language: str = ""
    admonition_type: str = ""
    table_format: str = ""

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "block_type": self.block_type,
            "content": self.content,
        }
        if self.links:
            payload["links"] = [link.to_dict() for link in self.links]
        if self.language:
            payload["language"] = self.language
        if self.admonition_type:
            payload["admonition_type"] = self.admonition_type
        if self.table_format:
            payload["table_format"] = self.table_format
        return payload


@dataclass
class CanonicalSection:
    heading: str
    heading_level: int
    section_path: str
    blocks: list[CanonicalBlock] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "heading": self.heading,
            "heading_level": self.heading_level,
            "section_path": self.section_path,
            "blocks": [block.to_dict() for block in self.blocks],
        }


@dataclass
class CanonicalDocument:
    parser_version: str
    title: str
    description: str
    weight: int
    frontmatter: dict[str, Any]
    sections: list[CanonicalSection]
    links: list[LinkRef] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "parser_version": self.parser_version,
            "title": self.title,
            "description": self.description,
            "weight": self.weight,
            "frontmatter": self.frontmatter,
            "sections": [section.to_dict() for section in self.sections],
            "links": [link.to_dict() for link in self.links],
        }


def estimate_tokens(text: str) -> int:
    """Lightweight token estimate aligned with TEI char limits (~4 chars/token)."""
    if not text:
        return 0
    return max(1, len(text) // CHARS_PER_TOKEN)


def _normalize_heading_text(raw: str) -> str:
    text = raw.strip()
    text = LINK_RE.sub(r"\1", text)
    text = INLINE_CODE_RE.sub(lambda m: m.group(0), text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _extract_links(text: str) -> tuple[str, list[LinkRef]]:
    links: list[LinkRef] = []

    def repl(match: re.Match[str]) -> str:
        links.append(LinkRef(text=match.group(1), url=match.group(2)))
        return match.group(0)

    preserved = LINK_RE.sub(repl, text)
    return preserved, links


def _collapse_horizontal_whitespace(text: str) -> str:
    lines = []
    for line in text.splitlines():
        lines.append(re.sub(r"[ \t]+", " ", line).rstrip())
    return "\n".join(lines).strip()


def _alert_label(raw_attrs: str, inner: str) -> str:
    title_match = re.search(r'title="([^"]+)"', raw_attrs, re.IGNORECASE)
    color_match = re.search(r'color="([^"]+)"', raw_attrs, re.IGNORECASE)
    title = title_match.group(1).strip() if title_match else ""
    color = color_match.group(1).strip().lower() if color_match else ""
    if title:
        label = title.upper().rstrip(":")
    elif color in {"warning", "danger"}:
        label = "WARNING"
    else:
        label = "NOTE"
    return f"{label}: {inner.strip()}"


def _expand_admonitions(text: str) -> str:
    def repl(match: re.Match[str]) -> str:
        full = match.group(0)
        attrs_match = re.match(r"\{\{%\s*alert\b([^%]*)\%\}\}", full, re.IGNORECASE)
        attrs = attrs_match.group(1) if attrs_match else ""
        return _alert_label(attrs, match.group(1))

    return ALERT_RE.sub(repl, text)


def _strip_hugo_artifacts(text: str) -> str:
    text = HUGO_SHORTCODE_RE.sub("", text)
    text = text.replace("fa-check", "yes").replace("fa-xmark", "no")
    return text


def _stash_for_html(text: str) -> str:
    """Protect code and tables before HTML parsing (see hugo_ingest ordering)."""
    stashes: dict[str, str] = {}

    def stash(prefix: str, match: re.Match[str]) -> str:
        key = f"%%{prefix}{len(stashes)}%%"
        stashes[key] = match.group(0)
        return key

    text = re.sub(r"```.*?```", lambda m: stash("FENCE", m), text, flags=re.DOTALL)
    text = re.sub(r"`[^`\n]+`", lambda m: stash("CODE", m), text)
    text = re.sub(r"(?:\|.*\|[\r\n]+)+", lambda m: stash("GFM", m), text)

    if "<table" in text:
        text = process_html_table(text)
    text = IMG_TAG_RE.sub(r"Figure: \1", text)
    text = MD_IMAGE_RE.sub(r"Figure: \1", text)

    if "<" in text and ">" in text:
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(text, "html.parser")
        text = soup.get_text(separator="\n", strip=False)

    for key, value in stashes.items():
        text = text.replace(key, value)
    return text


def _build_section_path(title: str, heading_stack: dict[int, str]) -> str:
    parts: list[str] = []
    if title:
        parts.append(title)
    for level in sorted(heading_stack):
        parts.append(heading_stack[level])
    return SECTION_PATH_SEP.join(parts)


def _flush_prose(
    buffer: list[str],
    section: CanonicalSection,
    doc_links: list[LinkRef],
) -> None:
    if not buffer:
        return
    raw = _collapse_horizontal_whitespace("\n".join(buffer))
    if not raw:
        buffer.clear()
        return
    content, links = _extract_links(raw)
    doc_links.extend(links)
    section.blocks.append(
        CanonicalBlock(block_type="prose", content=content, links=links)
    )
    buffer.clear()


def _cell_fence_opener(line: str) -> str | None:
    """Return the fence marker opened by the last cell of ``line``, if any."""
    match = CELL_FENCE_OPEN_RE.search(line.rstrip())
    return match.group(1) if match else None


def _cell_fence_close_rest(line: str, marker: str) -> str | None:
    """If ``line`` closes a cell fence opened by ``marker``, return the text after its ``|``.

    The closer must use the same fence character, at least as many times as the
    opener, followed by a cell separator, so an unrelated fence elsewhere in the
    document is never taken as the end of the row.
    """
    char = re.escape(marker[0])
    match = re.match(rf"^\s*{char}{{{len(marker)},}}(?!{char})[ \t]*\|(.*)$", line)
    return match.group(1) if match else None


def _collect_table_row(lines: Sequence[str], idx: int) -> tuple[str, int]:
    """Return one table row starting at ``idx`` and the index after it.

    A row whose last cell opens a fenced code block continues, with blank lines
    and indentation kept, until a matching closer followed by ``|``. If no valid
    closer is found, the row is kept to its first line so a stray fence marker
    cannot swallow the rest of the document. The search also stops at a later
    table row that opens a fenced cell with the same fence character and at least
    as many characters, because only such a row could supply a competing closer;
    an unclosed cell therefore cannot borrow a later table's closer. Shorter or
    other-character fences, delimiter-shaped lines such as ``---|---`` and other
    row-shaped text stay part of the cell, as CommonMark nesting allows.
    """
    first = lines[idx].rstrip()
    marker = _cell_fence_opener(first)
    if marker is None:
        return first, idx + 1
    row_lines = [first]
    end = idx + 1
    while end < len(lines):
        line = lines[end].rstrip()
        if GFM_TABLE_ROW_RE.match(line):
            inner = _cell_fence_opener(line)
            if inner is not None and inner[0] == marker[0] and len(inner) >= len(marker):
                break
        row_lines.append(line)
        end += 1
        rest = _cell_fence_close_rest(line, marker)
        if rest is None:
            continue
        marker = _cell_fence_opener("|" + rest)
        if marker is None:
            return "\n".join(row_lines), end
    return first, idx + 1


def _parse_gfm_table(lines: Sequence[str], start: int) -> tuple[list[str], int]:
    """Collect table rows starting at ``start``; a row may span several lines."""
    table_rows: list[str] = []
    idx = start
    while idx < len(lines) and GFM_TABLE_ROW_RE.match(lines[idx]):
        row, idx = _collect_table_row(lines, idx)
        table_rows.append(row)
    return table_rows, idx


def _logical_table_rows(table_text: str) -> list[str]:
    """Split table text into rows, keeping multi-line rows with fenced code whole."""
    lines = table_text.splitlines()
    rows: list[str] = []
    idx = 0
    while idx < len(lines):
        if not lines[idx].strip():
            idx += 1
            continue
        row, idx = _collect_table_row(lines, idx)
        rows.append(row)
    return rows


def _table_header_and_rows(table_text: str) -> tuple[str, str, list[str]]:
    rows = _logical_table_rows(table_text)
    if not rows:
        return "", "", []
    header = rows[0]
    if len(rows) > 1 and re.match(r"^\s*\|?\s*:?-+", rows[1]):
        separator = rows[1]
        body_rows = rows[2:]
    else:
        separator = "| --- |"
        body_rows = rows[1:]
    return header, separator, body_rows


def parse_canonical_document(content: str) -> CanonicalDocument:
    """Parse Markdown/Hugo into a canonical, JSON-serializable document tree."""
    frontmatter, body = parse_frontmatter(content)
    title = str(frontmatter.get("title") or "").strip()
    description = str(frontmatter.get("description") or "").strip()
    weight = int(frontmatter.get("weight") or 0)

    body = _expand_admonitions(body)
    body = _strip_hugo_artifacts(body)
    body = _stash_for_html(body)

    doc_links: list[LinkRef] = []
    sections: list[CanonicalSection] = []
    heading_stack: dict[int, str] = {}
    current_section = CanonicalSection(
        heading="",
        heading_level=0,
        section_path=_build_section_path(title, heading_stack),
    )
    prose_buffer: list[str] = []

    lines = body.splitlines()
    idx = 0
    while idx < len(lines):
        line = lines[idx]
        heading_match = HEADING_RE.match(line)
        if heading_match:
            _flush_prose(prose_buffer, current_section, doc_links)
            if current_section.blocks or current_section.heading or not sections:
                sections.append(current_section)

            level = len(heading_match.group(1))
            heading_text = _normalize_heading_text(heading_match.group(2))
            heading_stack = {lvl: txt for lvl, txt in heading_stack.items() if lvl < level}
            heading_stack[level] = heading_text
            current_section = CanonicalSection(
                heading=heading_text,
                heading_level=level,
                section_path=_build_section_path(title, heading_stack),
            )
            idx += 1
            continue

        fence_match = FENCE_START_RE.match(line.strip())
        if fence_match:
            _flush_prose(prose_buffer, current_section, doc_links)
            fence = fence_match.group(1)
            language = fence_match.group(2) or ""
            fence_char = fence[0]
            fence_len = len(fence)
            block_lines = [line]
            idx += 1
            closed = False
            while idx < len(lines):
                block_lines.append(lines[idx])
                # CommonMark closer: only the opening fence character, at least
                # as many as the opener (so a ```lang line inside a block, or a
                # ~~~ line inside a ``` block, does not end it).
                closing = lines[idx].strip()
                if len(closing) >= fence_len and set(closing) == {fence_char}:
                    closed = True
                    idx += 1
                    break
                idx += 1
            if not closed:
                idx = len(lines)
            fence_text = "\n".join(block_lines)
            current_section.blocks.append(
                CanonicalBlock(
                    block_type="code_fence",
                    content=fence_text,
                    language=language,
                )
            )
            continue

        if GFM_TABLE_ROW_RE.match(line):
            _flush_prose(prose_buffer, current_section, doc_links)
            table_lines, idx = _parse_gfm_table(lines, idx)
            table_text = "\n".join(table_lines)
            current_section.blocks.append(
                CanonicalBlock(
                    block_type="table",
                    content=table_text,
                    table_format="gfm",
                )
            )
            continue

        prose_buffer.append(line)
        idx += 1

    _flush_prose(prose_buffer, current_section, doc_links)
    if current_section.blocks or current_section.heading or not sections:
        sections.append(current_section)

    if not sections:
        sections = [
            CanonicalSection(
                heading="",
                heading_level=0,
                section_path=_build_section_path(title, heading_stack),
            )
        ]

    return CanonicalDocument(
        parser_version=PARSER_VERSION,
        title=title,
        description=description,
        weight=weight,
        frontmatter=frontmatter,
        sections=sections,
        links=doc_links,
    )


def split_prose_by_tokens(
    text: str,
    target_tokens: int,
    overlap_tokens: int,
) -> list[str]:
    """Split prose into token-bounded chunks with overlap."""
    if not text:
        return []
    if estimate_tokens(text) <= target_tokens:
        return [text]

    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]
    if not paragraphs:
        return [text[: MAX_CONTENT_TEXT_CHARS]]

    chunks: list[str] = []
    current: list[str] = []
    current_tokens = 0

    def flush() -> None:
        nonlocal current, current_tokens
        if not current:
            return
        chunk = "\n\n".join(current).strip()
        if chunk:
            chunks.append(chunk)
        current = []
        current_tokens = 0

    for paragraph in paragraphs:
        paragraph_tokens = estimate_tokens(paragraph)
        if paragraph_tokens > target_tokens:
            flush()
            chunks.extend(
                _split_long_paragraph(paragraph, target_tokens, overlap_tokens)
            )
            continue

        if current_tokens + paragraph_tokens > target_tokens and current:
            flush()
            if chunks and overlap_tokens > 0:
                overlap_text = _tail_tokens(chunks[-1], overlap_tokens)
                if overlap_text:
                    current = [overlap_text, paragraph]
                    current_tokens = estimate_tokens("\n\n".join(current))
                    continue

        current.append(paragraph)
        current_tokens += paragraph_tokens

    flush()
    return chunks or [text[: MAX_CONTENT_TEXT_CHARS]]


def _split_long_paragraph(text: str, target_tokens: int, overlap_tokens: int) -> list[str]:
    words = text.split()
    if not words:
        return [text[: MAX_CONTENT_TEXT_CHARS]]

    target_words = max(1, target_tokens * CHARS_PER_TOKEN // 5)
    overlap_words = max(0, overlap_tokens * CHARS_PER_TOKEN // 5)
    chunks: list[str] = []
    start = 0
    while start < len(words):
        end = min(len(words), start + target_words)
        chunk = " ".join(words[start:end]).strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(words):
            break
        start = max(start + 1, end - overlap_words)
    return chunks


def _tail_tokens(text: str, overlap_tokens: int) -> str:
    if overlap_tokens <= 0:
        return ""
    max_chars = overlap_tokens * CHARS_PER_TOKEN
    if len(text) <= max_chars:
        return text
    return text[-max_chars:].lstrip()


def _cell_fence_reopen(line: str) -> str | None:
    """Return a line that reopens the cell fence opened at the end of ``line``."""
    match = CELL_FENCE_OPEN_RE.search(line.rstrip())
    if match is None:
        return None
    return f"| {match.group(1)}{line.rstrip()[match.end(1) :].strip()}"


def _utf8_len(text: str) -> int:
    return len(text.encode("utf-8"))


def _utf8_fit(text: str, limit: int) -> int:
    """Return how many leading characters of ``text`` fit in ``limit`` UTF-8 bytes (at least one)."""
    size = 0
    for count, char in enumerate(text):
        size += _utf8_len(char)
        if size > limit:
            return max(count, 1)
    return len(text)


def _line_segments(line: str, step: int, keep: Sequence[tuple[int, int]], span_limit: int | None = None) -> list[tuple[int, int]]:
    """Cut ``line`` into ``(start, end)`` spans of at most ``step`` UTF-8 bytes.

    A cut never falls inside a span listed in ``keep`` (a fence opener or closer)
    when that span fits in one segment, so fence syntax is not broken apart.
    """
    segments: list[tuple[int, int]] = []
    if span_limit is None:
        span_limit = step
    start = 0
    while start < len(line):
        end = start + _utf8_fit(line[start:], step)
        for low, high in keep:
            if low < end < high:
                if low > start:
                    end = low
                elif _utf8_len(line[start:high]) <= span_limit:
                    end = high
        segments.append((start, end))
        start = end
    return segments or [(0, 0)]


def _fence_overhead(row: str) -> int:
    """Return the most UTF-8 bytes a piece of ``row`` spends reopening and closing a cell fence."""
    overhead = 0
    for line in row.split("\n"):
        match = CELL_FENCE_OPEN_RE.search(line.rstrip())
        reopen = _cell_fence_reopen(line)
        if match and reopen is not None:
            overhead = max(overhead, _utf8_len(reopen) + _utf8_len(match.group(1)) + 2)
    return overhead


def _split_oversized_row(prefix: str, row: str, budget: int, *, fences: bool = True) -> list[str]:
    """Split one table row into pieces of at most ``budget`` UTF-8 bytes.

    ``budget`` is measured in bytes because Milvus stores at most that many bytes
    of ``content_text``. Each piece starts with ``prefix`` (the table header and
    separator, or a shortened header for a very wide table) so it keeps its table
    context. Lines stay in order with their indentation; a piece that ends inside a
    fenced cell closes the fence with the full opening marker and the next piece
    reopens it with the same info string. A single line longer than the room left
    is split by characters as a last resort, without cutting through a fence opener
    or closer, so no content is dropped.

    When a fence marker or info string is so long that closing and reopening it
    would leave less than a quarter of the room for content, the row is split as
    plain lines instead (``fences=False``): the fence syntax stays in source order
    and no piece can exceed the budget.
    """
    room = budget - _utf8_len(prefix) - 1 if prefix else budget
    if room < budget // 4:
        prefix, room = "", budget
    if fences and room - _fence_overhead(row) < room // 4:
        fences = False
    pieces: list[str] = []
    body: list[str] = []
    used = 0  # UTF-8 size of "\n".join(body)
    marker: str | None = None
    reopen: str | None = None

    def flush() -> None:
        nonlocal body, used
        lines = [*body, marker] if marker is not None else body
        pieces.append("\n".join([prefix, *lines]) if prefix else "\n".join(lines))
        body = [reopen] if marker is not None and reopen is not None else []
        used = _utf8_len(reopen) if body and reopen is not None else 0

    def add(segment: str, open_after: str | None) -> None:
        # Leave room for the closing marker the piece needs if it ends here.
        nonlocal used
        tail = _utf8_len(open_after) + 1 if open_after else 0
        if body and used + 1 + _utf8_len(segment) + tail > room:
            flush()
        used += _utf8_len(segment) + (1 if body else 0)
        body.append(segment)

    for line in row.split("\n"):
        close_at: int | None = None  # index just after the closer's "|"
        if marker is not None:
            rest = _cell_fence_close_rest(line, marker)
            if rest is not None:
                close_at = len(line) - len(rest)
        opener_text = line if marker is None else (line[close_at - 1 :] if close_at else None)
        match = CELL_FENCE_OPEN_RE.search(opener_text) if fences and opener_text is not None else None
        new_marker = match.group(1) if match else None
        new_reopen = _cell_fence_reopen(opener_text) if match and opener_text is not None else None
        open_at = len(line) - len(opener_text) + match.start() if match and opener_text is not None else None

        keep = [(0, close_at)] if close_at else []
        if open_at is not None:
            keep.append((open_at, len(line)))
        widest = max((_utf8_len(m) for m in (marker, new_marker) if m), default=0)
        reopen_size = max((_utf8_len(r) for r in (reopen, new_reopen) if r), default=0)
        step = max(room - reopen_size - 1 - (widest + 1 if widest else 0), 1)

        for low, high in _line_segments(line, step, keep, span_limit=max(room - max(reopen_size, widest) - 1, step)):
            after, after_reopen = marker, reopen
            if close_at is not None and high >= close_at:
                after, after_reopen = None, None
            if new_marker is not None and high == len(line):
                after, after_reopen = new_marker, new_reopen
            # A flush inside add() closes the piece with the state before this
            # segment; the state after it decides how much room to keep for a closer.
            add(line[low:high], after)
            marker, reopen = after, after_reopen
    if body:
        marker = None
        flush()
    return pieces


def _header_context(header: str, limit: int) -> str:
    """Return the leading cells of ``header`` that fit in ``limit`` UTF-8 bytes.

    The cut falls after a ``|`` when possible, so the kept cells are whole.
    """
    if _utf8_len(header) <= limit:
        return header
    cut = header[: _utf8_fit(header, limit)]
    bar = cut.rfind("|")
    return cut[: bar + 1] if bar > 0 else cut


def _split_table_pieces(table_text: str, target_tokens: int) -> list[tuple[str, bool]]:
    """Split a table into ``(piece, split)`` pairs within the size limit.

    ``split`` marks pieces cut out of a single oversized row or header. They can be
    short (a few trailing characters of a row), so callers must not drop them as
    near-empty chunks: that would lose source text.
     Body pieces of a table whose header was too wide to repeat are marked
    too: they carry only a shortened header, so a short data row such as
    ``| 1 | 2 |`` must not be filtered out.
    """
    header, separator, body_rows = _table_header_and_rows(table_text)
    if not body_rows:
        return [(table_text, False)]

    budget = MAX_CONTENT_TEXT_CHARS
    chunks: list[tuple[str, bool]] = []
    current_rows: list[str] = []
    prefix = "\n".join([header, separator])
    header_split = False
    if budget - _utf8_len(prefix) - 1 < budget // 4:
        # A header too wide to repeat is indexed once, in pieces, and every body
        # piece keeps a shortened header so it still has column context.
        chunks.extend((piece, True) for piece in _split_oversized_row("", prefix, budget, fences=False))
        prefix = _header_context(header, budget // 8)
        header_split = True

    for row in body_rows:
        if _utf8_len(prefix) + 1 + _utf8_len(row) > budget:
            # A row too large for one chunk is split into continuation pieces
            # instead of being clipped (and losing code) at the size limit.
            if current_rows:
                chunks.append(("\n".join([prefix, *current_rows]), header_split))
                current_rows = []
            chunks.extend((piece, True) for piece in _split_oversized_row(prefix, row, budget))
            continue
        candidate_rows = current_rows + [row]
        candidate = "\n".join([prefix, *candidate_rows])
        too_big = estimate_tokens(candidate) > target_tokens or _utf8_len(candidate) > budget
        if current_rows and too_big:
            chunks.append(("\n".join([prefix, *current_rows]), header_split))
            current_rows = [row]

        else:
            current_rows = candidate_rows

    if current_rows:
        chunks.append(("\n".join([prefix, *current_rows]), header_split))

    return chunks or [(table_text, False)]


def _split_table_by_tokens(table_text: str, target_tokens: int) -> list[str]:
    return [piece for piece, _ in _split_table_pieces(table_text, target_tokens)]


def _chunk_block(
    block: CanonicalBlock,
    section: CanonicalSection,
    *,
    target_tokens: int,
    overlap_tokens: int,
) -> list[tuple[str, str, list[LinkRef], bool]]:
    """Return (chunk_type, content_text, links, split_row) tuples for one canonical block.

    ``split_row`` is true for pieces cut out of one oversized table row or header.
    """
    heading_prefix = ""
    if section.heading:
        heading_prefix = f"{section.section_path}\n\n"

    if block.block_type == "code_fence":
        content = block.content.strip()
        if len(content) > MAX_CONTENT_TEXT_CHARS:
            content = content[:MAX_CONTENT_TEXT_CHARS]
        return [("code", content, block.links, False)]

    if block.block_type == "table":
        pieces = _split_table_pieces(block.content, target_tokens)
        if len(pieces) == 1 and estimate_tokens(pieces[0][0]) <= target_tokens:
            content = pieces[0][0]
            if len(content) > MAX_CONTENT_TEXT_CHARS:
                content = content[: MAX_CONTENT_TEXT_CHARS]
            return [("table", content, block.links, False)]

        rows: list[tuple[str, str, list[LinkRef], bool]] = []
        for piece, split_row in pieces:
            content = piece
            if len(content) > MAX_CONTENT_TEXT_CHARS:
                content = content[: MAX_CONTENT_TEXT_CHARS]
            rows.append(("table_row", content, block.links, split_row))
        return rows

    if block.block_type == "prose":
        prose_chunks = split_prose_by_tokens(
            block.content,
            target_tokens=target_tokens,
            overlap_tokens=overlap_tokens,
        )
        output: list[tuple[str, str, list[LinkRef], bool]] = []
        for piece in prose_chunks:
            content = heading_prefix + piece if heading_prefix else piece
            if len(content) > MAX_CONTENT_TEXT_CHARS:
                content = content[: MAX_CONTENT_TEXT_CHARS]
            chunk_type = "admonition" if content.lstrip().startswith(("NOTE:", "WARNING:")) else "text"
            output.append((chunk_type, content, block.links, False))
        return output

    content = block.content.strip()
    if len(content) > MAX_CONTENT_TEXT_CHARS:
        content = content[: MAX_CONTENT_TEXT_CHARS]
    chunk_type = "admonition" if block.block_type == "admonition" else "text"
    return [(chunk_type, content, block.links, False)]


def chunk_canonical_document(
    document: CanonicalDocument | dict[str, Any],
    *,
    target_tokens: int = DEFAULT_TARGET_TOKENS,
    overlap_tokens: int = DEFAULT_OVERLAP_TOKENS,
) -> list[dict[str, Any]]:
    """Section-first chunking with token targets and overlap."""
    if isinstance(document, dict):
        sections = document.get("sections", [])
    else:
        sections = [section.to_dict() for section in document.sections]

    chunks: list[dict[str, Any]] = []
    for section_data in sections:
        section = CanonicalSection(
            heading=section_data.get("heading", ""),
            heading_level=int(section_data.get("heading_level", 0)),
            section_path=section_data.get("section_path", ""),
            blocks=[
                CanonicalBlock(
                    block_type=block["block_type"],
                    content=block.get("content", ""),
                    links=[LinkRef(**link) for link in block.get("links", [])],
                    language=block.get("language", ""),
                    admonition_type=block.get("admonition_type", ""),
                    table_format=block.get("table_format", ""),
                )
                for block in section_data.get("blocks", [])
            ],
        )
        for block in section.blocks:
            for chunk_type, content_text, links, split_row in _chunk_block(
                block,
                section,
                target_tokens=target_tokens,
                overlap_tokens=overlap_tokens,
            ):
                chunk: dict[str, Any] = {
                    "chunk_type": chunk_type,
                    "content_text": content_text,
                    "section_path": section.section_path[:512],
                    "heading": section.heading[:256],
                    "heading_level": section.heading_level,
                    "links": [link.to_dict() for link in links],
                    "parser_version": PARSER_VERSION,
                    "chunker_version": CHUNKER_VERSION,
                    "estimated_tokens": estimate_tokens(content_text),
                }
                if split_row:
                    chunk["split_row"] = True
                chunks.append(chunk)
    return chunks


def build_citation_url(file_path: str, base_url: str) -> str:
    """Build a Kubeflow docs citation URL from a repository path."""
    path_parts = file_path.split("/")
    if "content/en/docs" in file_path:
        docs_index = path_parts.index("docs")
        url_path = "/".join(path_parts[docs_index + 1 :])
        url_path = os.path.splitext(url_path)[0]
        if url_path.endswith("/_index"):
            url_path = url_path[: -len("/_index")]
        citation_url = f"{base_url.rstrip('/')}/{url_path}"
    else:
        citation_url = f"{base_url.rstrip('/')}/{file_path}"
    return citation_url[:1024]


def infer_doc_status(file_path: str) -> str:
    if "components/pipelines/legacy-v1/" in file_path:
        return "deprecated"
    return "active"


def infer_doc_type(file_path: str, frontmatter: dict[str, Any]) -> str:
    if frontmatter.get("manualLink"):
        return "redirect"
    if "/releases/kubeflow-" in file_path.replace("\\", "/"):
        return "release"
    if file_path.endswith("_index.md"):
        return "nav"
    return "documentation"


def _normalize_iso_date(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.strftime("%Y-%m-%d")
    text = str(value).strip()
    if not text or not ISO_DATE_RE.match(text):
        return None
    try:
        datetime.strptime(text, "%Y-%m-%d")
    except ValueError:
        return None
    return text


def _iso_date_to_epoch(iso_date: str) -> int:
    dt = datetime.strptime(iso_date, "%Y-%m-%d").replace(tzinfo=timezone.utc)
    return int(dt.timestamp())


def extract_release_date(
    *,
    doc_type: str,
    source_text: str,
    frontmatter: dict[str, Any],
) -> int | None:
    """Return UTC epoch seconds for release GA date, or None when unknown."""
    if doc_type != "release":
        return None

    candidates: list[str] = []
    for key in FRONTMATTER_RELEASE_DATE_KEYS:
        iso_date = _normalize_iso_date(frontmatter.get(key))
        if iso_date:
            candidates.append(iso_date)

    html_match = RELEASE_DATE_HTML_RE.search(source_text)
    if html_match:
        candidates.append(html_match.group(1))

    gfm_match = RELEASE_DATE_GFM_RE.search(source_text)
    if gfm_match:
        candidates.append(gfm_match.group(1))

    for iso_date in candidates:
        normalized = _normalize_iso_date(iso_date)
        if normalized and normalized in source_text:
            return _iso_date_to_epoch(normalized)
    return None


# "[Figure: FOSSA Status](https://...)" (a linked badge) or a bare "Figure: alt text".
BADGE_OR_FIGURE_RE = re.compile(r"\[Figure: [^\]]*\]\([^)]*\)|Figure: [^\n\]]*")
MIN_CHUNK_WORD_CHARS = 20


def is_badge_only_chunk(text: str) -> bool:
    """True for a chunk that is only badges or figure captions (no sentence to retrieve)."""
    remaining = BADGE_OR_FIGURE_RE.sub("", text or "")
    return sum(ch.isalnum() for ch in remaining) < MIN_CHUNK_WORD_CHARS


def build_milvus_records(
    file_data: dict[str, Any],
    *,
    repo_name: str,
    base_url: str,
    target_tokens: int = DEFAULT_TARGET_TOKENS,
    overlap_tokens: int = DEFAULT_OVERLAP_TOKENS,
    doc_type: str = "",
) -> list[dict[str, Any]]:
    """Parse and chunk one downloaded file record into Milvus-ready dicts.

    doc_type: set for sources that are not the Hugo website (for example "distribution"
    for kubeflow/community-distribution). Empty = infer from the path and frontmatter.
    """
    content = file_data.get("content", "") or ""
    file_path = file_data.get("path", "") or ""
    file_name = file_data.get("file_name") or os.path.basename(file_path)

    parsed = parse_canonical_document(content)
    frontmatter = parsed.frontmatter
    doc_type = (doc_type or "").strip() or infer_doc_type(file_path, frontmatter)
    release_date = extract_release_date(
        doc_type=doc_type,
        source_text=content,
        frontmatter=frontmatter,
    )

    if doc_type == "redirect":
        manual_link = str(frontmatter.get("manualLink", "")).strip()
        chunks = [
            {
                "chunk_type": "redirect",
                "content_text": f"Redirect: {parsed.title}. {manual_link}"[:MAX_CONTENT_TEXT_CHARS],
                "section_path": parsed.title[:512],
                "heading": parsed.title[:256],
                "heading_level": 0,
                "links": [{"text": parsed.title, "url": manual_link}] if manual_link else [],
                "parser_version": PARSER_VERSION,
                "chunker_version": CHUNKER_VERSION,
                "estimated_tokens": estimate_tokens(manual_link),
            }
        ]
    elif doc_type == "nav" and not any(section.blocks for section in parsed.sections):
        nav_text = f"Section: {parsed.title}. {parsed.description}".strip()
        chunks = [
            {
                "chunk_type": "nav",
                "content_text": nav_text[:MAX_CONTENT_TEXT_CHARS],
                "section_path": parsed.title[:512],
                "heading": parsed.title[:256],
                "heading_level": 0,
                "links": [],
                "parser_version": PARSER_VERSION,
                "chunker_version": CHUNKER_VERSION,
                "estimated_tokens": estimate_tokens(nav_text),
            }
        ]
    else:
        chunks = chunk_canonical_document(
            parsed,
            target_tokens=target_tokens,
            overlap_tokens=overlap_tokens,
        )
        # A piece of a split table row can be a few characters long; it is source
        # text, not a badge, so only whole chunks go through the badge filter.
        chunks = [
            chunk for chunk in chunks if chunk.get("split_row") or not is_badge_only_chunk(chunk["content_text"])
        ]

    citation_url = build_citation_url(file_path, base_url)
    if doc_type == "redirect" and frontmatter.get("manualLink"):
        citation_url = str(frontmatter["manualLink"])[:1024]

    # Plain READMEs have no frontmatter title: use the first top-level heading.
    title = parsed.title
    if not title:
        first_heading = re.search(r"^#\s+(.+?)\s*$", content, flags=re.MULTILINE)
        title = first_heading.group(1) if first_heading else file_path

    file_unique_id = f"{repo_name}:{file_path}"
    doc_status = infer_doc_status(file_path)
    records: list[dict[str, Any]] = []

    for chunk_idx, chunk in enumerate(chunks):
        records.append(
            {
                "file_unique_id": file_unique_id,
                "repo_name": repo_name,
                "file_path": file_path,
                "file_name": file_name,
                "citation_url": citation_url,
                "chunk_index": chunk_idx,
                "content_text": chunk["content_text"][:MAX_CONTENT_TEXT_CHARS],
                "title": title[:256],
                "weight": parsed.weight,
                "doc_type": doc_type[:32],
                "version": str(frontmatter.get("version") or "")[:32],
                "release_date": release_date,
                "chunk_type": chunk["chunk_type"][:32],
                "section_path": chunk.get("section_path", "")[:512],
                "heading": chunk.get("heading", "")[:256],
                "doc_status": doc_status[:32],
                "parser_version": chunk.get("parser_version", PARSER_VERSION),
                "chunker_version": chunk.get("chunker_version", CHUNKER_VERSION),
                "heading_level": int(chunk.get("heading_level", 0)),
                "estimated_tokens": int(chunk.get("estimated_tokens", 0)),
                "links": chunk.get("links", []),
            }
        )

    return records


def parse_and_chunk_file(
    file_data: dict[str, Any],
    *,
    repo_name: str,
    base_url: str,
    target_tokens: int = DEFAULT_TARGET_TOKENS,
    overlap_tokens: int = DEFAULT_OVERLAP_TOKENS,
) -> dict[str, Any]:
    """Return canonical parse tree and Milvus-ready chunk records for one file."""
    parsed = parse_canonical_document(file_data.get("content", "") or "")
    records = build_milvus_records(
        file_data,
        repo_name=repo_name,
        base_url=base_url,
        target_tokens=target_tokens,
        overlap_tokens=overlap_tokens,
    )
    return {
        "canonical": parsed.to_dict(),
        "chunks": records,
        "parser_version": PARSER_VERSION,
        "chunker_version": CHUNKER_VERSION,
    }


def dumps_jsonl(records: Iterable[dict[str, Any]]) -> str:
    return "\n".join(json.dumps(record, ensure_ascii=False) for record in records)


__all__ = [
    "PARSER_VERSION",
    "CHUNKER_VERSION",
    "DEFAULT_TARGET_TOKENS",
    "DEFAULT_OVERLAP_TOKENS",
    "CanonicalBlock",
    "CanonicalDocument",
    "CanonicalSection",
    "build_citation_url",
    "build_milvus_records",
    "is_badge_only_chunk",
    "chunk_canonical_document",
    "extract_release_date",
    "dumps_jsonl",
    "estimate_tokens",
    "parse_and_chunk_file",
    "parse_canonical_document",
    "split_prose_by_tokens",
]
