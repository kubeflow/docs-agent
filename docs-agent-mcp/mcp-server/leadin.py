"""Attach the code block that a retrieved "lead-in" sentence introduces.

The ingest chunker stores a prose block and the fenced code right after it as separate
chunks. Retrieval often returns the sentence ("Run the following command:") without the
command. For each such hit, fetch the next chunk of the same document and, if it is code,
append it to the hit before compression.
"""

from __future__ import annotations

import re
from typing import Callable, Iterable

FENCE_START = re.compile(r"^(?:[^\n]*\n\n)?\s*(```|~~~)")

FetchNext = Callable[[list[tuple[str, int]]], dict[tuple[str, int], str]]


TRAILING_INLINE_CODE = re.compile(r"`[^`\n]*`$")


def is_lead_in(text: str) -> bool:
    """True when the chunk ends by introducing something, e.g. 'run the following:'.

    Ignores trailing bold/italic markers and a final inline-code span, so
    '**Example Configuration:**' and 'Install the release: `v0.19.0`' count too.
    """
    if not text:
        return False
    end = text.rstrip().rstrip("*_ ")  # **...** around the whole line
    end = TRAILING_INLINE_CODE.sub("", end).rstrip()  # a final `inline code` span
    return end.rstrip("*_ ").endswith(":")


def looks_like_code(text: str) -> bool:
    """True when the chunk is a fenced code block (optionally after one breadcrumb line)."""
    return bool(text) and bool(FENCE_START.match(text))


def _key(hit: dict) -> tuple[str, int] | None:
    entity = hit.get("entity") or {}
    doc, idx = entity.get("document_id"), entity.get("chunk_index")
    if not doc or idx is None:
        return None
    try:
        return str(doc), int(idx)
    except (TypeError, ValueError):
        return None


def attach_lead_in_code(hits: list[dict], fetch_chunks: FetchNext) -> list[dict]:
    """Return hits where each lead-in is followed by the code chunk it introduces.

    fetch_chunks takes [(document_id, chunk_index), ...] and returns {key: content_text}
    for the chunks it found. It is called at most once. Hits are copied, never mutated.
    """
    present = {k for k in (_key(h) for h in hits) if k}
    wanted: dict[int, tuple[str, int]] = {}
    for i, hit in enumerate(hits):
        key = _key(hit)
        text = (hit.get("entity") or {}).get("content_text", "")
        if key and is_lead_in(text):
            nxt = (key[0], key[1] + 1)
            if nxt not in present:
                wanted[i] = nxt
    if not wanted:
        return hits

    found = fetch_chunks(sorted(set(wanted.values())))
    out = []
    for i, hit in enumerate(hits):
        code = found.get(wanted[i]) if i in wanted else None
        if code and looks_like_code(code):
            code_only = code[FENCE_START.match(code).start(1) :]  # drop the code chunk's breadcrumb line
            entity = {**hit["entity"], "content_text": hit["entity"]["content_text"] + "\n\n" + code_only}
            hit = {**hit, "entity": entity}
        out.append(hit)
    return out


def milvus_filter(keys: Iterable[tuple[str, int]]) -> str:
    """Build a Milvus filter for the given (document_id, chunk_index) pairs."""
    parts = []
    for doc, idx in keys:
        doc_lit = doc.replace("\\", "\\\\").replace('"', '\\"')
        parts.append(f'(document_id == "{doc_lit}" and chunk_index == {int(idx)})')
    return " or ".join(parts)
