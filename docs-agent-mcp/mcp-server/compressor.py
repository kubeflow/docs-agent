"""Structure-aware, extractive sentence & block compressor for RAG hits."""

from __future__ import annotations

import re

# Common English stop words to ignore during lexical term matching
STOP_WORDS = {
    "a",
    "an",
    "the",
    "in",
    "on",
    "at",
    "to",
    "for",
    "of",
    "with",
    "by",
    "from",
    "up",
    "about",
    "into",
    "over",
    "after",
    "is",
    "are",
    "was",
    "were",
    "be",
    "been",
    "being",
    "have",
    "has",
    "had",
    "do",
    "does",
    "did",
    "and",
    "or",
    "but",
    "if",
    "then",
    "else",
    "when",
    "where",
    "why",
    "how",
    "all",
    "any",
    "both",
    "each",
    "few",
    "more",
    "most",
    "other",
    "some",
    "such",
    "no",
    "nor",
    "not",
    "only",
    "own",
    "same",
    "so",
    "than",
    "too",
    "very",
    "can",
    "will",
    "just",
    "should",
    "now",
    "it",
    "its",
    "this",
    "that",
    "these",
    "those",
    "what",
    "which",
    "who",
    "whom",
    "whose",
    "i",
    "you",
    "he",
    "she",
    "we",
    "they",
}

# Regex to detect fenced code blocks (```...```)
CODE_BLOCK_RE = re.compile(r"(```[a-zA-Z0-9_\-\.]*\n[\s\S]*?\n```)", re.MULTILINE)

# Sentence boundary regex
SENTENCE_SPLIT_RE = re.compile(r'(?<=[.?!])\s+(?=[A-Z0-9"`\'])')
ABBREVIATIONS = ("e.g.", "i.e.", "etc.", "vs.", "fig.", "v1.", "v2.", "vol.", "no.")


BLOCK_START_RE = re.compile(r"^(\s*([-*+]|\d+\.)\s|#{1,6}\s|\||>)")


def _is_heading(line: str) -> bool:
    return bool(re.match(r"^\s*#{1,6}\s", line))


def _is_list_item(line: str) -> bool:
    return bool(re.match(r"^\s*([-*+]|\d+\.)\s", line))


def _is_quote(line: str) -> bool:
    return bool(re.match(r"^\s*>", line))


def _is_table(text: str) -> bool:
    stripped = text.strip()
    return stripped.startswith("|") and stripped.endswith("|")


def _is_code_fence(text: str) -> bool:
    return text.strip().startswith("```")


def _block_separator(
    prev_block: str,
    curr_block: str,
    prev_para_id: int | None = None,
    curr_para_id: int | None = None,
) -> str:
    """Return the Markdown separator between two adjacent blocks."""
    prev_last_line = prev_block.splitlines()[-1] if prev_block else ""
    curr_first_line = curr_block.splitlines()[0] if curr_block else ""

    if (
        _is_heading(prev_last_line)
        or _is_heading(curr_first_line)
        or _is_code_fence(prev_last_line)
        or _is_code_fence(curr_first_line)
        or _is_table(prev_last_line)
        or _is_table(curr_first_line)
    ):
        return "\n\n"

    if _is_list_item(prev_last_line) and _is_list_item(curr_first_line):
        return "\n"

    if _is_list_item(prev_last_line) or _is_list_item(curr_first_line):
        return "\n\n"

    if _is_quote(prev_last_line) and _is_quote(curr_first_line):
        return "\n"

    if _is_quote(prev_last_line) or _is_quote(curr_first_line):
        return "\n\n"

    if prev_para_id is not None and curr_para_id is not None and prev_para_id != curr_para_id:
        return "\n\n"

    return " "


def _join_blocks(parts: list[str], para_ids: list[int] | None = None) -> str:
    """Join compressed blocks while preserving Markdown document hierarchy."""
    if not parts:
        return ""

    chunks = [parts[0]]
    for i in range(1, len(parts)):
        prev_pid = para_ids[i - 1] if para_ids is not None else None
        curr_pid = para_ids[i] if para_ids is not None else None
        chunks.append(_block_separator(parts[i - 1], parts[i], prev_pid, curr_pid))
        chunks.append(parts[i])

    return "".join(chunks)


def _logical_lines(para: str) -> list[str]:
    """Merge hard-wrapped lines; a new line starts only at a list item, heading, table row or quote."""
    out: list[str] = []
    for line in para.split("\n"):
        stripped = line.strip()
        if not stripped:
            continue
        if out and not _is_heading(out[-1]) and not _is_table(out[-1]) and not BLOCK_START_RE.match(line):
            out[-1] = f"{out[-1]} {stripped}"
        else:
            out.append(stripped)
    return out


def _split_into_blocks_with_paragraphs(text: str) -> tuple[list[str], list[int]]:
    """Split text into atomic blocks and track source paragraph IDs for each block."""
    if not text:
        return [], []

    # 1. Separate code blocks from non-code text
    segments: list[tuple[bool, str]] = []
    last_end = 0
    for match in CODE_BLOCK_RE.finditer(text):
        start, end = match.span()
        if start > last_end:
            segments.append((False, text[last_end:start]))
        segments.append((True, match.group(0)))
        last_end = end
    if last_end < len(text):
        segments.append((False, text[last_end:]))

    blocks: list[str] = []
    para_ids: list[int] = []
    para_id = 0
    for is_code, segment in segments:
        if is_code:
            stripped = segment.strip()
            if stripped:
                para_id += 1
                blocks.append(stripped)
                para_ids.append(para_id)
            continue

        paragraphs = re.split(r"\n\s*\n+", segment)
        for para in paragraphs:
            para = para.strip()
            if not para:
                continue

            para_id += 1

            # Merge hard-wrapped lines into logical lines
            logical_lines = _logical_lines(para)
            i = 0
            while i < len(logical_lines):
                line = logical_lines[i]

                # Group contiguous Markdown table rows into one atomic block
                if _is_table(line):
                    j = i + 1
                    while j < len(logical_lines) and _is_table(logical_lines[j]):
                        j += 1
                    if j - i >= 2:
                        blocks.append("\n".join(logical_lines[i:j]))
                        para_ids.append(para_id)
                        i = j
                        continue

                # Keep list items (- **key**: ...), headings, and quote lines whole as single blocks
                if _is_list_item(line) or _is_heading(line) or _is_quote(line):
                    blocks.append(line)
                    para_ids.append(para_id)
                    i += 1
                    continue

                # Plain prose lines: split into sentences
                raw_sentences = [s.strip() for s in SENTENCE_SPLIT_RE.split(line) if s.strip()]
                sentences: list[str] = []
                for s in raw_sentences:
                    if sentences and any(sentences[-1].lower().endswith(abbr) for abbr in ABBREVIATIONS):
                        sentences[-1] = f"{sentences[-1]} {s}"
                    else:
                        sentences.append(s)

                blocks.extend(sentences)
                para_ids.extend([para_id] * len(sentences))
                i += 1

    return blocks, para_ids


def _split_into_blocks(text: str) -> list[str]:
    """Split text into atomic blocks (fenced code blocks, tables, list items, sentences)."""
    blocks, _ = _split_into_blocks_with_paragraphs(text)
    return blocks


def _extract_query_terms(query: str) -> list[str]:
    """Extract informative non-stopword tokens from the query."""
    tokens = re.findall(r"[A-Za-z0-9_\-\.]+", query.lower())
    informative = [t for t in tokens if t not in STOP_WORDS and len(t) > 1]
    return informative or tokens


def _score_block(block: str, query: str, query_terms: list[str], is_lead: bool = False) -> float:
    """Score a block using in-memory lexical matching and structural heuristics."""
    block_lower = block.lower()
    score = 0.0

    # 1. Lead sentence context anchoring bonus
    if is_lead:
        score += 1.5

    # 2. Exact full query phrase match bonus
    q_clean = query.lower().strip()
    if len(q_clean) > 3 and q_clean in block_lower:
        score += 5.0

    # 3. Informative query term matches
    term_hits = 0
    for term in query_terms:
        if term in block_lower:
            term_hits += 1
            if re.search(rf"\b{re.escape(term)}\b", block_lower):
                score += 2.0
            else:
                score += 1.0

    if query_terms:
        score += (term_hits / len(query_terms)) * 3.0

    # 4. Code block bonus if query seeks examples/manifests/config
    is_code = block.startswith("```") and block.endswith("```")
    if is_code:
        code_intent_words = {"example", "yaml", "manifest", "config", "spec", "code", "command", "args"}
        if any(w in q_clean for w in code_intent_words) or term_hits > 0:
            score += 2.5

    return score


def _allocate_budgets(hits: list[dict], max_chars: int) -> list[int]:
    """Allocate character budget per hit based on rank decay weights."""
    n = len(hits)
    if n == 0:
        return []
    if n == 1:
        return [max_chars]

    weights = [1.0 / ((i + 1) ** 0.6) for i in range(n)]
    total_weight = sum(weights)
    budgets = [max(100, int((w / total_weight) * max_chars)) for w in weights]

    diff = max_chars - sum(budgets)
    budgets[0] += diff
    return budgets


def _selection_char_delta(selected: list[dict], candidate: dict) -> tuple[int, int]:
    """Return (insert_pos, added_chars) for inserting candidate into idx-sorted selected."""
    pos = next((i for i, item in enumerate(selected) if item["idx"] > candidate["idx"]), len(selected))
    delta = candidate["len"]
    left = selected[pos - 1] if pos > 0 else None
    right = selected[pos] if pos < len(selected) else None

    if left is not None:
        delta += len(_block_separator(left["text"], candidate["text"], left["para_id"], candidate["para_id"]))
    if right is not None:
        delta += len(_block_separator(candidate["text"], right["text"], candidate["para_id"], right["para_id"]))
    if left is not None and right is not None:
        delta -= len(_block_separator(left["text"], right["text"], left["para_id"], right["para_id"]))

    return pos, delta


def compress_hits(query: str, hits: list[dict], max_chars: int) -> list[dict]:
    """Compress hits extractively to fit within max_chars.

    Uses structure-aware segmentation (protecting code blocks and tables),
    lead-sentence anchoring, in-memory lexical scoring, and rank-weighted
    budget allocation to prevent document starvation and eliminate network latency.
    """
    if not hits or max_chars <= 0:
        return hits

    # Early exit pass-through if all hits already fit within budget
    total_chars = sum(len(hit.get("entity", {}).get("content_text", "")) for hit in hits)
    if total_chars <= max_chars:
        return hits

    query_terms = _extract_query_terms(query)
    budgets = _allocate_budgets(hits, max_chars)

    compressed_hits = []
    surplus_budget = 0

    for hit_idx, hit in enumerate(hits):
        content = hit.get("entity", {}).get("content_text", "")
        if not content:
            continue

        allocated_budget = budgets[hit_idx] + surplus_budget
        surplus_budget = 0

        # If document already fits inside allocated budget, keep it intact
        if len(content) <= allocated_budget:
            compressed_hits.append(hit)
            surplus_budget = allocated_budget - len(content)
            continue

        blocks, para_ids = _split_into_blocks_with_paragraphs(content)
        if not blocks:
            compressed_hits.append(hit)
            continue

        scored_blocks = []
        for idx, block in enumerate(blocks):
            is_lead = idx == 0
            score = _score_block(block, query, query_terms, is_lead=is_lead)
            scored_blocks.append(
                {
                    "idx": idx,
                    "text": block,
                    "para_id": para_ids[idx],
                    "score": score,
                    "len": len(block),
                }
            )

        scored_blocks_sorted = sorted(scored_blocks, key=lambda x: x["score"], reverse=True)

        selected: list[dict] = []
        used_chars = 0

        lead_block = scored_blocks[0]
        if lead_block["len"] <= allocated_budget:
            selected.append(lead_block)
            used_chars = lead_block["len"]

        for b in scored_blocks_sorted:
            if b["idx"] == 0 and lead_block in selected:
                continue
            pos, delta = _selection_char_delta(selected, b)
            if used_chars + delta > allocated_budget:
                if not selected:
                    selected.append(b)
                    used_chars = b["len"]
                continue
            selected.insert(pos, b)
            used_chars += delta

        parts = [b["text"] for b in selected]
        selected_para_ids = [b["para_id"] for b in selected]
        combined_text = _join_blocks(parts, selected_para_ids)
        surplus_budget = max(0, allocated_budget - len(combined_text))

        hit_copy = hit.copy()
        hit_copy["entity"] = hit_copy["entity"].copy()
        hit_copy["entity"]["content_text"] = combined_text
        compressed_hits.append(hit_copy)

    return compressed_hits
