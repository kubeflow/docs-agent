"""Tests for GFM tables whose cells contain fenced code blocks (#333)."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1] / "docs-agent-mcp"
for path in (ROOT / "pipelines", ROOT / "pipelines" / "utils"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import canonical_rag_ingest  # noqa: E402

pytestmark = pytest.mark.unit

# Same shape as the v1 -> v2 migration guide: an HTML table whose cells hold
# multi-line fenced code. process_html_table turns it into a GFM table where one
# row spans many lines ("| ```python", the code, "``` | ```python", ..., "``` |").
HTML_CODE_TABLE = """<table>
<tr>
<th>Previous usage</th>
<th>New usage</th>
</tr>
<tr>
<td>

```python
from kfp import dsl

@dsl.pipeline(name="old")
def pipeline():
    op = dsl.ContainerOp(name="a")
```

</td>
<td>

```python
from kfp import dsl

@dsl.pipeline
def pipeline():
    task = comp()
```

</td>
</tr>
</table>"""


def blocks(text):
    """Parse text and return (block_type, content) pairs in document order."""
    doc = canonical_rag_ingest.parse_canonical_document(text)
    return [(b.block_type, b.content) for s in doc.sections for b in s.blocks]


def test_row_with_fenced_code_cells_stays_in_one_table_block():
    parsed = blocks(f"Intro.\n\n{HTML_CODE_TABLE}\n\nAfter the table.\n")

    assert [block_type for block_type, _ in parsed] == ["prose", "table", "prose"]
    table = parsed[1][1]
    assert table.startswith("| Previous usage | New usage |")
    assert table.endswith("``` |")
    # Indentation and blank lines inside the code survive.
    assert '    op = dsl.ContainerOp(name="a")' in table
    assert "    task = comp()" in table
    assert "from kfp import dsl\n\n@dsl.pipeline" in table
    assert "ContainerOp" not in parsed[2][1]


def test_table_with_code_cells_is_not_split_into_empty_chunks():
    content = f"## Compare\n\n{HTML_CODE_TABLE}\n\nSome prose after the table.\n"
    result = canonical_rag_ingest.parse_and_chunk_file(
        {"content": content, "path": "content/en/docs/migration.md"},
        repo_name="kubeflow/website",
        base_url="https://www.kubeflow.org/docs/",
    )

    tables = [c for c in result["chunks"] if c["chunk_type"] == "table"]
    texts = [c["content_text"] for c in result["chunks"] if c["chunk_type"] == "text"]
    assert len(tables) == 1
    assert "    task = comp()" in tables[0]["content_text"]
    assert not any("ContainerOp" in text or "task = comp()" in text for text in texts)


def test_rows_with_code_cells_are_kept_whole_when_a_table_is_split():
    rows = []
    for n in range(6):
        rows.append(f"| ```python\nx_{n} = 1\n``` | ```python\ny_{n} = {'z' * 200!r}\n``` |")
    table = "| Old | New |\n| --- | --- |\n" + "\n".join(rows)

    pieces = canonical_rag_ingest._split_table_by_tokens(table, target_tokens=120)

    assert len(pieces) > 1
    for piece in pieces:
        assert piece.startswith("| Old | New |\n| --- | --- |\n")
        # Every fence opened in a piece is closed in the same piece.
        assert piece.count("```") % 2 == 0


def test_plain_tables_are_unchanged():
    table = "| a | b |\n| --- | --- |\n| 1 | 2 |\n| 3 | 4 |"

    assert blocks(f"{table}\n\nText.\n") == [("table", table), ("prose", "Text.")]


def test_unclosed_fence_in_a_cell_does_not_swallow_the_document():
    text = "| a | b |\n| --- | --- |\n| ```python | 2 |\n\n## Next\n\nMore text.\n"
    doc = canonical_rag_ingest.parse_canonical_document(text)

    assert [s.heading for s in doc.sections] == ["", "Next"]
    assert doc.sections[0].blocks[0].content == "| a | b |\n| --- | --- |\n| ```python | 2 |"
    assert [b.content for b in doc.sections[1].blocks] == ["More text."]


def test_literal_fence_inside_cell_text_does_not_open_a_code_cell():
    text = "| a | b |\n| --- | --- |\n| type ``` to start a block | x |\n\n## Next\n\n```bash\nls\n```\n"
    doc = canonical_rag_ingest.parse_canonical_document(text)

    assert [s.heading for s in doc.sections] == ["", "Next"]
    assert doc.sections[0].blocks[0].content.endswith("| type ``` to start a block | x |")
    assert [(b.block_type, b.content) for b in doc.sections[1].blocks] == [("code_fence", "```bash\nls\n```")]


def test_unrelated_fence_later_in_the_document_does_not_close_a_cell():
    text = "| a |\n| --- |\n| ```python\nx = 1\n\n## Next\n\n```\nplain\n```\n"
    doc = canonical_rag_ingest.parse_canonical_document(text)

    assert [s.heading for s in doc.sections] == ["", "Next"]
    assert doc.sections[0].blocks[0].content == "| a |\n| --- |\n| ```python"
    assert [b.block_type for b in doc.sections[1].blocks] == ["code_fence"]


def test_unclosed_cell_does_not_borrow_a_later_tables_closer():
    text = "| a |\n| --- |\n| ~~~python\nx = 1\n\n## Next\n\n| b |\n| --- |\n| ~~~python\ny = 2\n~~~ |\n"
    doc = canonical_rag_ingest.parse_canonical_document(text)

    assert [s.heading for s in doc.sections] == ["", "Next"]
    assert doc.sections[0].blocks[0].content == "| a |\n| --- |\n| ~~~python"
    next_blocks = [(b.block_type, b.content) for b in doc.sections[1].blocks]
    assert next_blocks == [("table", "| b |\n| --- |\n| ~~~python\ny = 2\n~~~ |")]


def test_delimiter_shaped_lines_inside_a_closed_cell_stay_in_the_row():
    fence = "~" * 3
    row = f"| {fence}text\na | b\n---|---\n| --- |\n1 | 2\n{fence} |"
    text = f"| Example |\n| --- |\n{row}\n\nAfter.\n"
    parsed = blocks(text)

    assert parsed == [("table", f"| Example |\n| --- |\n{row}"), ("prose", "After.")]


@pytest.mark.parametrize("inner_opener", ["| ~~~python", "| ```python"])
def test_row_shaped_fence_lines_inside_a_longer_closed_cell_stay_in_the_row(inner_opener):
    outer = "~" * 4
    row = f"| {outer}text\nExample table:\n{inner_opener}\nprint(1)\n{outer} |"
    text = f"| Example |\n| --- |\n{row}\n\nAfter.\n"

    assert blocks(text) == [("table", f"| Example |\n| --- |\n{row}"), ("prose", "After.")]


def _oversized_code_row(lines_per_cell=150):
    left = "\n".join(f"left_value_{n} = {n}" for n in range(lines_per_cell))
    right = "\n".join(f"    right_value_{n} = {n}" for n in range(lines_per_cell))
    return f"| ```python\n{left}\n``` | ```python\n{right}\n``` |"


def test_oversized_row_is_split_without_losing_content():
    header = "| Previous usage | New usage |\n| --- | --- |"
    row = _oversized_code_row()
    assert len(row) > canonical_rag_ingest.MAX_CONTENT_TEXT_CHARS

    pieces = canonical_rag_ingest._split_table_by_tokens(f"{header}\n{row}", target_tokens=350)

    assert len(pieces) > 1
    for piece in pieces:
        assert len(piece) <= canonical_rag_ingest.MAX_CONTENT_TEXT_CHARS
        assert piece.startswith(header + "\n")
        assert piece.count("```") % 2 == 0  # every piece closes the fences it opens
    joined = "\n".join(piece[len(header) + 1 :] for piece in pieces)
    positions = [joined.index(line) for line in row.splitlines() if "_value_" in line]
    assert positions == sorted(positions)  # every code line is kept, in order, with indentation


def test_continuation_piece_reopens_the_fence_with_its_language():
    header = "| Code |\n| --- |"
    row = "| ```python\n" + "\n".join(f"x_{n} = {n}" for n in range(400)) + "\n``` |"

    pieces = canonical_rag_ingest._split_table_by_tokens(f"{header}\n{row}", target_tokens=350)

    assert len(pieces) > 1
    for piece in pieces[1:]:
        assert piece.split("\n")[2] == "| ```python"


def test_single_line_longer_than_the_limit_is_split_by_characters():
    header = "| Value |\n| --- |"
    value = "a" * 5000
    pieces = canonical_rag_ingest._split_table_by_tokens(f"{header}\n| {value} |", target_tokens=350)

    assert all(len(piece) <= canonical_rag_ingest.MAX_CONTENT_TEXT_CHARS for piece in pieces)
    assert "".join(piece[len(header) + 1 :].replace("\n", "") for piece in pieces).count("a") == 5000


def test_oversized_html_table_row_is_fully_indexed():
    code = "\n".join(f"step_{n} = run_step({n})" for n in range(200))
    content = (
        "## Compare\n\n<table>\n<tr>\n<th>Code</th>\n</tr>\n<tr>\n<td>\n\n"
        f"```python\n{code}\n```\n\n</td>\n</tr>\n</table>\n"
    )
    result = canonical_rag_ingest.parse_and_chunk_file(
        {"content": content, "path": "content/en/docs/big.md"},
        repo_name="kubeflow/website",
        base_url="https://www.kubeflow.org/docs/",
    )

    texts = [chunk["content_text"] for chunk in result["chunks"]]
    assert all(len(text) <= canonical_rag_ingest.MAX_CONTENT_TEXT_CHARS for text in texts)
    indexed = "\n".join(texts)
    assert all(f"step_{n} = run_step({n})" in indexed for n in range(200))


def _utf8(text):
    return len(text.encode("utf-8"))


def test_oversized_row_is_split_against_the_utf8_byte_limit():
    header = "| 名前 |\n| --- |"
    value = "数" * 3000
    pieces = canonical_rag_ingest._split_table_by_tokens(f"{header}\n| {value} |", target_tokens=350)

    assert all(_utf8(piece) <= canonical_rag_ingest.MAX_CONTENT_TEXT_CHARS for piece in pieces)
    assert "".join(piece[len(header) + 1 :].replace("\n", "") for piece in pieces).count("数") == 3000


def test_rows_under_the_char_limit_but_over_the_byte_limit_are_not_merged():
    header = "| 値 |\n| --- |"
    rows = [f"| {'表' * 300} |" for _ in range(4)]  # each row is about 900 bytes
    pieces = canonical_rag_ingest._split_table_by_tokens("\n".join([header, *rows]), target_tokens=350)

    assert all(_utf8(piece) <= canonical_rag_ingest.MAX_CONTENT_TEXT_CHARS for piece in pieces)
    assert sum(piece.count("表") for piece in pieces) == 1200


def test_long_fence_marker_is_closed_in_full_within_the_limit():
    fence = "`" * 32
    header = "| Code |\n| --- |"
    row = f"| {fence}python\n" + "\n".join(f"x_{n} = {n}" for n in range(400)) + f"\n{fence} |"
    pieces = canonical_rag_ingest._split_table_by_tokens(f"{header}\n{row}", target_tokens=350)

    assert len(pieces) > 1
    for piece in pieces:
        assert _utf8(piece) <= canonical_rag_ingest.MAX_CONTENT_TEXT_CHARS
        assert piece.endswith(fence) or piece.endswith(f"{fence} |")


def test_long_closer_line_is_not_followed_by_a_stray_fence():
    header = "| Before | After |\n| --- | --- |"
    row = "| ```python\nx = 1\n``` | " + "b" * 3000 + " |"
    pieces = canonical_rag_ingest._split_table_by_tokens(f"{header}\n{row}", target_tokens=350)

    assert len(pieces) > 1
    assert any("``` | b" in piece for piece in pieces)
    for piece in pieces:
        assert _utf8(piece) <= canonical_rag_ingest.MAX_CONTENT_TEXT_CHARS
        assert piece.count("```") % 2 == 0
    assert "".join(pieces).count("b") == 3000


def test_long_line_is_not_cut_through_a_fence_opener():
    header = "| Before | After |\n| --- | --- |"
    lead = "| " + "a" * 1960 + " "
    row = lead + "| ```python\nx = 1\n``` |"
    pieces = canonical_rag_ingest._split_table_by_tokens(f"{header}\n{row}", target_tokens=350)

    assert any("| ```python\nx = 1\n``` |" in piece for piece in pieces)
    for piece in pieces:
        assert _utf8(piece) <= canonical_rag_ingest.MAX_CONTENT_TEXT_CHARS
        assert piece.count("```") % 2 == 0


def test_header_too_long_to_repeat_is_indexed_once_and_body_pieces_keep_column_context():
    header = "| Name | " + "h" * 1600 + " |\n| --- | --- |"
    row = "| " + "v" * 3000 + " |"
    pieces = canonical_rag_ingest._split_table_by_tokens(f"{header}\n{row}", target_tokens=350)

    assert len(pieces) > 2
    assert all(_utf8(piece) <= canonical_rag_ingest.MAX_CONTENT_TEXT_CHARS for piece in pieces)
    assert pieces[0] == header  # the full header is kept once
    body = pieces[1:]
    assert all(piece.startswith("| Name |") for piece in body)  # shortened header: whole leading cells
    assert all(_utf8(piece.split("\n")[0]) <= canonical_rag_ingest.MAX_CONTENT_TEXT_CHARS // 8 for piece in body)
    assert "".join(body).count("v") == 3000


@pytest.mark.parametrize("extra", [0, 1])
def test_row_at_the_limit_is_kept_whole_and_one_byte_over_is_split(extra):
    header = "| Value |\n| --- |"
    value_len = canonical_rag_ingest.MAX_CONTENT_TEXT_CHARS - len(header) - 1 - len("|  |") + extra
    row = "| " + "z" * value_len + " |"
    pieces = canonical_rag_ingest._split_table_by_tokens(f"{header}\n{row}", target_tokens=10_000)

    assert all(_utf8(piece) <= canonical_rag_ingest.MAX_CONTENT_TEXT_CHARS for piece in pieces)
    if extra == 0:
        assert pieces == [f"{header}\n{row}"]
    else:
        assert len(pieces) == 2
        assert all(piece.startswith(header + "\n") for piece in pieces)
    assert sum(piece.count("z") for piece in pieces) == value_len


def test_fence_too_long_to_reopen_is_split_as_plain_lines_within_the_limit():
    fence = "~" * 1000
    header = "| Code |\n| --- |"
    code = [f"line_{n}" for n in range(50)]
    row = f"| {fence}text\n" + "\n".join(code) + f"\n{fence} |"
    pieces = canonical_rag_ingest._split_table_by_tokens(f"{header}\n{row}", target_tokens=350)

    assert 1 < len(pieces) <= 3  # not hundreds of fence-only pieces
    assert all(_utf8(piece) <= canonical_rag_ingest.MAX_CONTENT_TEXT_CHARS for piece in pieces)
    body = "\n".join(piece[len(header) + 1 :] for piece in pieces)
    assert body == row  # every line kept once, in order, fence syntax untouched


def test_short_continuation_of_a_split_row_reaches_storage():
    value = "a" * 1990  # the row splits into a full piece and a seven-character tail
    content = f"## Values\n\n| X |\n| --- |\n| {value} |\n"
    records = canonical_rag_ingest.build_milvus_records(
        {"content": content, "path": "content/en/docs/values.md"},
        repo_name="website",
        base_url="https://www.kubeflow.org/docs/",
    )

    table_rows = [r for r in records if r["chunk_type"] == "table_row"]
    assert len(table_rows) == 2
    assert canonical_rag_ingest.is_badge_only_chunk(table_rows[-1]["content_text"])  # would have been dropped
    assert sum(r["content_text"].count("a") for r in table_rows) == 1990
    assert all("split_row" not in r for r in records)  # internal marker is not stored


def test_short_rows_after_a_split_wide_header_reach_storage():
    header = "| A | B | " + "C" * 1600 + " |"  # too wide to repeat in every chunk
    content = f"## Values\n\n{header}\n| --- | --- | --- |\n| 1 | 2 | 3 |\n"
    records = canonical_rag_ingest.build_milvus_records(
        {"content": content, "path": "content/en/docs/values.md"},
        repo_name="website",
        base_url="https://www.kubeflow.org/docs/",
    )

    table_rows = [r for r in records if r["chunk_type"] == "table_row"]
    body = [r for r in table_rows if "| 1 | 2 | 3 |" in r["content_text"]]
    assert len(body) == 1
    assert canonical_rag_ingest.is_badge_only_chunk(body[0]["content_text"])  # would have been dropped
    assert all("split_row" not in r for r in records)  # internal marker is not stored



def test_long_fence_marker_on_a_long_line_is_never_cut():
    import re

    fence = "~" * 700
    header = "| Code |\n| --- |"
    first = "| " + "a" * 3290 + " | " + fence + "text"  # a 4000-character line ending in an opener
    row = first + "\nprint(1)\n" + fence + " |"
    pieces = canonical_rag_ingest._split_table_by_tokens(f"{header}\n{row}", target_tokens=10_000)

    assert len(pieces) > 1
    assert all(_utf8(piece) <= canonical_rag_ingest.MAX_CONTENT_TEXT_CHARS for piece in pieces)
    for piece in pieces:
        assert all(len(run) == 700 for run in re.findall(r"~+", piece))  # no half markers
    assert sum(piece.count("a") for piece in pieces) == 3290