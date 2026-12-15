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


def test_unclosed_cell_does_not_borrow_a_longer_closer_after_a_shorter_opener():
    # The later table opens a shorter fence but closes it with a longer one, so
    # the fence-length rule alone would let that closer end the first cell.
    text = "| A |\n| --- |\n| ~~~~python\nx = 1\n\n# Next\n\n| B |\n| --- |\n| ~~~python\ny = 2\n~~~~ |\n"
    doc = canonical_rag_ingest.parse_canonical_document(text)

    assert [s.heading for s in doc.sections] == ["", "Next"]
    assert doc.sections[0].blocks[0].content == "| A |\n| --- |\n| ~~~~python"
    next_blocks = [(b.block_type, b.content) for b in doc.sections[1].blocks]
    assert next_blocks == [("table", "| B |\n| --- |\n| ~~~python\ny = 2\n~~~~ |")]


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


@pytest.mark.parametrize("outer", ["~" * 3, "~" * 4])
def test_table_shaped_lines_inside_a_closed_cell_stay_in_the_row(outer):
    row = f"| {outer}text\n| Header |\n| --- |\n| value |\n{outer} |"
    text = f"| Example |\n| --- |\n{row}\n\nAfter.\n"

    assert blocks(text) == [("table", f"| Example |\n| --- |\n{row}"), ("prose", "After.")]


@pytest.mark.parametrize("outer", ["~" * 3, "~" * 4])
def test_table_shaped_lines_and_a_blank_line_inside_a_closed_cell_stay_in_the_row(outer):
    row = f"| {outer}text\n| Header |\n| --- |\n| value |\n\nmore code\n{outer} |"
    text = f"| Example |\n| --- |\n{row}\n\nAfter.\n"

    assert blocks(text) == [("table", f"| Example |\n| --- |\n{row}"), ("prose", "After.")]
