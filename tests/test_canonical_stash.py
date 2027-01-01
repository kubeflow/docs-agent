"""Tests for code/table protection before HTML parsing in the canonical ingest parser (#325)."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1] / "docs-agent-mcp"
for path in (ROOT / "pipelines", ROOT / "pipelines" / "utils"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import canonical_rag_ingest  # noqa: E402

stash_for_html = canonical_rag_ingest._stash_for_html


def test_inline_code_inside_a_table_is_restored():
    text = "| Field | Type |\n|---|---|\n| `name` | `str` |\n"
    out = stash_for_html(text)
    assert "%%" not in out
    assert out == text


def test_table_with_inline_code_and_html_elsewhere_is_restored():
    text = "<b>Note</b>\n\n| Field | Type |\n|---|---|\n| `name` | `str` |\n"
    out = stash_for_html(text)
    assert "%%" not in out
    assert "| `name` | `str` |" in out
    assert "<b>" not in out  # HTML outside code and tables is still cleaned


@pytest.mark.parametrize(
    "body",
    [
        "<div>literal</div>",
        "if a<b and c>d:\n    pass",
    ],
)
def test_tilde_fence_body_is_not_html_parsed(body):
    fence = f"~~~sh\n{body}\n~~~"
    text = f"<p>intro</p>\n\n{fence}\n"
    out = stash_for_html(text)
    assert fence in out
    assert "<p>" not in out


def test_tilde_fence_matches_backtick_fence_handling():
    body = "<div>literal</div>"
    assert body in stash_for_html(f"~~~\n{body}\n~~~\n")
    assert body in stash_for_html(f"```\n{body}\n```\n")


@pytest.mark.parametrize(
    "fence",
    [
        # A shorter ~~~ line inside a ~~~~ block does not close it.
        "~~~~md\n~~~\n<i>inner</i>\n~~~\n~~~~",
        # Backtick lines inside a tilde block stay part of it.
        "~~~md\n```\n<i>inner</i>\n```\n~~~",
        # A tilde line inside a backtick block stays part of it.
        "```md\n~~~\n<i>inner</i>\n~~~\n```",
        # A longer closer is allowed, and trailing spaces after it.
        "~~~\n<i>inner</i>\n~~~~  ",
    ],
)
def test_nested_and_long_fences_are_kept_whole(fence):
    out = stash_for_html(f"<p>intro</p>\n\n{fence}\n")
    assert fence in out


def test_tilde_closer_with_info_string_does_not_end_the_stash():
    fence = "~~~\n<i>a</i>\n~~~sh\n<i>b</i>\n~~~"
    out = stash_for_html(f"{fence}\n")
    assert fence in out


def test_parsed_tilde_code_block_keeps_tag_like_text():
    doc = canonical_rag_ingest.parse_canonical_document("# Title\n\n~~~sh\nif a<b and c>d\n~~~\n")
    code = [b for s in doc.sections for b in s.blocks if b.block_type == "code_fence"]
    assert len(code) == 1
    assert "if a<b and c>d" in code[0].content


@pytest.mark.parametrize(
    "text",
    [
        # A ~~~ line inside an open backtick block does not start a tilde block that
        # runs past the backtick closer.
        "```\n<i>keep</i>\n~~~\n```\n\nexample\n\n~~~\n<b>keep</b>\n~~~\n",
        # A shorter ~~~ line does not close a ~~~~ block, even with backticks inside.
        "~~~~md\n```\n~~~\n<i>keep</i>\n```\n",
    ],
)
def test_fence_of_one_character_inside_the_other_keeps_tags(text):
    out = stash_for_html(text)
    assert out == text


def test_unclosed_fence_is_protected_to_the_end():
    text = "<p>intro</p>\n\n~~~sh\nif a<b and c>d\n"
    out = stash_for_html(text)
    assert "if a<b and c>d" in out
    assert "<p>" not in out


@pytest.mark.parametrize(
    "text",
    [
        "`%%FENCE0%%`\n\n~~~sh\necho ok\n",
        "`%%FENCE0%%`\n\n```sh\necho ok\n```\n",
        "see %%CODE0%% and `x`\n",
    ],
)
def test_text_that_looks_like_a_placeholder_is_kept(text):
    assert stash_for_html(text) == text
