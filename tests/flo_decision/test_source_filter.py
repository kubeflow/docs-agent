"""Source/citation stripping for the answer stream."""

from __future__ import annotations

from flo_decision.source_filter import SourceStripper, strip_sources

ANSWER = (
    "Based on the scout results, no matching GitHub issue was found.\n"
    "The docs scout says Katib uses a mutating webhook [docs](https://www.kubeflow.org/docs/katib/).\n"
    "Run `kubectl apply -f https://example.com/x.yaml` to install (Source: docs).\n"
    "\n"
    "**Sources:**\n"
    "- docs_agent__NS__flo_issues_worker\n"
    "- https://www.kubeflow.org/docs/\n"
)


def test_strip_block_links_labels_keep_code():
    out = strip_sources(ANSWER)
    assert "Sources" not in out and "flo_issues_worker" not in out and "scout" not in out.lower()
    assert "https://www.kubeflow.org" not in out
    assert out.startswith("No matching GitHub issue was found.")
    assert "The docs says Katib uses a mutating webhook docs." in out
    assert "`kubectl apply -f https://example.com/x.yaml`" in out
    assert "(Source:" not in out


def test_streamed_tokens_equal_whole():
    s = SourceStripper()
    streamed = "".join(s.feed(ANSWER[i : i + 7]) for i in range(0, len(ANSWER), 7)) + s.flush()
    assert streamed.rstrip() == strip_sources(ANSWER).rstrip()


def test_inline_sources_line_and_na():
    assert strip_sources("Answer.\nSources: N/A") == "Answer."
    assert strip_sources("Answer.\nReferences\n- a") == "Answer."


def test_code_fence_untouched():
    text = "Steps:\n```\nsources: https://x.io\n```\nDone."
    assert strip_sources(text) == text


def test_ordinary_text_unchanged():
    text = "Set `maxTrialCount` above the succeeded count.\nThe references to old versions were removed."
    assert strip_sources(text) == text


def test_third_party_label_kept():
    text = "Third-party (example-org): a community chart, not an official Kubeflow release."
    assert strip_sources(text) == text


def test_backtick_only_url_stripped_command_url_kept():
    text = (
        "A listing is at `https://github.com/example/chart`.\n"
        "Install with `kubectl apply -f https://example.com/x.yaml`."
    )
    out = strip_sources(text)
    assert "https://github.com/example/chart" not in out
    assert "`kubectl apply -f https://example.com/x.yaml`" in out
