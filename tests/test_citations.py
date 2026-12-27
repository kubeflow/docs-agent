"""LLM-facing evidence formatting in mcp-server/citations.py."""

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "docs-agent-mcp" / "mcp-server"))

import citations  # noqa: E402


def test_release_date_epoch_renders_as_iso_date():
    hits = [
        {
            "distance": 0.5,
            "entity": {
                "citation_url": "https://www.kubeflow.org/docs/releases/1.9",
                "version": "1.9",
                "release_date": 1721606400,
            },
        }
    ]

    text, cites = citations.format_docs_hits(hits)

    assert "**Release date:** 2024-07-22" in text
    assert "1721606400" not in text
    assert cites[0]["release_date"] == 1721606400


def test_release_date_passes_through_non_epoch_values():
    assert citations.format_release_date("2024-07-22") == "2024-07-22"
    assert citations.format_release_date(None) == "None"


INSTALL_COMMAND = (
    "kubectl apply -f https://github.com/cert-manager/cert-manager/releases/download/v1.18.2/cert-manager.yaml"
)


def test_docs_evidence_keeps_the_url_of_a_fenced_command():
    content = f"Install cert-manager first.\n\n```bash\n{INSTALL_COMMAND}\n```\n"
    hits = [
        {
            "distance": 0.5,
            "entity": {
                "content_text": content,
                "citation_url": "https://www.kubeflow.org/docs/components/pipelines/operator-guides/installation/",
            },
        }
    ]

    text, _ = citations.format_docs_hits(hits)

    assert INSTALL_COMMAND in text


def test_docs_evidence_still_removes_prose_urls():
    content = "See [the install guide](https://www.kubeflow.org/docs/x/) or https://example.com/raw for details."
    hits = [{"distance": 0.5, "entity": {"content_text": content, "citation_url": "https://www.kubeflow.org/docs/x/"}}]

    text, _ = citations.format_docs_hits(hits)

    assert "https://example.com/raw" not in text
    assert "the install guide" in text
    assert "[the install guide](" not in text
    assert "()" not in text


def test_issues_evidence_keeps_the_url_of_a_fenced_command():
    content = "Repro:\n\n```bash\ncurl https://api.example.com/v1 | jq\n```\n"
    hits = [
        {
            "distance": 0.5,
            "entity": {
                "content_text": content,
                "citation_url": "https://github.com/kubeflow/kubeflow/issues/1",
                "repo_name": "kubeflow/kubeflow",
                "issue_number": 1,
            },
        }
    ]

    text, _ = citations.format_issues_hits(hits)

    assert "curl https://api.example.com/v1 | jq" in text


def test_tilde_fence_is_left_verbatim_too():
    content = "~~~bash\nwget https://example.com/tool.sh\n~~~"

    assert citations.sanitize_evidence_text(content) == content


def test_unclosed_fence_is_treated_as_prose():
    text = citations.sanitize_evidence_text("```bash\ncurl https://example.com/x\n")

    assert "https://example.com/x" not in text


def test_fence_inside_sentence():
    content = (
        "Install it first.\n\n"
        "```bash\n"
        "curl https://example.com/install.sh\n"
        "```\n\n"
        "Then read https://example.com/docs for details.\n"
    )

    result = citations.sanitize_evidence_text(content)

    assert "curl https://example.com/install.sh" in result
    assert "https://example.com/docs" not in result


def test_empty_fenced_block():
    content = "```bash\n```\nSee https://example.com/docs for details.\n"

    result = citations.sanitize_evidence_text(content)

    assert result == "```bash\n```\nSee  for details.\n"


def test_closing_fence_must_be_clean():
    content = (
        "```bash\n"
        "curl https://example.com/keep\n"
        "```python\n"
        "curl https://example.com/also-keep\n"
        "```\n"
        "See https://example.com/remove for details.\n"
    )

    result = citations.sanitize_evidence_text(content)

    assert "https://example.com/keep" in result
    assert "https://example.com/also-keep" in result
    assert "https://example.com/remove" not in result


def test_longer_closing_fence():
    content = "```bash\ncurl https://example.com/keep\n````\nSee https://example.com/remove for details.\n"

    result = citations.sanitize_evidence_text(content)

    assert "https://example.com/keep" in result
    assert "https://example.com/remove" not in result


def test_unmatched_backtick_run_does_not_backtrack():
    text = "`" * 2000

    started = time.perf_counter()
    assert citations.sanitize_evidence_text(text) == text
    assert time.perf_counter() - started < 0.5


def test_indented_closing_fence_keeps_its_command_url():
    content = "```shell\n    sudo k3s agent --server https://myserver:6443 --token {YOUR_NODE_TOKEN}\n    ```"

    assert "https://myserver:6443" in citations.sanitize_evidence_text(content)


def test_indented_look_alike_inside_a_block_does_not_close_it():
    content = "```text\n    ```python\n    curl https://example.com/keep\n```"

    assert "https://example.com/keep" in citations.sanitize_evidence_text(content)


def test_an_indented_opening_fence_is_still_prose():
    content = "    ```bash\n    curl https://example.com/x\n    ```"

    assert "https://example.com/x" not in citations.sanitize_evidence_text(content)


def test_a_deeper_fence_inside_an_outer_block_does_not_close_it():
    content = "```text\n    ```\n    curl https://example.com/keep\n    ```\n```\n"

    assert citations.sanitize_evidence_text(content) == content


def test_a_later_block_does_not_override_an_indented_closer():
    content = (
        "```sh\n"
        "curl https://example.com/one\n"
        " ```\n"
        "\n"
        "See https://example.com/docs\n"
        "```\n"
        "curl https://example.com/two\n"
        "```\n"
    )

    sanitised = citations.sanitize_evidence_text(content)

    assert "https://example.com/one" in sanitised
    assert "https://example.com/two" in sanitised
    assert "https://example.com/docs" not in sanitised
