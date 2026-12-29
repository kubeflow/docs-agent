"""LLM-facing evidence formatting in mcp-server/citations.py."""

import sys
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


def test_docs_code_block_keeps_download_link():
    content = (
        "Install cert-manager first. See https://cert-manager.io/docs.\n\n"
        "```bash\n"
        "kubectl apply -f https://github.com/cert-manager/cert-manager/releases/download/v1.18.2/cert-manager.yaml\n"
        "```"
    )
    hits = [{"distance": 0.9, "entity": {"content_text": content, "citation_url": "https://kubeflow.org/x"}}]

    text, _ = citations.format_docs_hits(hits)

    assert (
        "kubectl apply -f https://github.com/cert-manager/cert-manager/releases/download/v1.18.2/cert-manager.yaml"
        in text
    )
    assert "Install cert-manager first. See \n" in text


def test_tilde_fence_keeps_link():
    text = "Run:\n~~~sh\ncurl -O https://example.com/a.yaml\n~~~\nSee https://example.com/doc"

    assert citations.sanitize_evidence_text(text) == "Run:\n~~~sh\ncurl -O https://example.com/a.yaml\n~~~\nSee "


def test_mismatched_closing_fence_does_not_close_block():
    text = "```bash\ncurl -O https://example.com/a.yaml\n```~~~\n"

    assert "https://" not in citations.sanitize_evidence_text(text)


def test_unclosed_fence_still_strips_links():
    text = "```bash\nkubectl apply -f https://example.com/a.yaml"

    assert "https://" not in citations.sanitize_evidence_text(text)
