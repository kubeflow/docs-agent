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


def test_code_hits_keep_bare_urls():
    hits = [
        {
            "distance": 0.92,
            "entity": {
                "content_text": "curl https://example.com/install.sh | sh",
                "citation_url": "https://example.com/install.sh",
                "file_path": "install.sh",
                "resource_kind": "",
                "resource_name": "install.sh",
                "resource_namespace": "",
                "file_type": "sh",
            },
        }
    ]

    text, cites = citations.format_code_hits(hits)

    assert "https://example.com/install.sh" in text
    assert "curl https://example.com/install.sh | sh" in text
    assert cites[0]["url"] == "https://example.com/install.sh"


def test_code_hits_keep_bare_url_in_yaml_value():
    hits = [
        {
            "distance": 0.92,
            "entity": {
                "content_text": "image: https://registry.example.com/kubeflow:v1.10",
                "citation_url": "https://example.com/kustomization.yaml",
                "file_path": "kustomization.yaml",
                "resource_kind": "",
                "resource_name": "kustomization.yaml",
                "resource_namespace": "",
                "file_type": "yaml",
            },
        }
    ]

    text, _ = citations.format_code_hits(hits)

    assert "image: https://registry.example.com/kubeflow:v1.10" in text


def test_docs_hits_still_strip_bare_urls():
    hits = [
        {
            "distance": 0.5,
            "entity": {
                "content_text": "See https://example.com/docs for details.",
                "citation_url": "https://example.com/docs",
            },
        }
    ]

    text, cites = citations.format_docs_hits(hits)

    assert "https://example.com/docs" not in text
    assert cites[0]["url"] == "https://example.com/docs"


def test_code_hits_none_content_renders_empty():
    hits = [
        {
            "distance": 0.5,
            "entity": {
                "content_text": None,
                "citation_url": "https://example.com/x.sh",
                "file_path": "x.sh",
                "resource_kind": "",
                "resource_name": "x.sh",
                "resource_namespace": "",
                "file_type": "sh",
            },
        }
    ]

    text, _ = citations.format_code_hits(hits)

    assert "None" not in text
    assert "```\n\n```" in text
