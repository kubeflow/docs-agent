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


def test_format_code_hits_shows_repo_and_path():
    hits = [
        {
            "distance": 0.4,
            "entity": {
                "repo_name": "kubeflow/manifests",
                "file_path": "applications/example/values.yaml",
                "citation_url": "https://github.com/kubeflow/manifests/blob/main/applications/example/values.yaml",
                "content_text": "replicaCount: 1",
            },
        }
    ]
    text, cites = citations.format_code_hits(hits)
    assert "**Repo:** kubeflow/manifests" in text
    assert "**Path:** applications/example/values.yaml" in text
    assert cites[0]["repo_name"] == "kubeflow/manifests"
    assert cites[0]["file_path"] == "applications/example/values.yaml"


def test_format_issues_hits_issue_line_has_number_and_repo():
    hits = [
        {
            "distance": 0.7,
            "entity": {
                "repo_name": "kubeflow/example",
                "issue_number": 2684,
                "issue_state": "open",
                "citation_url": "https://github.com/kubeflow/example/issues/2684",
                "content_text": "webhook denied the request",
            },
        }
    ]
    text, cites = citations.format_issues_hits(hits)
    assert "**Issue:** #2684 kubeflow/example (open)" in text
    assert cites[0]["issue_number"] == 2684
    assert cites[0]["url"] == "https://github.com/kubeflow/example/issues/2684"


def test_format_issues_hits_builds_github_url_when_citation_missing():
    hits = [
        {
            "distance": 0.2,
            "entity": {
                "repo_name": "kserve/example",
                "issue_number": 99,
                "citation_url": "",
                "content_text": "status Unknown",
            },
        }
    ]
    _text, cites = citations.format_issues_hits(hits)
    assert cites[0]["url"] == "https://github.com/kserve/example/issues/99"
    assert citations.issue_page_url("org/name", 3, "") == "https://github.com/org/name/issues/3"
