"""Tests for the download_github_issues KFP component (mocked GitHub API, no network)."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

PIPELINES_DIR = Path(__file__).parent.parent / "docs-agent-mcp" / "pipelines"


def _issue(number, comments):
    return {
        "number": number,
        "title": f"Issue {number}",
        "html_url": f"https://github.com/kubeflow/test/issues/{number}",
        "labels": [],
        "state": "open",
        "created_at": "2026-01-01T00:00:00Z",
        "updated_at": "2026-01-02T00:00:00Z",
        "body": "Body.",
        "comments": comments,
    }


def _comment(body):
    return {
        "user": {"login": "someone"},
        "created_at": "2026-01-03T00:00:00Z",
        "body": body,
        "html_url": "",
    }


def _download(monkeypatch, tmp_path, responses):
    """Run the component; responses maps (path suffix, page) to (status, payload)."""
    pytest.importorskip("kfp", reason="pipeline component tests require the KFP SDK")
    import requests

    spec = importlib.util.spec_from_file_location("issues_pipeline", PIPELINES_DIR / "issues-pipeline.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    def fake_get(url, params=None, headers=None):
        path = url.removeprefix("https://api.github.com/repos/kubeflow/test")
        status, payload = responses.get((path, params["page"]), (200, []))
        return SimpleNamespace(status_code=status, headers={}, json=lambda: payload)

    monkeypatch.setattr(requests, "get", fake_get)
    output = tmp_path / "issues.jsonl"
    module.download_github_issues.python_func(
        repos="kubeflow/test",
        labels="",
        state="all",
        max_issues_per_repo=100,
        updated_within_hours=0,
        github_token="test-token",
        issues_data=SimpleNamespace(path=str(output)),
    )
    return [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]


def test_issue_whose_comments_fail_to_download_is_left_out_of_the_run(monkeypatch, tmp_path, capsys):
    responses = {
        ("/issues", 1): (200, [_issue(1, comments=2), _issue(2, comments=1)]),
        ("/issues/1/comments", 1): (500, None),
        ("/issues/2/comments", 1): (200, [_comment("kept")]),
    }

    records = _download(monkeypatch, tmp_path, responses)

    assert [r["issue_number"] for r in records] == [2]
    assert records[0]["comments"][0]["body"] == "kept"
    out = capsys.readouterr().out
    assert "Skipped 1 issues" in out
    assert "kubeflow/test#1" in out


def test_issue_whose_second_comments_page_fails_is_left_out(monkeypatch, tmp_path):
    responses = {
        ("/issues", 1): (200, [_issue(1, comments=150)]),
        ("/issues/1/comments", 1): (200, [_comment(f"c{i}") for i in range(100)]),
        ("/issues/1/comments", 2): (502, None),
    }

    assert _download(monkeypatch, tmp_path, responses) == []


def test_issues_with_complete_comments_are_written(monkeypatch, tmp_path, capsys):
    responses = {
        ("/issues", 1): (200, [_issue(1, comments=1), _issue(2, comments=0)]),
        ("/issues/1/comments", 1): (200, [_comment("hello")]),
    }

    records = _download(monkeypatch, tmp_path, responses)

    assert [r["issue_number"] for r in records] == [1, 2]
    assert [c["body"] for c in records[0]["comments"]] == ["hello"]
    assert "Skipped" not in capsys.readouterr().out
