"""Release inventory and rate policy shared across scheduled refreshes."""

from pathlib import Path
import sys
from unittest.mock import Mock

import pytest
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "docs-agent-mcp/pipelines/utils"))
import github_budget as budget  # noqa: E402
import repo_catalog as catalog  # noqa: E402


def test_release_inventory():
    code = catalog.repositories("code")
    assert code == catalog.repositories("issues")
    assert len(code) == 16
    assert {"kserve/kserve", "kubeflow/docs-agent", "kubeflow/mcp-server", "kubeflow/kubeflow"} <= code.keys()
    assert "kubeflow/examples" not in code
    assert catalog.resolve_repo(" TRAINING-OPERATOR ", "issues") == "kubeflow/trainer"
    assert "kubeflow/training-operator" in catalog.allowed_names("code")


@pytest.mark.parametrize(
    "extra",
    [
        "org/a: {id: 2, branch: dev}",
        "org/b: {id: 1, branch: dev}",
        "org/b: {id: 2, branch: dev, aliases: [org/a]}",
        "org/b: {id: 2, branch: ../dev}",
        "org/b: {id: 2, branch: dev, code: 1}",
        "org/b: {id: 2, branch: dev, issue: true}",
    ],
)
def test_invalid_catalog(tmp_path, extra):
    path = tmp_path / "repos.yaml"
    path.write_text("repositories:\n  org/a: {id: 1, branch: main}\n  " + extra)
    with pytest.raises(ValueError):
        catalog.load_catalog(path)


def test_corpus_switches(monkeypatch):
    monkeypatch.setattr(
        catalog,
        "_catalog",
        lambda: {
            "org/a": {"issues": False, "aliases": []},
            "org/b": {"enabled": False, "aliases": []},
            "other/a": {"aliases": []},
        },
    )
    with pytest.raises(ValueError):
        catalog.resolve_repo("a", "code")
    assert catalog.resolve_repo("a", "issues") == "other/a"
    assert "org/b" not in catalog.allowed_names("issues")
    with pytest.raises(ValueError):
        catalog.repositories("unknown")


API = "https://api.github.com/repos/kubeflow/docs-agent"


def response(status=200, remaining=1001, **headers):
    r = Mock(status_code=status, text="", headers=headers)
    r.json.return_value = {"resources": {"core": {"limit": 5000, "remaining": remaining, "reset": 42}}}
    return r


@pytest.fixture
def sleep(monkeypatch):
    mock = Mock()
    monkeypatch.setattr(budget.time, "sleep", mock)
    return mock


def test_quota_preflight_then_reserve():
    with requests.Session() as session:
        session.get = Mock(side_effect=[response(remaining=1000)])
        with pytest.raises(budget.BudgetDeferred):
            budget.github_get(session, API)
        assert session.get.call_count == 1
        session.get = Mock(
            side_effect=[
                response(),
                response(),
                response(
                    **{
                        "X-RateLimit-Limit": "5000",
                        "X-RateLimit-Remaining": "1000",
                        "X-RateLimit-Reset": "42",
                    }
                ),
            ]
        )
        budget.github_get(session, API, params={"page": 1})
        session.get.assert_any_call("https://api.github.com/rate_limit", timeout=15, allow_redirects=False)
        with pytest.raises(budget.BudgetDeferred):
            budget.github_get(session, API)
        assert session.get.call_count == 3


def test_api_retry_and_origin(sleep):
    with requests.Session() as session:
        session.get = Mock(
            side_effect=[
                response(),
                requests.Timeout(),
                response(503),
                response(429, **{"Retry-After": "3"}),
                response(),
                response(301),
            ]
        )
        with pytest.raises(ValueError):
            budget.github_get(session, API.replace("github.com", "github.com.evil"))
        assert budget.github_get(session, API).status_code == 200
        assert [call.args for call in sleep.call_args_list] == [(1,), (2,), (3,)]
        with pytest.raises(RuntimeError, match="301"):
            budget.github_get(session, API)
        assert all(not call.kwargs["allow_redirects"] for call in session.get.call_args_list)


def test_raw_download(monkeypatch, sleep):
    get = Mock(
        side_effect=[
            requests.ConnectionError(),
            response(502),
            Mock(status_code=200, content=b"ok"),
            response(429, **{"Retry-After": "90"}),
            response(404),
        ]
    )
    monkeypatch.setattr(requests, "get", get)
    args = ("kubeflow", "docs-agent", "abc", "dir/A#1.md")
    assert budget.raw_blob(*args) == b"ok"
    get.assert_called_with(
        "https://raw.githubusercontent.com/kubeflow/docs-agent/abc/dir/A%231.md", timeout=60, allow_redirects=False
    )
    with pytest.raises(budget.BudgetDeferred):
        budget.raw_blob(*args)
    with pytest.raises(RuntimeError, match="404"):
        budget.raw_blob(*args)
    assert sleep.call_count == 2
