"""Tests for MCP smoke helper (SSE parsing)."""

import json
import sys
from pathlib import Path

import pytest

MCP_DIR = Path(__file__).parent.parent / "docs-agent-mcp" / "mcp-server"
sys.path.insert(0, str(MCP_DIR))

import smoke_tools  # noqa: E402


def test_parse_sse_json_from_data_lines():
    body = 'event: message\ndata: {"jsonrpc":"2.0","id":1,"result":{"content":[{"type":"text","text":"ok"}]}}\n\n'
    data = smoke_tools._parse_sse_json(body)
    assert data["result"]["content"][0]["text"] == "ok"


def test_parse_plain_json_body():
    body = json.dumps({"jsonrpc": "2.0", "id": 1, "result": {"ok": True}})
    data = smoke_tools._parse_sse_json(body)
    assert data["result"]["ok"] is True


class _Response:
    def __init__(self, headers=None, text=""):
        self.headers = headers or {}
        self.text = text

    def raise_for_status(self):
        pass


def _fake_post(monkeypatch, *responses):
    """Replay responses in order and record each request."""
    calls = []
    replies = list(responses)

    def post(url, **kwargs):
        calls.append(kwargs)
        return replies.pop(0)

    monkeypatch.setattr(smoke_tools.requests, "post", post)
    return calls


def test_mcp_session_sends_session_id_after_initialize(monkeypatch):
    calls = _fake_post(monkeypatch, _Response({"mcp-session-id": "abc"}), _Response())
    headers = smoke_tools.mcp_session()
    assert headers["Mcp-Session-Id"] == "abc"
    assert [c["json"]["method"] for c in calls] == ["initialize", "notifications/initialized"]
    assert calls[1]["headers"]["Mcp-Session-Id"] == "abc"


def test_mcp_session_without_session_id_raises(monkeypatch):
    calls = _fake_post(monkeypatch, _Response())
    with pytest.raises(RuntimeError, match="no mcp-session-id"):
        smoke_tools.mcp_session()
    assert len(calls) == 1


def test_tools_list_accepts_all_three_tools(monkeypatch):
    names = "search_kubeflow_docs search_github_issues search_kubeflow_code"
    calls = _fake_post(monkeypatch, _Response(text=names))
    headers = {"Mcp-Session-Id": "abc"}
    smoke_tools.tools_list(headers)
    assert calls[0]["json"]["method"] == "tools/list"
    assert calls[0]["headers"] == {"Mcp-Session-Id": "abc"}


def test_tools_list_reports_missing_tool(monkeypatch):
    _fake_post(monkeypatch, _Response(text="search_kubeflow_docs search_github_issues"))
    with pytest.raises(RuntimeError, match="search_kubeflow_code"):
        smoke_tools.tools_list({})
