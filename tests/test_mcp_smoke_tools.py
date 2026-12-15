"""Tests for MCP smoke helper (SSE parsing and error detection)."""

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock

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


def _mock_response(text: str) -> MagicMock:
    resp = MagicMock()
    resp.raise_for_status.return_value = None
    resp.text = json.dumps(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "result": {"content": [{"type": "text", "text": text}]},
        }
    )
    return resp


def test_tools_call_raises_on_search_failed(monkeypatch):
    monkeypatch.setattr(
        "smoke_tools.requests.post", lambda *a, **kw: _mock_response("Search failed: collection not loaded")
    )
    with pytest.raises(RuntimeError, match="Search failed:"):
        smoke_tools.tools_call({}, "search_kubeflow_docs", {"query": "test", "top_k": 1})


def test_tools_call_raises_on_search_rejected(monkeypatch):
    monkeypatch.setattr(
        "smoke_tools.requests.post",
        lambda *a, **kw: _mock_response("Search rejected: query exceeds the 512-character limit"),
    )
    with pytest.raises(RuntimeError, match="Search rejected:"):
        smoke_tools.tools_call({}, "search_kubeflow_docs", {"query": "test", "top_k": 1})
