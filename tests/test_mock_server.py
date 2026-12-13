"""Unit tests for the local frontend demo mock server."""

import http.client
import importlib.util
import json
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest


MOCK_SERVER_PATH = Path(__file__).parent.parent / "frontend" / "demo" / "mock_server.py"


def _load_mock_server():
    spec = importlib.util.spec_from_file_location("frontend_demo_mock_server", MOCK_SERVER_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def demo_server_port(monkeypatch):
    mock_server = _load_mock_server()
    monkeypatch.setattr(mock_server.time, "sleep", lambda _seconds: None)
    server = ThreadingHTTPServer(("127.0.0.1", 0), mock_server.Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server.server_address[1]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


@pytest.mark.parametrize(
    "path",
    [
        "/mock-agent",
        "/mock-agent/kubeflow-docs-agent",
        "/mock-agent/kubeflow-debug-agent",
        "/mock-agent/kubeflow-docs-agent-think",
    ],
)
def test_post_accepts_mock_agent_and_agent_subpaths(demo_server_port, path):
    payload = json.dumps({"jsonrpc": "2.0", "id": "req-1", "method": "message/stream"}).encode()
    conn = http.client.HTTPConnection("127.0.0.1", demo_server_port, timeout=5)
    try:
        conn.request("POST", path, body=payload, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        body = resp.read().decode()
        assert resp.status == 200
        assert resp.getheader("Content-Type") == "text/event-stream"
    finally:
        conn.close()

    frames = [json.loads(line[len("data: ") :]) for line in body.splitlines() if line.startswith("data: ")]
    assert frames
    assert all(frame["id"] == "req-1" for frame in frames)
    assert frames[-1]["result"] == {"final": True}
    text = "".join(part["text"] for frame in frames[:-1] for part in frame["result"]["message"]["parts"])
    assert "mock_server.py" in text


@pytest.mark.parametrize("path", ["/api/session", "/mock-agent-other", "/unknown"])
def test_post_rejects_unrelated_paths(demo_server_port, path):
    conn = http.client.HTTPConnection("127.0.0.1", demo_server_port, timeout=5)
    try:
        conn.request("POST", path, body=b"{}", headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        resp.read()
        assert resp.status == 404
    finally:
        conn.close()
