import importlib.util
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from flo_decision import permissions
from flo_decision.client import DecisionsClient, flag, scores_to_answers
from flo_decision.model import classify

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    "query,expected",
    [
        ("How do I configure a workflow?", "docs"),
        ("Can I enable caching?", "docs"),
        ("What are the installation steps?", "docs"),
        ("Find the controller source", "code"),
        ("Where is the schema definition?", "code"),
        ("Which YAML field?", "code"),
        ("Known issue after upgrade?", "issues"),
        ("This traceback says timeout", "issues"),
        ("Bug report on GitHub", "issues"),
        ("Compare the latest release", "web"),
        ("Any public announcement?", "web"),
        ("Recent blog news", "web"),
    ],
)
def test_cpu_routing(query, expected):
    scores = classify(query)
    assert max(scores, key=scores.get) == expected


@pytest.mark.parametrize(
    "scores", [{}, None, {"other": 1}, {"code": True}, {"web": -1}, {"issues": 0.1}, {"docs": float("nan")}]
)
def test_invalid_scores(scores):
    with pytest.raises(ValueError):
        scores_to_answers(scores)


def test_flag(monkeypatch):
    monkeypatch.delenv("ENABLE_DECISIONS", raising=False)
    assert not flag("ENABLE_DECISIONS")
    monkeypatch.setenv("ENABLE_DECISIONS", "yes")
    with pytest.raises(ValueError):
        flag("ENABLE_DECISIONS")


def test_opt_in_is_not_permission(monkeypatch):
    tools = [
        {"type": "function", "function": {"name": name}}
        for name in ("flo_web_worker", "unknown__NS__flo_code_worker", "ask_user")
    ]
    monkeypatch.setattr(permissions, "WEB_ENABLED", False)
    assert permissions.permitted_tools(tools, True) == []
    monkeypatch.setattr(permissions, "WEB_ENABLED", True)
    assert permissions.permitted_tools(tools, False) == []
    assert permissions.permitted_tools(tools, True) == tools[:1]


@pytest.mark.parametrize("delay, expected", [(0, "invalid_response"), (0.25, "timeout")])
def test_bad_service(delay, expected):
    class BadService(BaseHTTPRequestHandler):
        def do_POST(self):
            time.sleep(delay)
            if not delay:
                self.send_response(200)
                self.end_headers()
                self.wfile.write(json.dumps({"model": "flo-decision", "scores": {"unknown": 1}}).encode())

    with ThreadingHTTPServer(("127.0.0.1", 0), BadService) as srv:
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            client = DecisionsClient(f"http://127.0.0.1:{srv.server_port}", "flo-decision", 0.1 if delay else 2)
            assert client.decide({"user_query": "test"}).error == expected
        finally:
            srv.shutdown()


def test_web_fetch_scope():
    spec = importlib.util.spec_from_file_location("flo_web", ROOT / "deploy/platform/flo-web-mcp/server.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.fetch_allowed("https://www.kubeflow.org/docs/")
    for url in ("http://localhost", "https://example.org/kubeflow", "https://kubeflow.org:8443", "https://127.0.0.1"):
        assert not module.fetch_allowed(url)


@pytest.mark.parametrize(
    "query,lane",
    [
        ("The controller returns 401 Unauthorized", "issues"),
        ("ValueError: missing argument in function", "issues"),
        ("DaemonSet stalls in ErrImagePull and ImagePullBackOff", "issues"),
        ("Worker was OOMKilled", "issues"),
        ("Can I convert an example to JSON?", "docs"),
        ("Which value is the default for retries?", "docs"),
        ("What is a scheduled job?", "docs"),
        ("Which versions are supported?", "docs"),
        ("Show the YAML definition", "code"),
        ("Find the default retry count in the source code", "code"),
        ("Which manifest defines the service?", "code"),
    ],
)
def test_intent_beats_incidental_vocabulary(query, lane):
    scores = classify(query)
    assert max(scores, key=scores.get) == lane


def test_followup_uses_recent_local_scout_only():
    assert classify("And for 3.1?", ["docs", "code"]) == {"code": 1.0}
    assert classify("And for 3.1?", ["web"]) == {}
    assert classify("And for 3.1?") == {}
    assert classify("What about this traceback?", ["docs"]) == {"issues": 1.0}
    assert classify("Show the manifest", ["issues"]) == {"code": 1.0}
    assert not classify("Thank you!", ["docs"])


def test_http_followup_contract():
    from flo_decision.model import DecisionHandler

    with ThreadingHTTPServer(("127.0.0.1", 0), DecisionHandler) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            client = DecisionsClient(f"http://127.0.0.1:{server.server_port}", "flo-decision", 2)
            response = client.decide({"user_query": "And in 2.0?", "previous_lanes": ["issues"]})
            deferred = client.decide({"user_query": "Thanks!"})
            assert not deferred.ok and deferred.body is None and deferred.error == "deferred"
            assert response.ok
            assert response.body["answers"]["category"]["choice"] == "issues"
        finally:
            server.shutdown()
