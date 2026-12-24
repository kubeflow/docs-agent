"""flo_runtime_proxy against a fake streaming upstream and a fake Decision, via the OpenAI client.

Mirrors what kagent/ADK sends: full history every call, stream=True, tool_choice auto,
four Agent-as-tool scouts plus ask_user.
"""

from __future__ import annotations

import importlib
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

openai = pytest.importorskip("openai")

from flo_decision.client import DecisionResult  # noqa: E402

FN = {lane: f"docs_agent__NS__flo_{lane}_worker" for lane in ("docs", "issues", "code", "web")}
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": n,
            "description": "scout",
            "parameters": {"type": "object", "properties": {"request": {"type": "string"}}, "required": ["request"]},
        },
    }
    for n in FN.values()
] + [{"type": "function", "function": {"name": "ask_user", "parameters": {"type": "object", "properties": {}}}}]


class FakeUpstream:
    """Records request bodies; replies with the next scripted SSE turn."""

    def __init__(self) -> None:
        self.requests: list[dict] = []
        self.script: list[dict] = []
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):  # noqa: D401
                return

            def do_POST(self):  # noqa: N802
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append(body)
                turn = outer.script.pop(0) if outer.script else {"content": "ok"}
                if not body.get("stream"):
                    output = {
                        "id": "chatcmpl-x",
                        "object": "chat.completion",
                        "created": 1,
                        "model": "flo-llm",
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": turn.get("content")},
                                "finish_reason": turn.get("finish", "stop"),
                            }
                        ],
                    }
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(json.dumps(output).encode())
                    return
                chunks = [
                    {"choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]},
                    {"choices": [{"index": 0, "delta": {"reasoning_content": "thinking"}, "finish_reason": None}]},
                ]
                if turn.get("content"):
                    chunks.append(
                        {"choices": [{"index": 0, "delta": {"content": turn["content"]}, "finish_reason": None}]}
                    )
                for i, (name, args) in enumerate(turn.get("calls", [])):
                    chunks.append(
                        {
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {
                                        "tool_calls": [
                                            {
                                                "index": i,
                                                "id": f"call_{i}",
                                                "type": "function",
                                                "function": {"name": name, "arguments": ""},
                                            }
                                        ]
                                    },
                                    "finish_reason": None,
                                }
                            ]
                        }
                    )
                    chunks.append(
                        {
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {"tool_calls": [{"index": i, "function": {"arguments": args}}]},
                                    "finish_reason": None,
                                }
                            ]
                        }
                    )
                chunks.append(
                    {
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"content": turn.get("terminal_text")},
                                "finish_reason": turn.get("finish", "tool_calls" if turn.get("calls") else "stop"),
                            }
                        ]
                    }
                )
                chunks.append(
                    {"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}}
                )
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                for c in chunks:
                    base = {"id": "chatcmpl-x", "object": "chat.completion.chunk", "created": 1, "model": "flo-llm"}
                    self.wfile.write(b"data: " + json.dumps({**base, **c}).encode() + b"\n\n")
                self.wfile.write(b"data: [DONE]\n\n")

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_port}"


class FakeRouter:
    model = "fake/router"

    def __init__(self) -> None:
        self.calls = 0
        self.body: dict | None = None

    def decide(self, state):
        self.calls += 1
        if self.body is None:
            return DecisionResult(False, 900.0, None, None, "timeout")
        return DecisionResult(True, 120.0, 200, self.body)


def router_answers(category="docs", **scores):
    from flo_decision.routing_signals import SIGNAL_KEYS

    base = {k: 0.1 for k in SIGNAL_KEYS}
    base.update({"needs_retrieval": 0.95, "docs_fully_answers": 0.8}, **scores)
    answers = {k: {"score": v} for k, v in base.items()}
    answers["category"] = {"choice": category, "probabilities": {category: 0.9}}
    return {"answers": answers}


@pytest.fixture()
def env(monkeypatch):
    up = FakeUpstream()
    monkeypatch.setenv("UPSTREAM", up.url)
    monkeypatch.setenv("ENABLE_DECISIONS", "true")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "")
    proxy = importlib.reload(importlib.import_module("flo_runtime_proxy"))
    router = FakeRouter()
    proxy._router = router
    srv = ThreadingHTTPServer(("127.0.0.1", 0), proxy.Handler)
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    client = openai.OpenAI(base_url=f"http://127.0.0.1:{srv.server_port}/v1", api_key="x")
    yield proxy, up, router, client
    srv.shutdown()
    up.server.shutdown()
    up.server.server_close()
    srv.server_close()
    client.close()


def stream_call(client, messages, **options):
    calls: dict[int, dict] = {}
    content, finish = "", None
    for chunk in client.chat.completions.create(
        model="flo-llm",
        messages=messages,
        tools=TOOLS,
        tool_choice="auto",
        stream=True,
        stream_options={"include_usage": True},
        **options,
    ):
        for ch in chunk.choices:
            content += ch.delta.content or ""
            finish = ch.finish_reason or finish
            for tc in ch.delta.tool_calls or []:
                slot = calls.setdefault(tc.index, {"id": None, "name": "", "arguments": ""})
                slot["id"] = tc.id or slot["id"]
                slot["name"] += tc.function.name or ""
                slot["arguments"] += tc.function.arguments or ""
    return content, [calls[i] for i in sorted(calls)], finish


SYSTEM = {"role": "system", "content": "short orch system"}


def test_upstream_required_and_absent_from_startup_logs(monkeypatch, capsys):
    proxy = importlib.import_module("flo_runtime_proxy")
    monkeypatch.setattr(proxy, "UPSTREAM", "")
    with pytest.raises(SystemExit, match="UPSTREAM must be configured"):
        proxy.main()

    class StubServer:
        def serve_forever(self):
            pass

    monkeypatch.setattr(proxy, "ThreadingHTTPServer", lambda *_: StubServer())
    monkeypatch.setattr(proxy, "ENABLE_DECISIONS", False)
    monkeypatch.setattr(proxy, "UPSTREAM", "https://private.example.org")
    proxy.main()
    startup = capsys.readouterr().out
    assert "start" in startup and proxy.UPSTREAM not in startup


def test_act_round_fills_missing_required_and_filters_tools(env):
    proxy, up, router, client = env
    router.body = router_answers("docs", need_docs=0.9, need_issues=0.8)
    up.script = [{"calls": [(FN["docs"], json.dumps({"request": "install kfp"}))]}]
    q = "How do I install KFP 2.3.0 and is kubeflow/pipelines#10234 related?"
    _, calls, finish = stream_call(client, [SYSTEM, {"role": "user", "content": q}])
    assert finish == "tool_calls"
    lanes = sorted(c["name"] for c in calls)
    assert lanes == sorted([FN["docs"], FN["issues"]])
    sent = up.requests[0]
    assert {t["function"]["name"] for t in sent["tools"]} <= set(FN.values())
    assert "ask_user" not in json.dumps(sent["tools"])
    assert sent["messages"][-1]["content"].startswith("[USER_PROMPT]")
    issues = next(c for c in calls if c["name"] == FN["issues"])
    assert "kubeflow/pipelines#10234" in json.loads(issues["arguments"])["request"]


def test_synth_round_strips_tools_and_uses_cache(env):
    proxy, up, router, client = env
    router.body = router_answers("docs", need_docs=0.9)
    q = "How do I enable caching in KFP?"
    up.script = [{"calls": [(FN["docs"], json.dumps({"request": "kfp caching"}))]}, {"content": "Answer. Sources: x"}]
    _, calls, _ = stream_call(client, [SYSTEM, {"role": "user", "content": q}])
    history = [
        SYSTEM,
        {"role": "user", "content": q},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": calls[0]["id"],
                    "type": "function",
                    "function": {"name": calls[0]["name"], "arguments": calls[0]["arguments"]},
                }
            ],
        },
        {"role": "tool", "tool_call_id": calls[0]["id"], "content": "packet"},
    ]
    content, calls2, finish = stream_call(client, history)
    assert content == "Answer. Sources: x" and not calls2 and finish == "stop"
    assert "tools" not in up.requests[1]
    assert "Do not call tools" in up.requests[1]["messages"][1]["content"]
    assert router.calls == 1


def test_synth_stream_strips_sources_and_scout_labels(env):
    proxy, up, router, client = env
    router.body = router_answers("issues", need_issues=0.9)
    q = "Is Katib admission webhook denial a known GitHub issue after upgrade?"
    up.script = [
        {"calls": [(FN["issues"], json.dumps({"request": "katib webhook denial"}))]},
        {
            "content": "Based on the scout results, issue #2631 matches.\n\nSources:\n- docs_agent__NS__flo_issues_worker\n"
        },
    ]
    _, calls, _ = stream_call(client, [SYSTEM, {"role": "user", "content": q}])
    history = [
        SYSTEM,
        {"role": "user", "content": q},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": calls[0]["id"],
                    "type": "function",
                    "function": {"name": calls[0]["name"], "arguments": calls[0]["arguments"]},
                }
            ],
        },
        {"role": "tool", "tool_call_id": calls[0]["id"], "content": "packet"},
    ]
    content, _, finish = stream_call(client, history)
    assert content.strip() == "Issue #2631 matches." and finish == "stop"


def test_chitchat_skips_router_and_tools(env):
    proxy, up, router, client = env
    content, calls, _ = stream_call(client, [SYSTEM, {"role": "user", "content": "hi"}])
    assert router.calls == 0 and not calls and "tools" not in up.requests[0]


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("empty", ["", "Sources:\nhttps://example.org", "   "])
def test_empty_post_scout_reply_recovers_without_tools(env, stream, empty):
    _, up, router, client = env
    router.body = router_answers("docs", need_docs=0.9)
    up.script = [{"content": empty}, {"content": "Recovered.\nSources:\nhttps://example.org"}]
    history = [
        SYSTEM,
        {"role": "user", "content": "How do I install?"},
        {
            "role": "assistant",
            "tool_calls": [{"id": "s", "type": "function", "function": {"name": FN["docs"], "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "s", "content": "sample evidence"},
    ]
    if stream:
        content, calls, finish = stream_call(client, history)
        assert not calls and finish == "stop"
    else:
        result = client.chat.completions.create(model="flo-llm", messages=history, tools=TOOLS, stream=False)
        content = result.choices[0].message.content
    assert content.strip() == "Recovered."
    assert len(up.requests) == 2 and router.calls == 1
    retry = up.requests[1]
    assert not retry["stream"] and "stream_options" not in retry
    assert "tools" not in retry and "tool_choice" not in retry
    assert retry["messages"][-2] == history[-1]


def test_terminal_text_in_order_before_finish(env):
    _, up, _, client = env
    up.script = [{"content": "First", "terminal_text": " line.\nLast."}]
    chunks = client.chat.completions.create(
        model="flo-llm", messages=[SYSTEM, {"role": "user", "content": "hi"}], stream=True
    )
    pieces = []
    for chunk in chunks:
        for ch in chunk.choices:
            if ch.finish_reason:
                assert "".join(pieces) == "First line.\nLast."
            pieces.append(ch.delta.content or "")
    assert "".join(pieces) == "First line.\nLast."
    assert len(up.requests) == 1


@pytest.mark.parametrize("finish,requests", [("stop", 2), ("content_filter", 1)])
def test_empty_synthesis_exposes_failure_and_bounds_retries(env, finish, requests):
    _, up, _, client = env
    up.script = [{"finish": finish}, {"finish": "tool_calls"}]
    history = [
        SYSTEM,
        {"role": "user", "content": "How do I install?"},
        {"role": "assistant", "tool_calls": [{"id": "s", "function": {"name": FN["docs"], "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "s", "content": "sample evidence"},
    ]
    text, calls, _ = stream_call(client, history)
    assert "couldn't produce" in text and not calls
    assert len(up.requests) == requests


def test_router_failure_falls_back_to_permitted_tools(env):
    proxy, up, router, client = env
    router.body = None
    up.script = [{"calls": [(FN["web"], json.dumps({"request": "x"}))]}]
    _, calls, _ = stream_call(client, [SYSTEM, {"role": "user", "content": "latest kserve release?"}])
    sent = up.requests[0]
    assert sent["messages"][0] == SYSTEM
    assert {t["function"]["name"] for t in sent["tools"]} == {FN[k] for k in ("docs", "code", "issues")}
    assert sent["messages"][-1]["content"] == "latest kserve release?"
    assert not calls


def test_model_text_only_act_round_is_replaced_by_filled_calls(env):
    proxy, up, router, client = env
    router.body = router_answers("code", need_code=0.9)
    up.script = [{"content": "I think the answer is..."}]
    content, calls, finish = stream_call(client, [SYSTEM, {"role": "user", "content": "show the katib CRD fields"}])
    assert content == "" and finish == "tool_calls"
    assert [c["name"] for c in calls] == [FN["code"]]


def test_validate_calls_unwrap_dup_not_allowed_truncate(env):
    proxy, *_ = env
    allowed = {"docs": FN["docs"], "issues": FN["issues"]}
    long = "kfp " * 300
    calls = [
        {"id": "a", "name": FN["docs"], "arguments": json.dumps({"request": json.dumps({"request": "inner"})})},
        {"id": "b", "name": FN["docs"], "arguments": json.dumps({"request": "dup"})},
        {"id": "c", "name": FN["web"], "arguments": json.dumps({"request": "x"})},
        {"id": "d", "name": "flo_issues_worker", "arguments": json.dumps({"request": long})},
    ]
    kept, problems = proxy.validate_calls(calls, allowed, [], "see #12345")
    assert [k["lane"] for k in kept] == ["docs", "issues"]
    assert json.loads(kept[0]["arguments"])["request"] == "inner"
    issues_req = json.loads(kept[1]["arguments"])["request"]
    assert len(issues_req) <= 512 and issues_req.endswith("#12345")
    kinds = {p["issue"] for p in problems}
    assert {"unwrapped_json", "duplicate", "not_allowed", "truncated", "entities_appended"} <= kinds


def test_off_never_calls_router_and_filters_results(env):
    proxy, up, router, client = env
    proxy.ENABLE_DECISIONS = False
    up.script = [
        {
            "calls": [
                (FN["docs"], '{"request":"install"}'),
                ("ask_user", '{"request":"x"}'),
                ("other__NS__flo_code_worker", '{"request":"y"}'),
            ]
        }
    ]
    _, calls, finish = stream_call(client, [SYSTEM, {"role": "user", "content": "install"}])
    assert [c["name"] for c in calls] == [FN["docs"]]
    assert finish == "tool_calls" and router.calls == 0
    assert up.requests[0]["messages"][0] == SYSTEM


def test_cpu_service_through_proxy(env):
    from flo_decision.model import DecisionHandler
    from flo_decision.client import DecisionsClient

    proxy, up, _, client = env
    with ThreadingHTTPServer(("127.0.0.1", 0), DecisionHandler) as srv:
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            proxy._router = DecisionsClient(f"http://127.0.0.1:{srv.server_port}", "flo-decision", 2)
            _, calls, _ = stream_call(client, [SYSTEM, {"role": "user", "content": "Where is the source code?"}])
            assert [c["name"] for c in calls] == [FN["code"]]
            assert up.requests[0]["tools"][0]["function"]["name"] == FN["code"]
            # Unfamiliar language triggers abstention and constrained LLM selection.
            text, calls, _ = stream_call(client, [SYSTEM, {"role": "user", "content": "XYZ?"}])
            assert text == "ok" and not calls and len(up.requests[1]["tools"]) == 3
        finally:
            srv.shutdown()


def test_denied_output_never_becomes_a_tool(env):
    proxy, up, router, client = env
    router.body = router_answers("none", needs_retrieval=0)
    up.script = [{"calls": [(FN["web"], '{"request":"x"}')]}]
    _, calls, finish = stream_call(client, [SYSTEM, {"role": "user", "content": "hi"}])
    assert not calls and finish == "stop"


def test_mixed_evidence():
    from flo_runtime_proxy import lane_packets, is_weak

    messages = [
        {"role": "user", "content": "help"},
        {"role": "assistant", "tool_calls": [{"id": key, "function": {"name": FN[key]}} for key in ("issues", "code")]},
        {"role": "tool", "tool_call_id": "issues", "content": "timeout"},
        {
            "role": "tool",
            "tool_call_id": "code",
            "content": json.dumps({"corpus": "code", "findings": ["field"], "confidence": "high"}),
        },
    ]
    packets = lane_packets(messages, 0)
    assert is_weak(packets["issues"]) and not packets["issues"]["findings"]
    assert not is_weak(packets["code"])


def test_direct_pair_skips_planner_only_for_explicit_allowed_tools(env, monkeypatch):
    proxy, up, router, client = env
    monkeypatch.setattr(proxy, "ENABLE_DECISIONS", False)
    monkeypatch.setattr(proxy, "DIRECT_INDEXED_SEARCH", True)
    query = "Check the docs and the SDK source for the method name and parameter."
    _, calls, finish = stream_call(client, [SYSTEM, {"role": "user", "content": query}])
    assert finish == "tool_calls"
    assert [call["name"] for call in calls] == [FN["docs"], FN["code"]]
    assert not up.requests
    history = [
        SYSTEM,
        {"role": "user", "content": query},
        {
            "role": "assistant",
            "tool_calls": [
                {"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}
                for c in calls
            ],
        },
        *[{"role": "tool", "tool_call_id": c["id"], "content": "indexed excerpt"} for c in calls],
    ]
    up.script = [{"content": "Answer."}]
    text, more, _ = stream_call(client, history, reasoning_effort="low")
    assert text == "Answer." and not more and len(up.requests) == 1
    assert "reasoning_effort" not in up.requests[0] and "tools" not in up.requests[0]
    assert not proxy.explicit_pair(query, {"docs": FN["docs"]})
    assert not proxy.explicit_pair("Do not " + query, FN)
    assert not proxy.explicit_pair("Search issues and " + query, FN)
    monkeypatch.setattr(proxy, "ENABLE_DECISIONS", True)
    assert not proxy.explicit_pair(query, FN)
