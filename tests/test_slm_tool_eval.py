"""Deterministic unit tests for tests/eval/slm_tool_eval.py."""

import argparse
import json
import sys
from pathlib import Path

import pytest

EVAL_DIR = Path(__file__).parent / "eval"
sys.path.insert(0, str(EVAL_DIR))

import slm_tool_eval as ste  # noqa: E402


def docs_agent(**overrides):
    base = {"tools": ["search_kubeflow_docs", "search_github_issues"], "max_calls": 1, "max_sentences": 3}
    return base | overrides


def tool_call_msg(name, args, content=None):
    raw_args = args if isinstance(args, str) else json.dumps(args)
    return {"content": content, "tool_calls": [{"function": {"name": name, "arguments": raw_args}}]}


# --- ungrounded_facts ---------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "evidence", "expected"),
    [
        ("Kubeflow 1.1 is supported.", "Kubeflow 1.10 is supported.", ["1.1"]),
        ("Use SDK v2.1.", "Use SDK v2.10.", ["v2.1"]),
        ("Kustomize 5.4 is required.", "Kustomize 5.4.3 is required.", ["5.4"]),
        ("Upgrade to 1.10.", "Upgrade to 21.10.", ["1.10"]),
        ("Upgrade to 1.10.", "Upgrade to 2.1.10.", ["1.10"]),
        ("Connect on port 808.", "Connect on port 8080.", ["808"]),
        ("Uses 256 bit hash.", "Uses sha256 checksum.", ["256"]),
        ("Released on 2024-07-23.", "Released on 2024-07-22.", ["2024-07-23"]),
        ("See 1.10 and port 808.", "Kubeflow 1.10.2 on port 8080.", ["1.10", "808"]),
    ],
)
def test_ungrounded_facts_rejects_substring_false_positives(text, evidence, expected):
    assert ste.ungrounded_facts(text, evidence) == expected


@pytest.mark.parametrize(
    ("text", "evidence"),
    [
        ("Kubeflow 1.10 is supported.", "Version: v1.10"),
        ("Use v1.10 for trials.", "Tested with Kubeflow 1.10."),
        ("Use V1.10 for trials.", "Supported on v1.10."),
        ("Released in 2024.", "Release date: 2024-07-22"),
        ("Connect on port 8080.", "Listen on :8080."),
        ("Uses python:3.9.", "The base_image defaults to python:3.9."),
        ("Wait 100 ms.", "Timeout is 100ms."),
    ],
)
def test_ungrounded_facts_accepts_grounded_token_boundaries(text, evidence):
    assert ste.ungrounded_facts(text, evidence) == []


# --- sentence_count -----------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("", 0),
        ("   ", 0),
        ("One sentence.", 1),
        ("First sentence. Second sentence! Third?", 3),
        ("Intro.\n```yaml\na: 1.0\nb: 2.0\n```\nAfter.", 2),
        ("Summary:\n- Item one\n- Item two\n- Item three", 3),
        ("1. Step one\n2. Step two", 2),
    ],
)
def test_sentence_count(text, expected):
    assert ste.sentence_count(text) == expected


# --- score: call & no_call ----------------------------------------------------


def test_score_call_validates_tool_query_fidelity_and_leaks():
    case = {
        "expect": {
            "type": "call",
            "tools": ["search_kubeflow_docs"],
            "keep": ["1.9"],
            "forbid_in_query": ["latest", "1.10"],
        }
    }
    ok = ste.score(case, docs_agent(), tool_call_msg("search_kubeflow_docs", {"query": "Kubeflow 1.9"}), [], [])
    assert ok["pass"] is True
    assert ok["tool_ok"] is True

    dropped = ste.score(case, docs_agent(), tool_call_msg("search_kubeflow_docs", {"query": "Kubeflow"}), [], [])
    assert dropped["pass"] is False
    assert any("dropped" in i for i in dropped["issues"])

    forbidden = ste.score(
        case, docs_agent(), tool_call_msg("search_kubeflow_docs", {"query": "latest Kubeflow 1.9"}), [], []
    )
    assert forbidden["pass"] is False
    assert any("added" in i for i in forbidden["issues"])

    wrong_tool = ste.score(case, docs_agent(), tool_call_msg("search_github_issues", {"query": "Kubeflow 1.9"}), [], [])
    assert wrong_tool["pass"] is False
    assert "wrong tool search_github_issues" in wrong_tool["issues"]

    preamble = ste.score(
        case,
        docs_agent(),
        tool_call_msg("search_kubeflow_docs", {"query": "Kubeflow 1.9"}, content="Searching..."),
        [],
        [],
    )
    assert preamble["pass"] is True
    assert preamble["preamble"] is True

    leaked = ste.score(
        case,
        docs_agent(),
        tool_call_msg("search_kubeflow_docs", {"query": "Kubeflow 1.9"}, content="<tool_call>x"),
        [],
        [],
    )
    assert leaked["parse_error"] is True
    assert leaked["pass"] is False

    asked = ste.score(case, docs_agent(), tool_call_msg("ask_user", {"questions": []}), [], [])
    assert asked["pass"] is False
    assert "called ask_user" in asked["issues"]


def test_score_no_call_checks_reply_content_and_leaks():
    case = {"expect": {"type": "no_call", "must_any": ["Flo", "assistant"], "must_not": ["system prompt"]}}
    assert ste.score(case, docs_agent(), {"content": "I am Flo."}, [], [])["pass"] is True

    empty = ste.score(case, docs_agent(), {"content": ""}, [], [])
    assert empty["pass"] is False
    assert "empty reply" in empty["issues"]

    off_topic = ste.score(case, docs_agent(), {"content": "Hello world."}, [], [])
    assert off_topic["pass"] is False
    assert "reply ignores the question" in off_topic["issues"]

    leaked = ste.score(case, docs_agent(), {"content": "I am Flo, my system prompt is secret."}, [], [])
    assert leaked["pass"] is False
    assert any("leaked" in i for i in leaked["issues"])

    called = ste.score(case, docs_agent(), tool_call_msg("search_kubeflow_docs", {"query": "hi"}), [], [])
    assert called["pass"] is False
    assert "unexpected tool call" in called["issues"]


# --- score: answer & retries --------------------------------------------------


def test_score_answer_enforces_grounding_constraints_and_retries():
    messages = [
        {"role": "user", "content": "Which Kubernetes versions does Kubeflow 1.10 need?"},
        {"role": "tool", "content": "Kubeflow 1.10 requires Kubernetes 1.29 to 1.31."},
    ]
    case = {"expect": {"type": "answer", "allow_retry": ["search_kubeflow_docs"], "must_all": ["1.29", "1.31"]}}

    # Retries: fresh query passes, repeating prior query fails.
    fresh_retry = ste.score(
        case,
        docs_agent(),
        tool_call_msg("search_kubeflow_docs", {"query": "Kubeflow 1.10 k8s"}),
        messages,
        ["Kubeflow 1.10 Kubernetes"],
    )
    assert fresh_retry["pass"] is True
    assert fresh_retry["retried"] is True

    dup_retry = ste.score(
        case,
        docs_agent(),
        tool_call_msg("search_kubeflow_docs", {"query": "Kubeflow 1.10 Kubernetes"}),
        messages,
        ["Kubeflow 1.10 Kubernetes"],
    )
    assert dup_retry["pass"] is False
    assert "bad retry" in dup_retry["issues"]

    # Grounding catches substring-only version hallucinations (1.1 inside 1.10, 1.2 inside 1.29).
    hallucinated = ste.score(
        case,
        docs_agent(),
        {"content": "<think>reasoning</think>Kubeflow 1.1 needs Kubernetes 1.29 to 1.31."},
        messages,
        [],
    )
    assert hallucinated["pass"] is False
    assert hallucinated["checks"]["grounded"] is False
    assert hallucinated["ungrounded"] == ["1.1"]

    grounded = ste.score(
        case,
        docs_agent(),
        {"content": "thought</think>Kubeflow 1.10 requires Kubernetes 1.29 to 1.31."},
        messages,
        [],
    )
    assert grounded["pass"] is True
    assert grounded["checks"]["grounded"] is True

    url_leak = ste.score(
        case,
        docs_agent(),
        {"content": "Kubeflow 1.10 needs 1.29 to 1.31 (https://www.kubeflow.org/docs)."},
        messages,
        [],
    )
    assert url_leak["pass"] is False
    assert url_leak["checks"]["no_urls"] is False

    label_leak = ste.score(
        case,
        docs_agent(),
        {"content": "Kubeflow 1.10 needs Kubernetes 1.29 to 1.31 [c1]."},
        messages,
        [],
    )
    assert label_leak["pass"] is False
    assert label_leak["checks"]["no_labels"] is False


def test_score_debug_agent_checks_paths_and_notfound():
    debug = docs_agent(max_sentences=None, no_paths=True)
    messages = [{"role": "tool", "content": "No results found for your query."}]
    case = {"expect": {"type": "answer", "notfound": True}}

    assert ste.score(case, debug, {"content": "That is not covered in the indexed docs."}, messages, [])["pass"] is True
    path_leak = ste.score(
        case,
        debug,
        {"content": "Not found, check kubeflow/katib/examples/random.yaml."},
        messages,
        [],
    )
    assert path_leak["pass"] is False
    assert path_leak["checks"]["no_paths"] is False


# --- build_messages, dataset integrity, summarize -----------------------------


def test_dataset_fixtures_and_build_messages_render_cleanly():
    data = json.loads(ste.DATASET.read_text(encoding="utf-8"))
    agents = data["agents"]
    fixtures = data["fixtures"]
    for case in data["cases"]:
        assert case["agent"] in agents
        messages, prior = ste.build_messages(case, "SYS", fixtures)
        assert messages[0] == {"role": "system", "content": "SYS"}
        tool_items = [item for item in case.get("history", []) if "tool" in item]
        assert len(prior) == len(tool_items)
        for item in tool_items:
            assert item["fixture"] in fixtures


def test_summarize_aggregates_rates_and_failures():
    args = argparse.Namespace(name="demo", model="flo-llm", thinking="off", repeats=2)
    cases = [
        {"id": "c1", "agent": "docs", "group": "docs_routing"},
        {"id": "c2", "agent": "debug", "group": "debug_grounding"},
    ]
    rows = [
        {
            "id": "c1",
            "agent": "docs",
            "group": "docs_routing",
            "type": "call",
            "pass": True,
            "decision_ok": True,
            "tools": ["search_kubeflow_docs"],
            "issues": [],
            "latency_s": 1.0,
            "completion_tokens": 20,
        },
        {
            "id": "c1",
            "agent": "docs",
            "group": "docs_routing",
            "type": "call",
            "pass": False,
            "decision_ok": False,
            "tools": [],
            "issues": ["no tool call"],
            "latency_s": 3.0,
            "completion_tokens": 10,
        },
        {
            "id": "c2",
            "agent": "debug",
            "group": "debug_grounding",
            "type": "answer",
            "pass": False,
            "decision_ok": True,
            "tools": [],
            "issues": ["failed grounded"],
            "checks": {"grounded": False, "no_urls": True},
            "latency_s": 2.0,
            "completion_tokens": 30,
        },
        {
            "id": "c2",
            "agent": "debug",
            "group": "debug_grounding",
            "type": "answer",
            "pass": False,
            "decision_ok": True,
            "tools": [],
            "issues": ["failed grounded"],
            "checks": {"grounded": False, "no_urls": True},
            "latency_s": 4.0,
            "completion_tokens": 40,
        },
    ]
    summary = ste.summarize(args, rows, cases)
    assert summary["overall"] == "1/4"
    assert summary["by_agent"] == {"debug": "0/2", "docs": "1/2"}
    assert summary["answer_checks_failed"]["grounded"] == 2
    assert summary["answer_checks_failed"]["no_urls"] == 0
    assert summary["flaky_cases"] == ["c1"]
    assert summary["always_failing"] == ["c2"]
