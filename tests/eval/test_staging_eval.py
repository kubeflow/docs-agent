"""A successful route must not hide a missing final answer."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import staging_eval as se  # noqa: E402

QUESTION = {"agent": "docs", "id": "question", "q": "How?", "expect": {"type": "call", "tools": ["search"]}}
GREETING = {"agent": "docs", "id": "greeting", "q": "Hi", "expect": {"type": "no_call"}}
TEXT = {"kind": "text", "text": "Answer"}
DATA = {"kind": "data", "data": {"result": "Worker evidence"}}


def task(artifacts, *, state="completed", search=False):
    call = {"kind": "data", "metadata": {"kagent_type": "function_call"}, "data": {"name": "search"}}
    return {
        "result": {
            "status": {"state": state},
            "artifacts": artifacts,
            "history": [{"role": "agent", "parts": [call]}] if search else [],
        }
    }


@pytest.mark.parametrize(
    "artifacts",
    [
        [],
        [{"parts": [DATA]}],
        [{"parts": [{"kind": "text", "text": "   "}]}],
        [{"parts": [dict(TEXT, thought=True)]}],
        [{"parts": [dict(TEXT, metadata={"kagent_thought": True})]}],
        [{"metadata": {"kagent_thought": True}, "parts": [TEXT]}],
    ],
)
def test_completed_without_visible_answer(monkeypatch, artifacts):
    monkeypatch.setattr(se, "http", lambda *args, **kwargs: task(artifacts))
    out = se.ask(GREETING, "case")
    assert out["error"] == "missing_final_answer"
    assert out["answer"] == ""


def test_failed_task_with_text_is_not_judged(monkeypatch):
    monkeypatch.setattr(se, "http", lambda *args, **kwargs: task([{"parts": [TEXT]}], state="failed"))
    out = se.ask(QUESTION, "case")
    assert out["error"] == "task_not_completed"
    assert se.judge(QUESTION, out) is None


@pytest.mark.parametrize("missing", [True, False])
def test_answer_gate_with_passing_routing_and_grounding(monkeypatch, missing):
    monkeypatch.setattr(se, "CONCURRENCY", 1)
    monkeypatch.setattr(se, "record", lambda *args: {})
    monkeypatch.setattr(se, "load_cases", lambda: [QUESTION, dict(QUESTION, id="second")])
    responses = iter(
        [
            task([{"parts": [dict(TEXT, thought=True), DATA, TEXT]}], search=True),
            task([{"parts": [DATA if missing else TEXT]}], search=True),
        ]
    )
    monkeypatch.setattr(se, "http", lambda *args, **kwargs: next(responses))
    monkeypatch.setattr(se, "judge", lambda case, out: {"grounded": "yes", "answers": "yes"} if out["answer"] else None)
    result = se.evaluate("test", "")
    assert result["rows"][0]["out"]["answer"] == "Answer"
    summary = result["summary"]
    assert summary["routing"] == summary["grounded"] == 1.0
    assert summary["errors"] == int(missing)
    assert summary["passed"] == (not missing)


def test_failed_synthesis_text_fails_gate(monkeypatch):
    part = dict(TEXT, text="I couldn't produce a final answer. Please retry your question.")
    monkeypatch.setattr(se, "http", lambda *args, **kwargs: task([{"parts": [part]}]))
    out = se.ask(QUESTION, "case")
    assert out["error"] == "synthesis_failed"
    assert se.judge(QUESTION, out) is None
