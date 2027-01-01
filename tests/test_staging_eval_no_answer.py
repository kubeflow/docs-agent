"""Turns that end without an answer are reported as that, not as a missing verdict (no network, no judge)."""

import json
import re
import sys
from pathlib import Path

import pytest

EVAL_DIR = Path(__file__).parent / "eval"
sys.path.insert(0, str(EVAL_DIR))

import pr_eval  # noqa: E402
import staging_eval as se  # noqa: E402

QUESTION = "What version of the Kubeflow Pipelines SDK (`kfp`) are you using?"
ASK_ARGS = {"questions": [{"question": QUESTION, "choices": ["< 2.0", "2.0 - 2.14.x", ">= 2.15.x", "Other"]}]}
SEARCH = {"name": "search_github_issues", "args": {"query": "kfp.dsl ContainerOp"}}
ASK = {"name": "ask_user", "args": ASK_ARGS}


def out(*calls, answer="", error=None, state="completed"):
    turn = {"calls": list(calls), "answer": answer, "context": "text", "error": error, "latency": 1.0}
    return turn | {"state": state}


def part(kind, data):
    return {"kind": "data", "data": data, "metadata": {"kagent_type": kind}}


def paused_task():
    """The task kagent 0.9 returns when the agent calls ask_user, trimmed to the fields the eval reads."""
    issues = {"content": [{"type": "text", "text": "### Issue 1"}], "isError": False}
    confirm = {"name": "adk_request_confirmation", "args": {"originalFunctionCall": ASK}}
    return {
        "result": {
            "status": {
                "state": "input-required",
                "message": {"role": "agent", "parts": [part("function_call", confirm)]},
            },
            "history": [
                {"role": "user", "parts": [{"kind": "text", "text": "q"}]},
                {"role": "agent", "parts": [part("function_call", SEARCH)]},
                {"role": "agent", "parts": [part("function_response", {"name": SEARCH["name"], "response": issues})]},
                {"role": "agent", "parts": [part("function_call", ASK)]},
                {"role": "agent", "parts": [part("function_call", confirm)]},
            ],
        }
    }


def case(cid="dbg-containerop", tools=("search_github_issues",)):
    expect = {"type": "call", "tools": list(tools)} if tools else {"type": "no_call"}
    return {"id": cid, "agent": "debug", "group": "g", "q": "q", "expect": expect}


def test_asked_question_reads_the_turn_kagent_returns(monkeypatch):
    monkeypatch.setattr(se, "http", lambda *_args, **_kwargs: paused_task())
    result = se.ask(case(), "ctx")
    assert result["answer"] == "" and se.routing_ok(case(), result)
    assert se.asked_question(result) == QUESTION
    assert se.judge(case(), result) is None


def test_a_crashed_agent_is_a_failed_task_without_an_error(monkeypatch):
    """The task kagent 0.9 returns when the model call raises."""
    status = {
        "state": "failed",
        "message": {"role": "agent", "parts": [{"kind": "text", "text": "model backend down"}]},
    }
    history = [{"role": "user", "parts": [{"kind": "text", "text": "q"}]}]
    monkeypatch.setattr(se, "http", lambda *_args, **_kwargs: {"result": {"status": status, "history": history}})
    result = se.ask(case(), "ctx")
    assert (result["state"], result["answer"], result["error"]) == ("failed", "", None)


@pytest.mark.parametrize(
    "turn",
    [
        out(SEARCH, answer="Use a container component."),
        out(SEARCH),  # empty answer, but it never asked
        out(ASK, SEARCH, answer="ContainerOp was removed in KFP v2."),  # asked, then answered: judged as usual
        out(error="connection refused"),
    ],
)
def test_other_turns_did_not_ask(turn):
    assert se.asked_question(turn) is None


@pytest.mark.parametrize("args", [None, {}, {"questions": None}, {"questions": []}, {"questions": [{"question": " "}]}])
def test_a_malformed_ask_still_counts(args):
    assert se.asked_question(out({"name": "ask_user", "args": args})) == "(no question text)"


def test_several_questions_are_joined():
    args = {"questions": [{"question": "Which\n version?"}, "Which cluster?"]}
    assert se.asked_question(out({"name": "ask_user", "args": args})) == "Which version? / Which cluster?"


def run_eval(monkeypatch, turns, no_call=()):
    """evaluate() over these turns, with a judge that says yes to every answer it gets."""
    cases = [case(c, tools=() if c in no_call else ("search_github_issues",)) for c in turns]
    recorded = {}
    monkeypatch.setattr(se, "load_cases", lambda: cases)
    monkeypatch.setattr(se, "git_context", lambda _rev: {"sha": "abc1234", "pr": None, "author": None, "url": None})
    monkeypatch.setattr(se, "ask", lambda c, *_args: turns[c["id"]])
    verdict = json.dumps({"grounded": "yes", "answers": "yes", "claims": []})
    monkeypatch.setattr(se, "http", lambda *_args, **_kwargs: {"choices": [{"message": {"content": verdict}}]})
    monkeypatch.setattr(se, "record", lambda _name, _meta, rows, *_args: recorded.update(rows=rows) or {})
    summary = se.evaluate("ns", "abc1234")["summary"]
    return summary, recorded["rows"]


def test_evaluate_counts_unanswered_turns(monkeypatch, capsys):
    turns = {
        "asked": out(SEARCH, ASK),
        "answered": out(SEARCH, answer="ContainerOp was removed in KFP v2."),
        "greeting": out(ASK),
        "empty": out(SEARCH, SEARCH),
        "blank-greeting": out(),
        "failed": out(error="connection refused"),
        "crashed": out(SEARCH, state="failed"),
    }
    monkeypatch.setattr(se, "MIN_ROUTING", 0.5)

    summary, rows = run_eval(monkeypatch, turns, no_call=("greeting", "blank-greeting"))
    # A failed request is an error, not an empty answer.
    assert (summary["asked_user"], summary["empty_answers"], summary["errors"]) == (2, 2, 1)
    # A crashed agent is neither: kagent answers the request with a failed task.
    assert summary["failed_tasks"] == 1 and [r["case"]["id"] for r in rows if r["failed"]] == ["crashed"]
    # Only the turn with an answer is judged; the three questions left without one count as a "no".
    assert summary["judged"] == 1 and summary["grounded"] == summary["answers"] == 0.25
    # Asking on a case that expects a plain reply is still a routing miss.
    assert summary["routing"] == round(5 / 7, 3)
    assert {r["case"]["id"] for r in rows if r["asked"]} == {"asked", "greeting"}
    log = capsys.readouterr().out
    assert f"asked the user instead of answering: {QUESTION}" in log
    assert re.search(r"^ +empty +ended without an answer$", log, re.M)
    assert re.search(r"^ +crashed +agent task failed$", log, re.M)


@pytest.mark.parametrize("turn", [out(SEARCH, ASK), out(SEARCH), out(state="failed")])
def test_answering_less_often_cannot_raise_the_grounded_score(monkeypatch, turn):
    def run(answered, unanswered):
        turns = {f"a{i}": out(SEARCH, answer="Use a container component.") for i in range(answered)}
        return run_eval(monkeypatch, turns | {f"u{i}": turn for i in range(unanswered)})[0]

    assert run(10, 0)["grounded"] == 1.0
    assert run(8, 2)["grounded"] == 0.8 and run(8, 2)["gates"]["grounded"]
    assert run(6, 4)["grounded"] == 0.6 and not run(6, 4)["passed"]
    assert run(0, 3)["grounded"] == 0.0 and not run(0, 3)["passed"]


def test_report_says_why_there_was_no_answer_instead_of_showing_a_dash():
    def row(cid, asked=None, failed=False, empty=False):
        judge = None if asked or failed or empty else {"grounded": "yes", "answers": "yes", "reason": ""}
        turn = {"case": {"id": cid}, "routing": True, "fidelity": True, "judge": judge, "out": out(SEARCH)}
        return turn | {"asked": asked, "failed": failed, "empty": empty}

    def side(*rows):
        keys = ("routing", "query_fidelity", "grounded", "answers", "latency_p50_s", "latency_p95_s")
        gates = {"min_routing": 0.85, "min_grounded": 0.65}
        summary = dict.fromkeys(keys, 1.0) | {"run": "r", "cases": 3, "errors": 0, "passed": True, "gates": gates}
        summary |= {"asked_user": sum(bool(r["asked"]) for r in rows)}
        summary |= {"failed_tasks": sum(r["failed"] for r in rows), "empty_answers": sum(r["empty"] for r in rows)}
        return {"summary": summary, "rows": rows, "recorded": {}}

    main = side(row("dbg-containerop"), row("dbg-deploymentmode"), row("dbg-external-mysql"))
    cand = side(
        row("dbg-containerop", asked="Which `kfp` version, @team?"),
        row("dbg-deploymentmode", empty=True),
        row("dbg-external-mysql", failed=True),
    )
    text = pr_eval.render("304", "5556b5f1", "b506c14", main, cand, "")
    assert "| Asked the user instead of answering | 0 | 1 | +1.00 |" in text
    assert "| Agent task failed | 0 | 1 | +1.00 |" in text
    assert "| Ended without an answer | 0 | 1 | +1.00 |" in text
    assert "routing ok, grounded – (agent task failed)" in text
    assert "routing ok, grounded – (ended without an answer)" in text
    line = next(x for x in text.splitlines() if x.startswith("| `dbg-containerop`"))
    assert "routing ok, grounded – (asked the user instead of answering)" in line
    # The question is model text: same escaping as the judge's reasons.
    assert "asked: Which 'kfp' version, @\u200bteam?" in line
    assert "3 case(s) got worse" in text
