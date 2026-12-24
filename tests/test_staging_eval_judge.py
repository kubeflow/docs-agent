"""Deterministic tests for the staging eval summary (no cluster, judge or network)."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent / "eval"))

import staging_eval  # noqa: E402


def case(cid):
    return {
        "id": cid,
        "q": f"question {cid}",
        "agent": "docs",
        "expect": {"type": "call", "tools": ["search_kubeflow_docs"]},
    }


def answer(case_, context_id, namespace=None):
    return {
        "answer": "An answer.",
        "context": "returned text",
        "calls": [{"name": "search_kubeflow_docs", "args": {"query": case_["q"]}}],
        "error": None,
        "latency": 1.0,
    }


@pytest.fixture
def run(monkeypatch):
    """Run evaluate() with a stubbed agent; verdicts maps case id to the judge's result."""

    def _run(verdicts, record=lambda *args, **kwargs: {}):
        monkeypatch.setattr(staging_eval, "load_cases", lambda: [case(cid) for cid in verdicts])
        monkeypatch.setattr(
            staging_eval, "git_context", lambda revision="": {"sha": "abc1234", "pr": "", "author": "", "url": ""}
        )
        monkeypatch.setattr(staging_eval, "record", record)
        monkeypatch.setattr(staging_eval, "ask", answer)
        monkeypatch.setattr(staging_eval, "judge", lambda case_, out: verdicts[case_["id"]])
        return staging_eval.evaluate("ns", "")["summary"]

    return _run


def verdict(grounded):
    return {"grounded": grounded, "answers": grounded, "reason": ""}


def test_failed_judge_calls_are_reported_and_not_counted_as_ungrounded(run):
    summary = run({"a": verdict("yes"), "b": verdict("yes"), "c": verdict("error"), "d": verdict("")})
    assert summary["judged"] == 2
    assert summary["judge_errors"] == 2
    assert summary["grounded"] == 1.0
    assert summary["gates"]["grounded"] is True


def test_ungrounded_verdicts_still_lower_the_grounded_rate(run):
    summary = run({"a": verdict("yes"), "b": verdict("no"), "c": verdict("partial"), "d": verdict("error")})
    assert summary["judged"] == 3
    assert summary["judge_errors"] == 1
    assert summary["grounded"] == pytest.approx(1 / 3, abs=1e-3)


def test_run_fails_when_too_many_judge_calls_fail(run):
    verdicts = {f"ok{i}": verdict("yes") for i in range(3)} | {f"err{i}": verdict("error") for i in range(47)}
    summary = run(verdicts)
    assert summary["grounded"] == 1.0
    assert summary["gates"]["grounded"] is True
    assert summary["gates"]["judge_errors"] is False
    assert summary["passed"] is False


def test_a_few_judge_errors_stay_within_the_floor(run):
    verdicts = {f"ok{i}": verdict("yes") for i in range(9)} | {"err": verdict("error")}
    summary = run(verdicts)
    assert summary["judge_errors"] == 1
    assert summary["gates"]["judge_errors"] is True
    assert summary["passed"] is True


def test_judge_error_floor_is_configurable(run, monkeypatch):
    monkeypatch.setattr(staging_eval, "MAX_JUDGE_ERRORS", 0.0)
    summary = run({f"ok{i}": verdict("yes") for i in range(9)} | {"err": verdict("error")})
    assert summary["gates"]["max_judge_errors"] == 0.0
    assert summary["passed"] is False


@pytest.mark.parametrize("limit, errors", [(0.29, 29), (0.57, 57), (0.1, 10)])
def test_a_run_exactly_at_the_judge_error_limit_passes(run, monkeypatch, limit, errors):
    monkeypatch.setattr(staging_eval, "MAX_JUDGE_ERRORS", limit)
    verdicts = {f"ok{i}": verdict("yes") for i in range(100 - errors)} | {
        f"err{i}": verdict("error") for i in range(errors)
    }
    summary = run(verdicts)
    assert summary["judge_error_rate"] == limit
    assert summary["gates"]["judge_errors"] is True


def test_one_error_over_the_limit_fails(run, monkeypatch):
    monkeypatch.setattr(staging_eval, "MAX_JUDGE_ERRORS", 0.29)
    verdicts = {f"ok{i}": verdict("yes") for i in range(70)} | {f"err{i}": verdict("error") for i in range(30)}
    assert run(verdicts)["gates"]["judge_errors"] is False


def test_recorded_run_reports_how_many_answers_were_judged(run):
    recorded = {}
    run(
        {"a": verdict("yes"), "b": verdict("error"), "c": verdict("error")},
        record=lambda name, meta, *args: recorded.update(meta) or {},
    )
    assert recorded["judged"] == 1
    assert recorded["judge_errors"] == 2
    assert "(1 judged, 2 judge errors)" in recorded["description"]


def test_split_judgements_ignores_cases_that_were_not_judged():
    rows = [{"judge": None}, {"judge": verdict("yes")}, {"judge": verdict("error")}]
    judged, errors = staging_eval.split_judgements(rows)
    assert judged == [verdict("yes")]
    assert errors == 1
