"""Deterministic tests for the pre-merge PR eval (comparison, readiness, report)."""

import os
import signal
import sys
import threading
import time
from pathlib import Path

import pytest

EVAL_DIR = Path(__file__).parent / "eval"
sys.path.insert(0, str(EVAL_DIR))

import pr_eval  # noqa: E402


def row(cid, routing=True, grounded="yes", error=None, tools=("search_kubeflow_docs",), reason="", fidelity=None):
    return {
        "case": {"id": cid},
        "routing": routing,
        "fidelity": fidelity,
        "judge": {"grounded": grounded, "answers": "yes", "reason": reason} if grounded is not None else None,
        "out": {"error": error, "calls": [{"name": t, "args": {}} for t in tools]},
    }


def summary(**overrides):
    base = {
        "run": "abc1234 20261017",
        "cases": 3,
        "errors": 0,
        "routing": 1.0,
        "query_fidelity": 1.0,
        "grounded": 1.0,
        "answers": 1.0,
        "latency_p50_s": 5.0,
        "latency_p95_s": 9.0,
        "passed": True,
        "gates": {"min_routing": 0.85, "min_grounded": 0.65},
    }
    return base | overrides


def deployment(name, tag="pr-7-abcdef12", replicas=1, available=1, updated=1, generation=2, observed=2, uid="u1"):
    return {
        "metadata": {"name": name, "uid": uid, "generation": generation},
        "spec": {
            "replicas": replicas,
            "template": {"spec": {"containers": [{"image": f"ghcr.io/kubeflow/{name}:{tag}"}]}},
        },
        "status": {
            "replicas": replicas,
            "availableReplicas": available,
            "updatedReplicas": updated,
            "observedGeneration": observed,
        },
    }


def ready_preview():
    return [
        deployment("mcp-kubeflow-docs"),
        deployment("kubeflow-docs-agent", tag="0.7"),
        deployment("kubeflow-debug-agent", tag="0.7"),
    ]


def test_compare_finds_regressions_and_improvements():
    base = [row("a"), row("b", grounded="partial"), row("c"), row("d")]
    pr = [row("a", routing=False), row("b"), row("c"), row("d", error="timeout")]
    diff = pr_eval.compare(base, pr)
    assert diff["worse"] == ["a", "d"]
    assert diff["better"] == ["b"]


def test_cases_missing_from_main_are_not_compared():
    diff = pr_eval.compare([row("a")], [row("a"), row("new", routing=False)])
    assert diff["worse"] == [] and diff["better"] == []


def test_preview_waits_for_the_pr_image(monkeypatch):
    monkeypatch.setattr(pr_eval, "EXPECTED_TAG", "pr-7-abcdef12")
    deps = ready_preview()
    assert pr_eval.preview_problem(deps) is None
    deps[0] = deployment("mcp-kubeflow-docs", tag="pr-6-00000000")
    assert "waiting for pr-7-abcdef12" in pr_eval.preview_problem(deps)


def test_preview_waits_for_rollout_and_agents(monkeypatch):
    monkeypatch.setattr(pr_eval, "EXPECTED_TAG", "pr-7-abcdef12")
    rolling = ready_preview()
    rolling[1] = deployment("kubeflow-docs-agent", tag="0.7", observed=1)
    assert "rolling out" in pr_eval.preview_problem(rolling)
    assert "kubeflow-debug-agent" in pr_eval.preview_problem(ready_preview()[:2])


def test_report_shows_deltas_gates_and_changed_cases(monkeypatch):
    monkeypatch.setattr(pr_eval, "LANGFUSE_UI", "https://langfuse.example.org")
    base = {"summary": summary(), "rows": [row("a"), row("b")], "recorded": {}}
    cand = {
        "summary": summary(routing=0.5, grounded=0.5, passed=False),
        "rows": [row("a", routing=False, tools=(), reason="answered without searching"), row("b")],
        "recorded": {"dataset_id": "ds1", "items": {"a": {"trace": "t1", "agent_trace": "at1"}}},
    }
    text = pr_eval.render("7", "abcdef1234567", "1234567", base, cand, "proj1")
    assert text.startswith(pr_eval.MARKER)
    assert "| Tool routing | 1.00 | 0.50 | -0.50 |" in text
    assert "❌ fail" in text
    assert "1 case(s) got worse, 0 got better" in text
    assert "routing ✗ (no tool)" in text
    assert "https://langfuse.example.org/project/proj1/traces/at1" in text
    assert "answered without searching" in text


def test_posting_is_best_effort(monkeypatch, capsys):
    monkeypatch.setattr(pr_eval, "GITHUB_TOKEN", "")
    pr_eval.comment("report")
    assert "report" in capsys.readouterr().out

    def rejected(*_args, **_kwargs):
        raise pr_eval.urllib.error.HTTPError("u", 403, "Forbidden", {}, None)

    monkeypatch.setattr(pr_eval, "GITHUB_TOKEN", "bad")
    monkeypatch.setattr(pr_eval, "github", rejected)
    pr_eval.comment("report")  # must not raise
    pr_eval.release_preview()  # must not raise
    assert "report not posted" in capsys.readouterr().err


def test_image_tag_ignores_registry_ports():
    assert pr_eval.image_tag(deployment("x", tag="pr-1-aaaa")) == "pr-1-aaaa"
    d = deployment("x")
    d["spec"]["template"]["spec"]["containers"][0]["image"] = "registry:5000/x"
    assert pr_eval.image_tag(d) == ""


def test_judge_reasons_cannot_ping_or_embed():
    text = pr_eval.plain("Fine <img src=x> ![p](http://e/x.png) cc @maintainer | `x`")
    assert "<" not in text and "![" not in text and "](" not in text
    assert "@maintainer" not in text and "@​maintainer" in text
    assert "\\|" in text and "`" not in text


def test_lost_query_terms_count_as_worse():
    diff = pr_eval.compare([row("a", fidelity=True)], [row("a", fidelity=False)])
    assert diff["worse"] == ["a"]
    assert "query lost key terms" in pr_eval.describe(diff["pr"]["a"])


def test_report_lists_only_changed_cases_with_both_traces(monkeypatch):
    monkeypatch.setattr(pr_eval, "LANGFUSE_UI", "https://langfuse.example.org")
    items = lambda suffix: {c: {"trace": "t", "agent_trace": f"{c}-{suffix}"} for c in ("a", "b")}  # noqa: E731
    base = {
        "summary": summary(),
        "rows": [row("a"), row("b")],
        "recorded": {"dataset_id": "ds1", "items": items("main")},
    }
    cand = {
        "summary": summary(cases=2),
        "rows": [row("a", grounded="partial"), row("b")],
        "recorded": {"dataset_id": "ds1", "items": items("pr")},
    }
    text = pr_eval.render("7", "abcdef12", "1234567", base, cand, "proj1")
    assert "Got worse (1)" in text
    assert "All cases" not in text
    assert "[main](https://langfuse.example.org/project/proj1/traces/a-main)" in text
    assert "[this PR](https://langfuse.example.org/project/proj1/traces/a-pr)" in text
    # Unchanged cases are not listed.
    assert "`b`" not in text and "b-pr" not in text
    assert "weak evidence" in text


def test_report_marks_cases_that_are_unstable_on_main():
    base = {"summary": summary(), "rows": [row("a"), row("b"), row("c")]}
    repeat = {"summary": summary(grounded=0.67), "rows": [row("a", grounded="partial"), row("b"), row("c")]}
    cand = {"summary": summary(), "rows": [row("a", grounded="no"), row("b", grounded="no"), row("c")]}
    text = pr_eval.render("7", "abcdef12", "1234567", base, cand, "", repeat)
    assert "**main vs main:** 1 case(s) changed between two runs of main (grounded 1.00 and 0.67)" in text
    assert "| `a` ⚠️ |" in text
    assert "| `b` |" in text
    assert "main vs main" not in pr_eval.render("7", "abcdef12", "1234567", base, cand, "")


def run_main(monkeypatch, repeat, snapshots=("s", "s", "s")):
    """main() with a fake cluster; returns the posted comments and the namespaces evaluated."""
    order, posted, snaps = [], [], iter(snapshots)

    def evaluate(ns, _rev, run_prefix="", stop_at=None):
        order.append(ns)
        if stop_at is not None:
            return repeat()
        return {"summary": summary(), "rows": [row("a")], "recorded": {}}

    for name, value in {
        "PR_NUMBER": "7",
        "HEAD_SHA": "abcdef12",
        "REPEAT_MAIN": repeat is not None,
        "STARTED": time.time(),
        "wait_for_preview": lambda: None,
        "baseline_revision": lambda: "1234567",
        "baseline_snapshot": lambda: next(snaps),
        "langfuse_project_id": lambda: "",
        "release_preview": lambda: None,
        "comment": posted.append,
    }.items():
        monkeypatch.setattr(pr_eval, name, value)
    monkeypatch.setattr(pr_eval.se, "ENVIRONMENT", "staging")
    monkeypatch.setattr(pr_eval.se, "PUBLIC_TRACES", False)
    monkeypatch.setattr(pr_eval.se, "evaluate", evaluate)
    handler = signal.getsignal(signal.SIGTERM)
    try:
        assert pr_eval.main() == 0
    finally:
        signal.signal(signal.SIGTERM, handler)
    assert len(posted) == 1 and "### Flo eval: #7" in posted[0]
    return posted[0], order


def join_workers():
    """A released second run must end before the next test patches the module again."""
    for thread in threading.enumerate():
        if thread.daemon and thread is not threading.current_thread():
            thread.join(10)
            assert not thread.is_alive()


def second_run():
    return {"summary": summary(), "rows": [row("a", grounded="partial")], "recorded": {}}


def test_main_is_repeated_last_and_only_when_asked(monkeypatch):
    text, order = run_main(monkeypatch, second_run)
    assert order == [pr_eval.BASELINE_NS, pr_eval.PREVIEW_NS, pr_eval.BASELINE_NS]
    assert "**main vs main:** 1 case(s) changed" in text
    text, order = run_main(monkeypatch, None)
    assert order == [pr_eval.BASELINE_NS, pr_eval.PREVIEW_NS]
    assert "main vs main" not in text


def test_report_survives_a_failed_second_run(monkeypatch):
    def broken():
        raise OSError("agents down")

    text, _ = run_main(monkeypatch, broken)
    assert "main vs main" not in text


def test_report_survives_the_job_deadline(monkeypatch):
    release = threading.Event()

    def killed():  # Kubernetes sends SIGTERM while a request is in flight
        os.kill(os.getpid(), signal.SIGTERM)
        release.wait(30)
        return second_run()

    start = time.time()
    try:
        text, _ = run_main(monkeypatch, killed)
    finally:
        release.set()
        join_workers()
    assert "main vs main" not in text and time.time() - start < 10


def test_report_survives_the_job_deadline_during_the_staging_check(monkeypatch):
    def snapshots():
        yield "s"
        os.kill(os.getpid(), signal.SIGTERM)
        yield "s"

    text, _ = run_main(monkeypatch, second_run, snapshots())
    assert "main vs main" not in text


def test_report_survives_the_job_deadline_after_the_second_run(monkeypatch):
    render = pr_eval.render

    def killed_while_rendering(*args):
        os.kill(os.getpid(), signal.SIGTERM)
        return render(*args)

    monkeypatch.setattr(pr_eval, "render", killed_while_rendering)
    text, _ = run_main(monkeypatch, second_run)
    assert "**main vs main:** 1 case(s) changed" in text


def test_no_second_run_past_the_cutoff(monkeypatch):
    monkeypatch.setattr(pr_eval, "JOB_TIMEOUT", pr_eval.REPORT_RESERVE - 1)
    text, order = run_main(monkeypatch, second_run)
    assert "main vs main" not in text and len(order) == 2


def test_failed_measurements_are_not_unstable():
    first = [row("a"), row("b"), row("c"), row("d"), row("e", grounded=None)]
    second = [
        row("a", error="timeout"),
        row("b", grounded="error"),
        row("c", grounded=""),  # the judge did not answer with JSON
        row("d", grounded="partial"),
        row("e", grounded=None, routing=False),
    ]
    assert pr_eval.unstable_cases(first, second) == {"d", "e"}
    assert pr_eval.unstable_cases(second, first) == {"d", "e"}


def test_report_does_not_wait_for_a_stuck_request(monkeypatch):
    release = threading.Event()
    monkeypatch.setattr(pr_eval, "JOB_TIMEOUT", pr_eval.REPORT_RESERVE + 1)
    start = time.time()
    try:
        text, _ = run_main(monkeypatch, lambda: release.wait(30) and second_run())
    finally:
        release.set()
        join_workers()
    assert "main vs main" not in text and time.time() - start < 10


@pytest.mark.parametrize("snapshots, runs", [((None,), 2), (("s", "new"), 2), (("s", "s", "new"), 3)])
def test_runs_of_different_deployments_are_not_compared(monkeypatch, snapshots, runs):
    text, order = run_main(monkeypatch, second_run, snapshots)
    assert "main vs main" not in text and len(order) == runs


def test_baseline_snapshot_needs_a_settled_staging(monkeypatch):
    deps = ready_preview()
    monkeypatch.setattr(pr_eval, "kube_get", lambda _path: {"items": deps})
    first = pr_eval.baseline_snapshot()
    assert first == pr_eval.baseline_snapshot() and len(first) == 3
    deps[1] = deployment("kubeflow-docs-agent", tag="0.7", generation=3, observed=3)
    assert pr_eval.baseline_snapshot() not in (None, first)
    deps[1] = deployment("kubeflow-docs-agent", tag="0.7", uid="recreated")
    assert pr_eval.baseline_snapshot() not in (None, first)
    deps[1] = deployment("kubeflow-docs-agent", tag="0.7", observed=1)
    assert pr_eval.baseline_snapshot() is None
    del deps[1]
    assert pr_eval.baseline_snapshot() is None
    monkeypatch.setattr(pr_eval, "kube_get", lambda _path: None)
    assert pr_eval.baseline_snapshot() is None


def test_optional_run_stops_starting_cases_and_records_nothing(monkeypatch):
    asked, recorded = [], []
    case = {"id": "a", "agent": "docs", "q": "hi", "group": "g", "expect": {"type": "no_call"}}
    out = {"error": None, "calls": [], "context": "", "answer": "hi", "latency": 1.0}
    monkeypatch.setattr(pr_eval.se, "load_cases", lambda: [case | {"id": c} for c in "abcdef"])
    monkeypatch.setattr(pr_eval.se, "git_context", lambda _r: {"sha": "1", "pr": None, "author": None, "url": None})
    monkeypatch.setattr(pr_eval.se, "ask", lambda c, *_: asked.append(c["id"]) or out)
    monkeypatch.setattr(pr_eval.se, "record", lambda *_: recorded.append(1) or {})
    with pytest.raises(TimeoutError):
        pr_eval.se.evaluate("ns", "1", stop_at=pr_eval.time.time() - 1)
    assert asked == []
    assert len(pr_eval.se.evaluate("ns", "1", stop_at=pr_eval.time.time() + 60)["rows"]) == 6
    assert recorded == []
    pr_eval.se.evaluate("ns", "1")
    assert recorded == [1]
