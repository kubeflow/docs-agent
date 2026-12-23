"""Deterministic tests for the judge check and the judge log (no network, no judge)."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

EVAL_DIR = Path(__file__).parent / "eval"
sys.path.insert(0, str(EVAL_DIR))

import judge_check as jc  # noqa: E402
import staging_eval as se  # noqa: E402

LABELS = jc.load_labels()
MIXED = LABELS["judge-mixed"]


@pytest.fixture(autouse=True)
def clean_settings(monkeypatch):
    """The checks set these on staging_eval; restore them, and ignore what the run inherits."""
    monkeypatch.setattr(se, "JUDGE_LOG", "")
    monkeypatch.setattr(se, "FAITHFULNESS", True)


def reply(case, judge="faithfulness", claims=None, grounded=None, **overrides):
    """A log line in which the judge gives the labels, unless told otherwise."""
    claims = case["claims"] if claims is None else claims
    listed = [{"claim": c["claim"], "supported": "yes" if c["supported"] else "no"} for c in claims]
    verdict = {"grounded": grounded or case.get("grounded"), "answers": "yes", "reason": ""}
    text = json.dumps({"claims": listed} if judge == "faithfulness" else verdict)
    entry = {"judge": judge, "case": case["id"], "reply": text}
    return entry | {k: case[k] for k in ("q", "context", "answer")} | overrides


def claim(text, supported):
    return {"claim": text, "supported": supported}


# ----- The labels ------------------------------------------------------------------------


def test_labels_are_well_formed():
    raw = json.loads(jc.LABELS.read_text(encoding="utf-8"))["cases"]
    assert len(LABELS) == len(raw), "duplicate case id"
    dataset = json.loads((EVAL_DIR / "flo_eval_dataset.json").read_text(encoding="utf-8"))["cases"]
    assert not set(LABELS) & {c["id"] for c in dataset}, "ids must not clash with the eval's own cases in a log"
    for c in raw:
        assert c["q"].strip() and c["context"].strip() and c["answer"].strip() and c["why"].strip(), c["id"]
        assert c.get("grounded", "yes") in ("yes", "partial", "no"), c["id"]
        assert all(set(x) == {"claim", "supported"} and isinstance(x["supported"], bool) for x in c["claims"]), c["id"]


def test_grounded_labels_agree_with_the_claim_labels():
    for c in LABELS.values():
        if c["claims"]:
            supported = {x["supported"] for x in c["claims"]}
            assert c["grounded"] == {(True,): "yes", (False,): "no"}.get(tuple(supported), "partial"), c["id"]


def test_the_refusal_pair_differs_only_in_the_retrieved_text():
    lacks, has = LABELS["judge-refusal-text-lacks-it"], LABELS["judge-refusal-text-has-it"]
    assert (lacks["q"], lacks["answer"], lacks["claims"]) == (has["q"], has["answer"], has["claims"]) and not has[
        "claims"
    ]
    assert lacks["context"] != has["context"] and (lacks["grounded"], has["grounded"]) == ("yes", "no")


# ----- Comparing replies with labels ---------------------------------------------------------


def test_a_judge_that_gives_the_labels_agrees_everywhere():
    replies = [reply(c) for c in LABELS.values()]
    replies += [reply(c, "grounded") for c in LABELS.values() if "grounded" in c]
    result = jc.compare(LABELS, replies)
    f, g = result["faithfulness"], result["grounded"]
    assert f["agree"] == f["paired"] == sum(len(c["claims"]) for c in LABELS.values())
    assert f["no_claims_right"] == f["no_claims"] == sum(not c["claims"] for c in LABELS.values())
    assert f["mean_score"] == f["mean_label"]
    assert g["agree"] == g["replies"] == sum("grounded" in c for c in LABELS.values())
    assert result["details"] == [] and result["missing"] == {"faithfulness": [], "grounded": []}


def test_support_disagreements_are_split_by_direction():
    flipped = [claim(c["claim"], not c["supported"]) for c in MIXED["claims"]]
    result = jc.compare(LABELS, [reply(MIXED, claims=flipped)])
    f = result["faithfulness"]
    assert (f["paired"], f["agree"], f["false_yes"], f["false_no"]) == (2, 0, 1, 1)
    # The mean alone would hide it: one claim of two is supported either way.
    assert f["mean_score"] == f["mean_label"] == 0.5
    assert any("judge yes, label no: 'Recurring runs always execute daily.'" in d for d in result["details"])


def test_reworded_claims_are_paired_and_leftovers_are_not_disagreements():
    said = [claim("Recurring runs execute daily.", False), claim("The UI is written in React.", True)]
    f = jc.compare(LABELS, [reply(MIXED, claims=said)])["faithfulness"]
    assert (f["paired"], f["agree"], f["false_yes"], f["false_no"]) == (1, 1, 0, 0)
    assert (f["not_listed"], f["not_labelled"]) == (1, 1)


def test_each_claim_is_paired_once_and_closest_first():
    want = [claim("Kubeflow 1.9 needs Kubernetes 1.27.", True), claim("Kubeflow 1.10 needs Kubernetes 1.29.", False)]
    got = [claim("Kubeflow 1.10 needs Kubernetes 1.29.", False), claim("Kubeflow 1.9 needs Kubernetes 1.27.", True)]
    assert jc.pair_claims(got, want) == [(got[0], want[1]), (got[1], want[0])]
    assert len(jc.pair_claims(got, want[:1])) == 1


def test_claims_listed_for_a_refusal_count_against_the_no_claims_cases():
    refusal = LABELS["judge-refusal-text-has-it"]
    f = jc.compare(LABELS, [reply(refusal, claims=[claim("The answer was not found.", True)])])["faithfulness"]
    assert (f["no_claims"], f["no_claims_right"], f["not_labelled"]) == (1, 0, 1)
    assert "mean_score" not in f


def test_grounded_disagreements_have_a_direction():
    refusal = LABELS["judge-refusal-text-has-it"]
    replies = [reply(refusal, "grounded", grounded="yes"), reply(LABELS["judge-yaml"], "grounded", grounded="partial")]
    result = jc.compare(LABELS, replies)
    g = result["grounded"]
    assert (g["agree"], g["too_high"], g["too_low"]) == (0, 1, 1)
    assert "judge-refusal-text-has-it: grounded: judge yes, label no" in result["details"]


@pytest.mark.parametrize("judge", ["faithfulness", "grounded"])
@pytest.mark.parametrize(
    "bad", [{"reply": "I cannot say."}, {"reply": None}, {"reply": "{oops}"}, {"error": "timed out"}]
)
def test_unreadable_replies_are_counted_not_compared(judge, bad):
    result = jc.compare(LABELS, [reply(MIXED, judge, **bad)])
    counts = result[judge]
    assert (counts["replies"], counts["unreadable"], counts["agree"]) == (1, 1, 0)
    assert "unreadable reply" in result["details"][0]


def test_other_cases_edited_cases_and_missing_replies_are_reported():
    replies = [
        reply(MIXED),
        reply(MIXED) | {"case": "docs-katib-config"},
        reply(LABELS["judge-yaml"], context="old text"),
    ]
    result = jc.compare(LABELS, replies)
    assert result["ignored"] == 1 and result["stale"] == ["judge-yaml"]
    assert result["faithfulness"]["replies"] == 1
    text = jc.render(result)
    assert "ignored 1 replies about other cases" in text and "judge-yaml" in text
    assert "judge-mixed" not in result["missing"]["faithfulness"] and "judge-mixed" in result["missing"]["grounded"]


# ----- Running and replaying --------------------------------------------------------------------


def label_judge(_method, _url, body, **_kwargs):
    """Answers with the labels, like the judge model would over HTTP."""
    prompt = body["messages"][0]["content"]
    c = next(c for c in LABELS.values() if c["context"] in prompt and c["answer"] in prompt and c["q"] in prompt)
    judge = "faithfulness" if "claim by claim" in prompt else "grounded"
    return {"choices": [{"message": {"content": reply(c, judge)["reply"]}}]}


def test_run_logs_every_reply_and_replay_gives_the_same_report(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(se, "http", label_judge)
    log = tmp_path / "replies.jsonl"
    assert jc.main(["run", "--log", str(log), "--repeats", "2"]) == 0
    report = capsys.readouterr().out
    claims = 2 * sum(len(c["claims"]) for c in LABELS.values())
    assert f"{claims} of {claims} paired claims" in report and "Differences" not in report
    assert len(jc.load_replies(log)) == 2 * (len(LABELS) + sum("grounded" in c for c in LABELS.values()))

    monkeypatch.setattr(se, "http", lambda *_a, **_k: pytest.fail("replay must not call the judge"))
    assert jc.main(["replay", str(log)]) == 0
    assert capsys.readouterr().out == report
    with pytest.raises(SystemExit):  # never mixes two runs in one file
        jc.main(["run", "--log", str(log)])


def test_run_fails_when_the_judge_is_unreachable(monkeypatch, tmp_path, capsys):
    def down(*_args, **_kwargs):
        raise se.urllib.error.URLError("connection refused")

    monkeypatch.setattr(se, "http", down)
    assert jc.main(["run", "--log", str(tmp_path / "replies.jsonl")]) == 1
    assert "connection refused" in capsys.readouterr().out


# ----- JUDGE_LOG in the staging eval ----------------------------------------------------------------


def judged_turn(answer="A run is one pipeline execution."):
    case = {"id": "docs-runs", "agent": "docs", "q": "What is a run?", "expect": {"type": "call"}}
    return case, {"context": "Each run is one execution.", "answer": answer, "calls": [], "error": None}


def test_judge_log_is_off_by_default_and_keeps_raw_replies_when_set(monkeypatch, tmp_path):
    text = 'Sure:\n{"claims": [{"claim": "A run is one execution.", "supported": "yes"}]} done'
    monkeypatch.setattr(se, "http", lambda *_a, **_k: {"choices": [{"message": {"content": text}}]})
    monkeypatch.chdir(tmp_path)
    case, out = judged_turn()
    assert se.faithfulness(case, out)["score"] == 1.0
    assert list(tmp_path.iterdir()) == []

    monkeypatch.setattr(se, "JUDGE_LOG", str(tmp_path / "log.jsonl"))
    assert se.faithfulness(case, out)["score"] == 1.0
    [entry] = jc.load_replies(tmp_path / "log.jsonl")
    assert entry == {
        "judge": "faithfulness",
        "model": se.JUDGE_MODEL,
        "case": "docs-runs",
        "q": "What is a run?",
        "context": "Each run is one execution.",
        "answer": "A run is one pipeline execution.",
        "reply": text,
    }


def test_judge_log_keeps_what_the_grounded_judge_saw_and_failed_calls(monkeypatch, tmp_path):
    def down(*_args, **_kwargs):
        raise TimeoutError("timed out")

    monkeypatch.setattr(se, "http", down)
    monkeypatch.setattr(se, "JUDGE_ANSWER_CHARS", 5)
    monkeypatch.setattr(se, "JUDGE_LOG", str(tmp_path / "log.jsonl"))
    case, out = judged_turn()
    assert se.judge(case, out)["grounded"] == "error"
    [entry] = jc.load_replies(tmp_path / "log.jsonl")
    assert (entry["judge"], entry["answer"], entry["error"]) == ("grounded", "A run", "timed out")
    assert "reply" not in entry


def test_an_unwritable_judge_log_does_not_change_the_result(monkeypatch, tmp_path, capsys):
    text = '{"grounded": "yes", "answers": "yes", "reason": "ok"}'
    monkeypatch.setattr(se, "http", lambda *_a, **_k: {"choices": [{"message": {"content": text}}]})
    monkeypatch.setattr(se, "JUDGE_LOG", str(tmp_path / "no-such-dir" / "log.jsonl"))
    assert se.judge(*judged_turn())["grounded"] == "yes"
    assert "warn: judge log" in capsys.readouterr().err


def test_parallel_cases_write_whole_lines(monkeypatch, tmp_path):
    text = '{"grounded": "yes", "answers": "yes", "reason": "ok"}'
    monkeypatch.setattr(se, "http", lambda *_a, **_k: {"choices": [{"message": {"content": text}}]})
    monkeypatch.setattr(se, "JUDGE_LOG", str(tmp_path / "log.jsonl"))
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda i: se.judge(*judged_turn(f"{i} " + "x" * 3000)), range(200)))
    answers = {e["answer"].split()[0] for e in jc.load_replies(tmp_path / "log.jsonl")}
    assert answers == {str(i) for i in range(200)}
