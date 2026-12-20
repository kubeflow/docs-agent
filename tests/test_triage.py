"""Unit tests for the routing logic of tests/feedback/triage.py (no network)."""

import datetime as dt
import importlib.util
from pathlib import Path
from unittest.mock import Mock

import pytest

_PATH = Path(__file__).resolve().parent / "feedback" / "triage.py"
_spec = importlib.util.spec_from_file_location("triage", _PATH)
triage = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(triage)


@pytest.mark.parametrize(
    ("turn", "expected"),
    [(0, "first"), (1, "second"), (2, "latest"), (3, None), (None, "latest"), (-1, None), (True, None), ("1", None)],
)
def test_session_vote_resolves_only_its_own_turn(monkeypatch, turn, expected):
    score = {"subject": {"kind": "session", "id": "ctx"}, "metadata": {"turn": turn}, "comment": "wrong SDK"}
    page = {
        "data": [
            {"traceId": "latest", "startTime": "10:03"},
            {"traceId": "first", "startTime": "10:02"},
            {"traceId": "second", "startTime": "10:01"},
        ],
        "meta": {"cursor": "older"},
    }
    older = {"data": [{"traceId": "first", "startTime": "10:00"}]}
    lf = Mock(side_effect=[{"data": [score]}, page, older])
    monkeypatch.setattr(triage, "lf_get", lf)
    votes = triage.thumbs_down(dt.datetime.min)
    assert votes == ([{"trace_id": expected, "comment": "wrong SDK", "at": ""}] if expected else [])
    if expected and turn is not None:
        assert lf.call_args.kwargs["cursor"] == "older"


def test_trace_vote_needs_no_session_lookup(monkeypatch):
    score = {"subject": {"kind": "trace", "id": "original"}, "metadata": {"turn": 2}}
    lf = Mock(return_value={"data": [score]})
    monkeypatch.setattr(triage, "lf_get", lf)
    assert triage.thumbs_down(dt.datetime.min)[0]["trace_id"] == "original"
    assert lf.call_count == 1
    assert lf.call_args.kwargs["fields"] == "subject,details"


def test_incomplete_history_does_not_produce_a_trace(monkeypatch):
    page = {"data": [{"traceId": "newest", "startTime": "10:00"}], "meta": {"cursor": "older"}}
    monkeypatch.setattr(triage, "lf_get", Mock(return_value=page))
    assert triage.trace_for_turn("ctx", 0) is None


def test_component_from_question_outweighs_sources():
    assert triage.guess_component("How do I set parallelTrialCount in Katib?", ["components/pipelines/x"]) == "katib"
    assert triage.guess_component("hello", []) == "general"


def test_owner_pipeline_layers_go_to_docs_agent():
    for layer in ("generation", "retrieval", "tool_routing", "agent_skipped_retrieval"):
        assert triage.owner({"layer": layer, "suggested_repo": "kubeflow/katib"}) == "kubeflow/docs-agent"


def test_owner_content_gaps_go_to_component_repo():
    assert triage.owner({"layer": "content_gap_hallucination", "suggested_repo": "kubeflow/katib"}) == "kubeflow/katib"
    assert triage.owner({"layer": "ok", "suggested_repo": "kubeflow/katib"}) == "-"


def test_split_chunks_and_sources():
    text = "### Result 1 [c1]\n**Source:** a.md\nbody\n### Result 2 [c2]\n**File:** b.yaml\n"
    chunks = triage.split_chunks(text)
    assert len(chunks) == 2 and triage.sources_of(chunks) == ["a.md", "b.yaml"]


def test_report_groups_by_owner():
    md = triage.report(
        [
            {
                "layer": "retrieval",
                "component": "katib",
                "suggested_repo": "kubeflow/katib",
                "question": "q1",
                "reason": "r",
                "trace_id": "t1",
                "comment": "",
            },
            {
                "layer": "content_gap_handled",
                "component": "kserve",
                "suggested_repo": "kserve/kserve",
                "question": "q2",
                "reason": "r",
                "trace_id": "t2",
                "comment": "missing",
            },
        ]
    )
    assert "## kubeflow/docs-agent" in md and "## kserve/kserve" in md and 'User said: "missing"' in md
