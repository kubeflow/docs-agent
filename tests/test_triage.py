"""Unit tests for the routing logic of tests/feedback/triage.py (no network)."""

import importlib.util
from pathlib import Path

_PATH = Path(__file__).resolve().parent / "feedback" / "triage.py"
_spec = importlib.util.spec_from_file_location("triage", _PATH)
triage = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(triage)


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


def _stub_diagnosis(monkeypatch, probe_result):
    trace = {"question": "How do I set Katib trial limits?", "answer": "", "chunks": [], "tool_calls": [{"tool": "x"}]}
    monkeypatch.setattr(triage, "extract", lambda trace_id: trace)
    monkeypatch.setattr(triage, "probe", lambda question: probe_result)
    monkeypatch.setattr(triage, "relevant", lambda question, chunks: [])
    monkeypatch.setattr(triage, "answer_check", lambda question, answer, chunks: {})


def test_budget_excluded_probe_is_a_retrieval_problem(monkeypatch):
    _stub_diagnosis(monkeypatch, {"docs": [], "issues": [], "docs_budget_excluded": True})

    d = triage.diagnose("t1")

    assert d["layer"] == "retrieval"
    assert triage.owner(d) == "kubeflow/docs-agent"


def test_empty_probe_is_still_a_content_gap(monkeypatch):
    _stub_diagnosis(monkeypatch, {"docs": [], "issues": []})

    assert triage.diagnose("t1")["layer"].startswith("content_gap")


def test_probe_flags_budget_excluded_docs_reply(monkeypatch):
    # Same wording as BUDGET_EXCLUDED_MESSAGE in mcp-server/server.py; test_mcp_server
    # checks that the message keeps the prefix and phrase that triage matches on.
    message = (
        "Search found 3 matching document(s), but every passage was too long "
        "for the context budget, so none are included. Try a more specific query."
    )

    def fake_post(body, session):
        if body.get("method") != "tools/call":
            return {}, "sid"
        text = message if body["params"]["name"] == "search_kubeflow_docs" else ""
        return {"result": {"content": [{"type": "text", "text": text}]}}, "sid"

    monkeypatch.setattr(triage, "_mcp_post", fake_post)

    assert triage.probe("q").get("docs_budget_excluded") is True
