"""Unit tests for the routing logic of tests/feedback/triage.py (no network)."""

import importlib.util
from pathlib import Path

import pytest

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


def _mcp_replies(monkeypatch, result):
    """Make every MCP search return `result`; the session handshake succeeds."""

    def post(body, session):
        return ({"result": result} if body["method"] == "tools/call" else {}), "session"

    monkeypatch.setattr(triage, "_mcp_post", post)


FAILED_SEARCHES = [
    {"content": [{"type": "text", "text": "Search rejected: query exceeds the 512-character limit"}]},
    {"content": [{"type": "text", "text": "Search failed: Milvus search failed for kubeflow_docs: timeout"}]},
    {"content": [{"type": "text", "text": "Error calling tool 'search_kubeflow_docs': timeout"}], "isError": True},
]


@pytest.mark.parametrize("result", FAILED_SEARCHES)
def test_probe_reports_failed_searches(monkeypatch, result):
    _mcp_replies(monkeypatch, result)
    message = result["content"][0]["text"]
    assert triage.probe("q") == {"docs": [], "issues": [], "docs_error": message, "issues_error": message}


def test_probe_without_results_is_not_an_error(monkeypatch):
    _mcp_replies(monkeypatch, {"content": [{"type": "text", "text": "No results found for your query."}]})
    assert triage.probe("q") == {"docs": [], "issues": []}


def _diagnose(monkeypatch, probe):
    trace = {"question": "How do I tune with Katib?", "answer": "a", "tool_calls": [{"tool": "t"}], "chunks": []}
    monkeypatch.setattr(triage, "extract", lambda trace_id: trace)
    monkeypatch.setattr(triage, "probe", lambda question: probe)
    monkeypatch.setattr(triage, "judge", lambda prompt: {})
    return triage.diagnose("t1")


@pytest.mark.parametrize("key", ["init_error", "docs_error", "issues_error"])
def test_failed_probe_is_not_a_content_gap(monkeypatch, key):
    d = _diagnose(monkeypatch, {"docs": [], "issues": [], key: "timed out"})
    assert d["layer"] == "unknown" and "timed out" in d["reason"]
    assert triage.owner(d) == "-"


def test_empty_probe_is_a_content_gap(monkeypatch):
    d = _diagnose(monkeypatch, {"docs": [], "issues": []})
    assert d["layer"] == "content_gap_hallucination" and triage.owner(d) == "kubeflow/katib"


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
