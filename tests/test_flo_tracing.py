"""Tests for MCP tracing (docs-agent-mcp/mcp-server/flo_tracing.py). No Langfuse needed."""

import asyncio
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

sys.modules.setdefault("pymilvus", MagicMock())
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "docs-agent-mcp" / "mcp-server"))

import flo_tracing  # noqa: E402


@pytest.fixture
def recorder(monkeypatch):
    calls = []

    class Obs:
        def update(self, output):
            calls[-1]["output"] = output

    def start(**kwargs):
        calls.append(kwargs)
        cm = MagicMock()
        cm.__enter__.return_value = Obs()
        return cm

    monkeypatch.setattr(flo_tracing, "_client", lambda: MagicMock(start_as_current_observation=start))
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-test")
    return calls


def test_disabled_without_keys_is_a_plain_call(monkeypatch):
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)

    @flo_tracing.traced("tool", inputs=("q",))
    def f(q, n=1):
        return q * n

    assert f("ab", n=2) == "abab"


def test_records_selected_inputs_and_output(recorder):
    @flo_tracing.traced(
        "retriever", inputs=("query", "top_k"), output=lambda hits: {"hit_count": len(hits), "query": "secret"}
    )
    def search(collection, query, top_k=5, output_fields=None):
        return [{"distance": 0.9}, {"distance": 0.5}]

    assert len(search("docs", "katib", top_k=3, output_fields=["a"])) == 2
    assert recorder == [
        {
            "as_type": "retriever",
            "name": "search",
            "input": {"top_k": 3},
            "output": {"hit_count": 2},
        }
    ]


def test_output_errors_never_break_the_call(recorder):
    @flo_tracing.traced("tool", inputs=(), output=lambda r: 1 / 0)
    def f():
        return "ok"

    assert f() == "ok"


def test_retriever_output_summary():
    hits = [{"id": 1, "distance": 0.8, "entity": {"content_text": "x"}}, {"entity": {"score": 0.4}}, {"id": 3}]
    out = flo_tracing.retriever_output(hits, mode="hybrid", intent="howto")
    assert out == {"hit_count": 3, "top_scores": [0.8, 0.4], "mode": "hybrid", "intent": "howto"}


def test_rerank_span_records_counts_not_bodies(recorder, monkeypatch):
    import reranker_client

    monkeypatch.setenv("RERANKER_URL", "http://reranker.test/rerank")
    response = MagicMock()
    response.json.return_value = [{"index": 1, "score": 0.9}, {"index": 0, "score": 0.2}]
    monkeypatch.setattr(reranker_client.requests, "post", lambda *a, **k: response)
    hits = [
        {"distance": 3.0, "entity": {"content_text": "a" * 400}},
        {"distance": 1.0, "entity": {"content_text": "b"}},
    ]

    reranker_client.rerank_hits("katib", hits)

    (call,) = recorder
    assert (call["type"], call["name"]) == ("span", "rerank_hits")
    assert call["input"] == {"query": "katib"}
    assert call["output"] == {"hit_count": 2, "reranked_count": 2, "fell_back": False}


def test_rerank_span_flags_fallback(recorder, monkeypatch):
    import reranker_client

    monkeypatch.setenv("RERANKER_URL", "http://reranker.test/rerank")

    def down(*a, **k):
        raise reranker_client.requests.ConnectionError("down")

    monkeypatch.setattr(reranker_client.requests, "post", down)
    reranker_client.rerank_hits("katib", [{"distance": 1.0, "entity": {"content_text": "x"}}])

    assert recorder[0]["output"] == {"hit_count": 1, "reranked_count": 0, "fell_back": True}


def test_compress_span_records_chars_out(recorder):
    import compressor

    hits = [{"entity": {"content_text": f"Sentence {i} about Kubeflow Pipelines. " * 20}} for i in range(3)]
    out = compressor.compress_hits("pipelines", hits, 500)

    (call,) = recorder
    assert (call["type"], call["name"]) == ("span", "compress_hits")
    assert call["input"] == {"query": "pipelines", "max_chars": 500}
    assert call["output"] == {
        "hit_count": len(out),
        "chars_out": sum(len(h["entity"]["content_text"]) for h in out),
    }


def test_mcp_tool_schemas_keep_their_parameters():
    import server

    async def tools():
        return {t.name: t for t in await server.mcp.list_tools()}

    listed = asyncio.run(tools())
    assert set(listed) == {
        "search_kubeflow_docs",
        "search_github_issues",
        "search_kubeflow_code",
        "list_github_issues",
        "docs_evidence",
        "issue_evidence",
        "code_evidence",
    }
    params = listed["search_kubeflow_code"].parameters["properties"]
    assert {"query", "top_k", "resource_kind", "repo"} <= set(params)


def test_tracing_exports_counts_and_catalog_names_only(recorder):
    @flo_tracing.traced("tool", inputs=("repo", "state", "query", "page", "filter_expr"))
    def tool(repo, state="secret", query="secret", page=1, filter_expr="secret"):
        return MagicMock(structured_content={"citations": [{"url": "secret"}] * 2, "retrieval": {"thread_count": 1}})

    tool("trainer", "secret", "secret", 2, "secret")
    tool("other/secret")
    assert "secret" not in repr(recorder)
    assert recorder[0]["input"] == {"repo": "kubeflow/trainer", "page": 2}
    assert recorder[1]["input"] == {}
    assert recorder[0]["output"] == {
        "thread_count": 1,
        "citation_count": 2,
        "source_count": 1,
        "status": "ok",
        "gap_count": 0,
    }


def test_exception_details_are_never_passed_to_sdk(monkeypatch):
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-test")
    client = MagicMock()
    monkeypatch.setattr(flo_tracing, "_client", lambda: client)
    with pytest.raises(RuntimeError, match="secret"):
        with flo_tracing.observe_embedding("embed", {"query": "secret"}, model="secret"):
            raise RuntimeError("secret")
    client.start_as_current_observation.return_value.__exit__.assert_called_once_with(None, None, None)
    assert "secret" not in repr(client.mock_calls)
