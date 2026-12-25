"""MCP server search path: mcp-server/milvus_search.py and the tools in server.py.

Milvus and the embeddings service are mocked; no network or live Milvus.
Routing and reranking rules are covered in test_intent_router.py.
"""

import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "docs-agent-mcp" / "mcp-server"))

try:
    import pymilvus  # noqa: F401
except ImportError:  # requirements-test.txt does not install pymilvus
    # Session-wide on purpose; test_docs_pipeline.py installs its own stub per test.
    sys.modules["pymilvus"] = MagicMock()

import milvus_search  # noqa: E402
import reranker_client  # noqa: E402
import server  # noqa: E402
from rag_collections import DENSE_DIM, DENSE_FIELD, SPARSE_FIELD  # noqa: E402

EMBEDDING = [0.1] * DENSE_DIM
FULL_SCHEMA = {"fields": [{"name": "id"}, {"name": DENSE_FIELD}, {"name": SPARSE_FIELD}, {"name": "release_date"}]}
DENSE_ONLY_SCHEMA = {"fields": [{"name": "id"}, {"name": DENSE_FIELD}]}
FIELDS = ["content_text", "citation_url"]


@pytest.fixture(autouse=True)
def no_external_services(monkeypatch):
    """Keep the reranker and Langfuse off, whatever the developer's environment sets."""
    monkeypatch.delenv("RERANKER_URL", raising=False)
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)


@pytest.fixture
def milvus(monkeypatch):
    """A mocked Milvus client with a hybrid-capable schema, and a fixed embedding."""
    client = MagicMock()
    client.describe_collection.return_value = FULL_SCHEMA
    client.search.return_value = [[]]
    client.hybrid_search.return_value = [[]]
    monkeypatch.setattr(milvus_search, "client", client)
    monkeypatch.setattr(milvus_search, "_schema_cache", {})
    monkeypatch.setattr(milvus_search, "embed_query", MagicMock(return_value=EMBEDDING))
    # Record pymilvus request/ranker construction as plain dicts so the tests
    # do not depend on whether the real pymilvus is installed.
    monkeypatch.setattr(milvus_search, "AnnSearchRequest", lambda **kw: kw)
    monkeypatch.setattr(milvus_search, "RRFRanker", lambda **kw: ("rrf", kw))
    monkeypatch.setattr(milvus_search, "WeightedRanker", lambda *a: ("weighted", a))
    return client


def docs_hit(hit_id, **entity):
    entity.setdefault("content_text", f"chunk {hit_id}")
    entity.setdefault("citation_url", f"https://www.kubeflow.org/docs/{hit_id}/")
    return {"id": hit_id, "distance": 0.5, "entity": entity}


def text_of(result):
    return result.content[0].text


# --- connect ------------------------------------------------------------------


class TestConnect:
    @pytest.fixture(autouse=True)
    def no_client(self, monkeypatch):
        monkeypatch.setattr(milvus_search, "client", None)
        monkeypatch.setattr(milvus_search, "MILVUS_URI", "http://milvus:19530")
        monkeypatch.setattr(milvus_search, "MILVUS_USER", "root")
        monkeypatch.setattr(milvus_search, "MILVUS_PASSWORD", "secret")
        monkeypatch.setattr(milvus_search, "MILVUS_LOCAL_MODE", False)
        self.factory = MagicMock()
        monkeypatch.setattr(milvus_search, "MilvusClient", self.factory)

    def test_requires_uri(self, monkeypatch):
        monkeypatch.setattr(milvus_search, "MILVUS_URI", "")
        with pytest.raises(RuntimeError, match="MILVUS_URI"):
            milvus_search.connect()

    def test_requires_password_outside_local_mode(self, monkeypatch):
        monkeypatch.setattr(milvus_search, "MILVUS_PASSWORD", "")
        with pytest.raises(RuntimeError, match="MILVUS_PASSWORD"):
            milvus_search.connect()
        self.factory.assert_not_called()

    def test_local_mode_allows_empty_password(self, monkeypatch):
        monkeypatch.setattr(milvus_search, "MILVUS_PASSWORD", "")
        monkeypatch.setattr(milvus_search, "MILVUS_LOCAL_MODE", True)
        milvus_search.connect()
        self.factory.assert_called_once()

    def test_creates_one_client_per_process(self):
        milvus_search.connect()
        milvus_search.connect()

        self.factory.assert_called_once_with(uri="http://milvus:19530", user="root", password="secret")
        assert milvus_search.client is self.factory.return_value


# --- collection capabilities and modes ---------------------------------------


def test_schema_is_described_once_per_collection(milvus):
    assert milvus_search.collection_has_bm25("kubeflow_docs") is True
    assert milvus_search.collection_has_release_fields("kubeflow_docs") is True

    milvus.describe_collection.assert_called_once_with("kubeflow_docs")


def test_dense_only_collection_has_no_bm25_or_release_fields(milvus):
    milvus.describe_collection.return_value = DENSE_ONLY_SCHEMA

    assert milvus_search.collection_has_bm25("issues_rag") is False
    assert milvus_search.collection_has_release_fields("issues_rag") is False


def test_each_collection_uses_its_own_search_mode(monkeypatch):
    monkeypatch.setattr(milvus_search, "SEARCH_MODE", "auto")
    monkeypatch.setattr(milvus_search, "ISSUES_SEARCH_MODE", "hybrid")
    monkeypatch.setattr(milvus_search, "CODE_SEARCH_MODE", "dense")

    assert milvus_search._search_mode_for(milvus_search.COLLECTION_NAME) == "auto"
    assert milvus_search._search_mode_for(milvus_search.ISSUES_COLLECTION_NAME) == "hybrid"
    assert milvus_search._search_mode_for(milvus_search.CODE_COLLECTION_NAME) == "dense"
    assert milvus_search._search_mode_for("some_other_collection") == "dense"


# --- embeddings ---------------------------------------------------------------


def test_embedding_failure_is_reported_as_runtime_error(milvus):
    milvus_search.embed_query.side_effect = ConnectionError("refused")

    with pytest.raises(RuntimeError, match="Embeddings service request failed: refused"):
        milvus_search._require_embedding("q")


def test_embedding_with_wrong_dimension_is_rejected(milvus):
    milvus_search.embed_query.return_value = [0.1] * 384

    with pytest.raises(RuntimeError, match=f"expected {DENSE_DIM}, got 384"):
        milvus_search._require_embedding("q")


# --- search requests ----------------------------------------------------------


def test_dense_search_queries_the_dense_field(milvus):
    milvus_search.dense_search("kubeflow_docs", EMBEDDING, 5, FIELDS)

    milvus.search.assert_called_once_with(
        collection_name="kubeflow_docs",
        data=[EMBEDDING],
        anns_field=DENSE_FIELD,
        limit=5,
        output_fields=FIELDS,
    )


def test_bm25_search_sends_the_query_text_to_the_sparse_field(milvus):
    milvus_search.bm25_search("kubeflow_docs", "kfp 2.5.0", 30, FIELDS, filter_expr='doc_type == "release"')

    milvus.search.assert_called_once_with(
        collection_name="kubeflow_docs",
        data=["kfp 2.5.0"],
        anns_field=SPARSE_FIELD,
        search_params={"metric_type": "BM25"},
        limit=30,
        output_fields=FIELDS,
        filter='doc_type == "release"',
    )


def test_hybrid_search_fetches_candidate_depth_per_leg_and_returns_top_k(milvus, monkeypatch):
    monkeypatch.setattr(milvus_search, "HYBRID_RANKER", "rrf")
    monkeypatch.setattr(milvus_search, "HYBRID_RRF_K", 60)

    milvus_search.hybrid_search("kubeflow_docs", "q", EMBEDDING, 5, FIELDS, filter_expr="x == 1", candidate_depth=30)

    kwargs = milvus.hybrid_search.call_args.kwargs
    dense_req, sparse_req = kwargs["reqs"]
    assert dense_req == {
        "data": [EMBEDDING],
        "anns_field": DENSE_FIELD,
        "param": {"metric_type": "COSINE"},
        "limit": 30,
        "expr": "x == 1",
    }
    assert sparse_req == {
        "data": ["q"],
        "anns_field": SPARSE_FIELD,
        "param": {"metric_type": "BM25"},
        "limit": 30,
        "expr": "x == 1",
    }
    assert kwargs["limit"] == 5
    assert kwargs["ranker"] == ("rrf", {"k": 60})


def test_hybrid_search_without_candidate_depth_fetches_top_k_per_leg(milvus):
    milvus_search.hybrid_search("kubeflow_docs", "q", EMBEDDING, 7, FIELDS)

    for req in milvus.hybrid_search.call_args.kwargs["reqs"]:
        assert req["limit"] == 7
        assert "expr" not in req


def test_weighted_ranker_uses_configured_weights(monkeypatch):
    monkeypatch.setattr(milvus_search, "HYBRID_RANKER", "weighted")
    monkeypatch.setattr(milvus_search, "HYBRID_DENSE_WEIGHT", 0.6)
    monkeypatch.setattr(milvus_search, "HYBRID_SPARSE_WEIGHT", 0.4)
    monkeypatch.setattr(milvus_search, "WeightedRanker", lambda *a: ("weighted", a))

    assert milvus_search._ranker() == ("weighted", (0.6, 0.4))


# --- search_collection (issues / code, and docs outside auto mode) -----------


def test_search_collection_uses_hybrid_when_mode_and_schema_allow(milvus, monkeypatch):
    monkeypatch.setattr(milvus_search, "ISSUES_SEARCH_MODE", "hybrid")

    milvus_search.search_collection(milvus_search.ISSUES_COLLECTION_NAME, "q", 5, FIELDS)

    milvus.hybrid_search.assert_called_once()
    milvus.search.assert_not_called()
    milvus.load_collection.assert_called_once_with(milvus_search.ISSUES_COLLECTION_NAME)


def test_search_collection_falls_back_to_dense_without_bm25(milvus, monkeypatch):
    monkeypatch.setattr(milvus_search, "ISSUES_SEARCH_MODE", "hybrid")
    milvus.describe_collection.return_value = DENSE_ONLY_SCHEMA

    milvus_search.search_collection(milvus_search.ISSUES_COLLECTION_NAME, "q", 5, FIELDS, filter_expr="a == 1")

    milvus.hybrid_search.assert_not_called()
    assert milvus.search.call_args.kwargs["filter"] == "a == 1"


def test_search_collection_wraps_milvus_errors(milvus, monkeypatch):
    monkeypatch.setattr(milvus_search, "CODE_SEARCH_MODE", "dense")
    milvus.search.side_effect = Exception("collection not loaded")
    name = milvus_search.CODE_COLLECTION_NAME

    with pytest.raises(RuntimeError, match=f"Milvus search failed for {name}: collection not loaded"):
        milvus_search.search_collection(name, "q", 5, FIELDS)


def test_load_failure_is_reported_before_searching(milvus):
    milvus.load_collection.side_effect = Exception("no such collection")

    with pytest.raises(RuntimeError, match="load_collection failed for code_rag"):
        milvus_search.search_collection("code_rag", "q", 5, FIELDS)
    milvus.search.assert_not_called()


# --- search_docs_auto ---------------------------------------------------------


def test_auto_temporal_query_uses_filtered_bm25_then_adds_general_hits(milvus):
    milvus.search.return_value = [
        [
            docs_hit(1, doc_type="release", release_date=1_700_000_000),
            docs_hit(2, doc_type="release", release_date=1_720_000_000),
        ]
    ]
    milvus.hybrid_search.return_value = [[docs_hit(3, doc_type="guide")]]

    hits, meta = milvus_search.search_docs_auto("latest Kubeflow release", 5, FIELDS)

    assert milvus.search.call_args.kwargs["filter"] == 'doc_type == "release"'
    assert milvus.search.call_args.kwargs["limit"] == milvus_search.pick_search_plan("latest").candidate_depth
    # Release notes alone don't answer "is X in the latest release?", so one unfiltered
    # hybrid search adds general hits after the newest release notes.
    milvus_search.embed_query.assert_called_once()
    assert all("expr" not in req for req in milvus.hybrid_search.call_args.kwargs["reqs"])
    assert [h["id"] for h in hits] == [2, 1, 3]
    assert meta["intent"] == "temporal"
    assert meta["retrieval_mode"] == "bm25"
    assert meta["filter_fallback"] is False
    assert meta["general_hits"] == 1


def test_auto_retries_without_filter_when_filtered_bm25_is_empty(milvus):
    milvus.search.side_effect = [[[]], [[docs_hit(1)]]]

    hits, meta = milvus_search.search_docs_auto("latest Kubeflow release", 5, FIELDS)

    first, retry = milvus.search.call_args_list
    assert first.kwargs["filter"] == 'doc_type == "release"'
    assert "filter" not in retry.kwargs
    assert [h["id"] for h in hits] == [1]
    assert meta["filter_fallback"] is True


def test_auto_keeps_release_hits_when_general_search_fails(milvus):
    milvus.search.return_value = [[docs_hit(1, doc_type="release", release_date=1)]]
    milvus.hybrid_search.side_effect = Exception("boom")

    hits, meta = milvus_search.search_docs_auto("latest Kubeflow release", 5, FIELDS)

    assert [h["id"] for h in hits] == [1]
    assert meta["general_hits"] == 0


def test_auto_fetches_more_candidates_when_a_reranker_is_configured(milvus, monkeypatch):
    monkeypatch.setenv("RERANKER_URL", "http://reranker")
    monkeypatch.setattr(milvus_search, "RERANK_CANDIDATE_DEPTH", 20)
    rerank = MagicMock(side_effect=lambda query, hits: list(reversed(hits)))
    monkeypatch.setattr(reranker_client, "rerank_hits", rerank)
    milvus.hybrid_search.return_value = [[docs_hit(i) for i in range(20)]]

    hits, meta = milvus_search.search_docs_auto("how does Katib work", 5, FIELDS)

    assert milvus.hybrid_search.call_args.kwargs["limit"] == 20
    assert [h["id"] for h in hits] == [19, 18, 17, 16, 15]
    assert meta["candidate_depth"] == 20


def test_auto_conceptual_query_runs_hybrid_with_embedding(milvus):
    milvus.hybrid_search.return_value = [[docs_hit(1)]]

    hits, meta = milvus_search.search_docs_auto("how does Katib work", 5, FIELDS)

    milvus_search.embed_query.assert_called_once()
    assert milvus.hybrid_search.call_args.kwargs["limit"] == 5
    assert meta["retrieval_mode"] == "hybrid"
    assert meta["candidate_depth"] == 5


def test_auto_on_dense_only_collection_downgrades_to_dense(milvus):
    milvus.describe_collection.return_value = DENSE_ONLY_SCHEMA
    milvus.search.return_value = [[docs_hit(1)]]

    hits, meta = milvus_search.search_docs_auto("latest Kubeflow release", 5, FIELDS)

    kwargs = milvus.search.call_args.kwargs
    assert kwargs["anns_field"] == DENSE_FIELD
    assert kwargs["limit"] == 5
    assert "filter" not in kwargs
    milvus.hybrid_search.assert_not_called()
    assert meta["retrieval_mode"] == "dense"


def test_auto_wraps_hybrid_errors(milvus):
    milvus.hybrid_search.side_effect = Exception("boom")

    with pytest.raises(RuntimeError, match="Milvus hybrid_search failed for kubeflow_docs: boom"):
        milvus_search.search_docs_auto("Kubeflow notebooks", 5, FIELDS)


# --- server.py argument checks ------------------------------------------------


@pytest.mark.parametrize("query", ["", "   ", None, 42])
def test_search_args_reject_empty_or_non_string_query(query):
    with pytest.raises(ValueError, match="non-empty string"):
        server._search_args(query, 5)


def test_search_args_collapse_whitespace():
    assert server._search_args("  katib \n\t experiments  ", 5) == ("katib experiments", 5)


def test_search_args_reject_overlong_query():
    with pytest.raises(ValueError, match=f"{server.MAX_QUERY_CHARS}-character limit"):
        server._search_args("a" * (server.MAX_QUERY_CHARS + 1), 5)


@pytest.mark.parametrize("top_k, expected", [(0, 1), (-3, 1), ("3", 3), (10**6, server.MAX_TOP_K)])
def test_search_args_clamp_top_k(top_k, expected):
    assert server._search_args("q", top_k)[1] == expected


def test_search_args_reject_non_integer_top_k():
    with pytest.raises(ValueError, match="top_k must be an integer"):
        server._search_args("q", "five")


@pytest.mark.parametrize("value", ["kubeflow/pipelines", "open", "Deployment", "a_b-c.d"])
def test_safe_filter_value_accepts_plain_identifiers(value):
    assert server._safe_filter_value("repo", value) == value


@pytest.mark.parametrize(
    "value",
    ['kubeflow/pipelines" or repo_name != "', "open' or 1==1 or '", "a b", "x;y", "", "a\nb"],
)
def test_safe_filter_value_rejects_expression_injection(value):
    with pytest.raises(ValueError, match="Invalid repo filter value"):
        server._safe_filter_value("repo", value)


# --- server.py tools ----------------------------------------------------------


@pytest.fixture
def search(monkeypatch):
    fake = MagicMock(return_value=[])
    monkeypatch.setattr(server, "search_collection", fake)
    return fake


@pytest.mark.parametrize(
    "tool", [server.search_kubeflow_docs, server.search_github_issues, server.search_kubeflow_code]
)
def test_tools_reject_bad_query_before_searching(tool, search):
    result = tool("   ")

    assert text_of(result) == "Search rejected: query must be a non-empty string"
    search.assert_not_called()


def test_docs_tool_in_explicit_mode_searches_docs_collection(search, monkeypatch):
    monkeypatch.setattr(milvus_search, "SEARCH_MODE", "hybrid")
    search.return_value = [docs_hit(1, version="1.9", file_path="docs/a.md")]

    result = server.search_kubeflow_docs("katib", top_k=3)

    search.assert_called_once_with(milvus_search.COLLECTION_NAME, "katib", 3, server.DOCS_OUTPUT_FIELDS)
    assert result.structured_content["retrieval"] == {
        "retrieval_mode": "hybrid",
        "intent": "explicit",
        "reason": "SEARCH_MODE=hybrid",
    }
    citation = result.structured_content["citations"][0]
    assert citation["url"] == "https://www.kubeflow.org/docs/1/"
    assert citation["version"] == "1.9"
    assert "[c1]" in text_of(result)


def test_docs_tool_in_auto_mode_uses_the_router(search, monkeypatch):
    monkeypatch.setattr(milvus_search, "SEARCH_MODE", "auto")
    auto = MagicMock(return_value=([docs_hit(1)], {"intent": "temporal"}))
    monkeypatch.setattr(server, "search_docs_auto", auto)

    result = server.search_kubeflow_docs("latest release")

    auto.assert_called_once_with("latest release", 5, server.DOCS_OUTPUT_FIELDS)
    search.assert_not_called()
    assert result.structured_content["retrieval"] == {"intent": "temporal"}


@pytest.mark.parametrize(
    "tool, message",
    [
        (server.search_kubeflow_docs, "No results found for your query."),
        (server.search_github_issues, "No issues found for your query."),
        (server.search_kubeflow_code, "No code results found for your query."),
    ],
)
def test_tools_report_empty_results(tool, message, search, monkeypatch):
    monkeypatch.setattr(milvus_search, "SEARCH_MODE", "dense")

    assert text_of(tool("q")) == message


def test_tools_report_search_failures_as_text(search, monkeypatch):
    monkeypatch.setattr(milvus_search, "SEARCH_MODE", "dense")
    search.side_effect = RuntimeError("Milvus search failed for kubeflow_docs: down")

    assert text_of(server.search_kubeflow_docs("q")) == "Search failed: Milvus search failed for kubeflow_docs: down"


def test_issues_tool_builds_repo_and_state_filter(search):
    server.search_github_issues("q", repo="kubeflow/pipelines", state="open")

    args, kwargs = search.call_args
    assert args[0] == milvus_search.ISSUES_COLLECTION_NAME
    assert kwargs["filter_expr"] == 'repo_name == "kubeflow/pipelines" and issue_state == "open"'


def test_code_tool_builds_kind_and_repo_filter(search):
    server.search_kubeflow_code("q", resource_kind="Deployment", repo="kubeflow/manifests")

    args, kwargs = search.call_args
    assert args[0] == milvus_search.CODE_COLLECTION_NAME
    assert kwargs["filter_expr"] == "resource_kind == 'Deployment' and repo_name == \"kubeflow/manifests\""


def test_tools_without_filters_send_empty_filter(search):
    server.search_github_issues("q")
    server.search_kubeflow_code("q")

    assert [c.kwargs["filter_expr"] for c in search.call_args_list] == ["", ""]


@pytest.mark.parametrize(
    "tool, kwargs, field",
    [
        (server.search_github_issues, {"repo": 'x" or repo_name != "'}, "repo"),
        (server.search_github_issues, {"state": "open' or '1'=='1"}, "state"),
        (server.search_kubeflow_code, {"resource_kind": "Deployment' or 'a'=='a"}, "resource_kind"),
        (server.search_kubeflow_code, {"repo": "a b"}, "repo"),
    ],
)
def test_tools_refuse_injected_filters_without_searching(tool, kwargs, field, search):
    with pytest.raises(ValueError, match=f"Invalid {field} filter value"):
        tool("q", **kwargs)
    search.assert_not_called()


def test_issue_results_carry_structured_citations(search, sample_issues_milvus_hits):
    search.return_value = sample_issues_milvus_hits[0]

    result = server.search_github_issues("model not loading")

    urls = [c["url"] for c in result.structured_content["citations"]]
    assert urls == [
        "https://github.com/kubeflow/kubeflow/issues/42",
        "https://github.com/kubeflow/pipelines/issues/100",
    ]


def federated_search(monkeypatch, hits_by_collection, failures=None):
    failures = failures or {}

    def fake(collection, query, top_k, fields, filter_expr=""):
        if collection in failures:
            raise RuntimeError(failures[collection])
        return hits_by_collection.get(collection, [])

    fake_mock = MagicMock(side_effect=fake)
    monkeypatch.setattr(server, "search_collection", fake_mock)
    monkeypatch.setattr(milvus_search, "SEARCH_MODE", "dense")
    return fake_mock


def test_all_tool_merges_sources_with_source_tags(monkeypatch):
    fake = federated_search(
        monkeypatch,
        {
            milvus_search.COLLECTION_NAME: [docs_hit(1)],
            milvus_search.ISSUES_COLLECTION_NAME: [docs_hit(2, repo_name="kubeflow/kubeflow", issue_number=42)],
            milvus_search.CODE_COLLECTION_NAME: [docs_hit(3, resource_kind="Deployment")],
        },
    )

    result = server.search_kubeflow_all("kserve error", repo="kubeflow/kubeflow", state="open")

    assert fake.call_count == 3
    citations = result.structured_content["citations"]
    assert [c["source"] for c in citations] == ["docs", "issues", "code"]
    assert [c["id"] for c in citations] == ["c1", "c2", "c3"]
    assert result.structured_content["retrieval"]["sources"] == {"docs": 1, "issues": 1, "code": 1}
    filters = {c.args[0]: c.kwargs.get("filter_expr", "") for c in fake.call_args_list}
    assert filters[milvus_search.ISSUES_COLLECTION_NAME] == 'repo_name == "kubeflow/kubeflow" and issue_state == "open"'
    assert filters[milvus_search.CODE_COLLECTION_NAME] == 'repo_name == "kubeflow/kubeflow"'


def test_all_tool_without_reranker_merges_by_rank(monkeypatch):
    federated_search(
        monkeypatch,
        {
            milvus_search.COLLECTION_NAME: [docs_hit(1), docs_hit(4)],
            milvus_search.ISSUES_COLLECTION_NAME: [docs_hit(2), docs_hit(5)],
            milvus_search.CODE_COLLECTION_NAME: [docs_hit(3), docs_hit(6)],
        },
    )

    result = server.search_kubeflow_all("q", top_k=6)

    urls = [c["url"] for c in result.structured_content["citations"]]
    assert urls == [f"https://www.kubeflow.org/docs/{i}/" for i in [1, 2, 3, 4, 5, 6]]


def test_all_tool_keeps_one_hit_per_source_after_reranking(monkeypatch):
    federated_search(
        monkeypatch,
        {
            milvus_search.COLLECTION_NAME: [docs_hit(i) for i in range(1, 6)],
            milvus_search.ISSUES_COLLECTION_NAME: [docs_hit(6)],
            milvus_search.CODE_COLLECTION_NAME: [docs_hit(7)],
        },
    )
    monkeypatch.setenv("RERANKER_URL", "http://reranker")
    monkeypatch.setattr(reranker_client, "rerank_hits", lambda query, hits: hits)

    result = server.search_kubeflow_all("q", top_k=5)

    sources = [c["source"] for c in result.structured_content["citations"]]
    assert sources.count("docs") == 3
    assert "issues" in sources
    assert "code" in sources


def test_all_tool_reranker_timeout_falls_back_to_interleaved_order(monkeypatch):
    federated_search(
        monkeypatch,
        {
            milvus_search.COLLECTION_NAME: [docs_hit(1), docs_hit(4)],
            milvus_search.ISSUES_COLLECTION_NAME: [docs_hit(2), docs_hit(5)],
            milvus_search.CODE_COLLECTION_NAME: [docs_hit(3), docs_hit(6)],
        },
    )
    monkeypatch.setenv("RERANKER_URL", "http://reranker")
    monkeypatch.setattr(reranker_client, "rerank_hits", lambda query, hits: hits)

    result = server.search_kubeflow_all("q", top_k=6)

    urls = [c["url"] for c in result.structured_content["citations"]]
    assert urls == [f"https://www.kubeflow.org/docs/{i}/" for i in [1, 2, 3, 4, 5, 6]]


def test_all_tool_returns_other_sources_when_one_collection_fails(monkeypatch):
    federated_search(
        monkeypatch,
        {milvus_search.COLLECTION_NAME: [docs_hit(1)]},
        failures={milvus_search.CODE_COLLECTION_NAME: "Milvus search failed for code_rag: down"},
    )

    result = server.search_kubeflow_all("q")

    assert [c["source"] for c in result.structured_content["citations"]] == ["docs"]
    assert "code search unavailable" in text_of(result)
    assert result.structured_content["retrieval"]["failures"] == {"code": "Milvus search failed for code_rag: down"}


def test_all_tool_reports_failure_when_every_collection_fails(monkeypatch):
    federated_search(
        monkeypatch,
        {},
        failures={
            milvus_search.COLLECTION_NAME: "docs down",
            milvus_search.ISSUES_COLLECTION_NAME: "issues down",
            milvus_search.CODE_COLLECTION_NAME: "code down",
        },
    )

    assert text_of(server.search_kubeflow_all("q")).startswith("Search failed:")


def test_all_tool_reports_empty_results(monkeypatch):
    federated_search(monkeypatch, {})

    assert text_of(server.search_kubeflow_all("q")) == "No results found for your query."


def test_all_tool_rejects_injected_filter_without_searching(monkeypatch):
    fake = federated_search(monkeypatch, {})

    result = server.search_kubeflow_all("q", repo='x" or repo_name != "')

    assert text_of(result).startswith("Search rejected: Invalid repo filter value")
    fake.assert_not_called()


def test_all_tool_compresses_merged_hits_to_the_docs_cap(monkeypatch):
    prose = " ".join(f"Sentence {i} about Kubeflow pipelines and Katib experiments." for i in range(80))
    federated_search(
        monkeypatch,
        {
            milvus_search.COLLECTION_NAME: [docs_hit(1, content_text=prose)],
            milvus_search.ISSUES_COLLECTION_NAME: [docs_hit(2, content_text=prose)],
            milvus_search.CODE_COLLECTION_NAME: [docs_hit(3, content_text=prose)],
        },
    )

    result = server.search_kubeflow_all("Kubeflow pipelines Katib", top_k=3)

    assert len(text_of(result)) < server.DOCS_CONTEXT_MAX_CHARS + 1000


def test_all_tool_reranking_reorders_merged_hits(monkeypatch):
    federated_search(
        monkeypatch,
        {
            milvus_search.COLLECTION_NAME: [docs_hit(1)],
            milvus_search.ISSUES_COLLECTION_NAME: [docs_hit(2)],
            milvus_search.CODE_COLLECTION_NAME: [docs_hit(3)],
        },
    )
    monkeypatch.setenv("RERANKER_URL", "http://reranker")
    monkeypatch.setattr(reranker_client, "rerank_hits", lambda query, hits: list(reversed(hits)))

    result = server.search_kubeflow_all("q", top_k=3)

    assert [c["source"] for c in result.structured_content["citations"]] == ["code", "issues", "docs"]


def test_all_tool_auto_mode_skips_the_docs_side_rerank(monkeypatch):
    calls = {}

    def fake_docs(query, top_k, fields, rerank=True):
        calls["rerank"] = rerank
        return [docs_hit(1)], {}

    monkeypatch.setattr(server, "search_docs_auto", fake_docs)
    monkeypatch.setattr(server, "search_collection", MagicMock(return_value=[]))
    monkeypatch.setattr(milvus_search, "SEARCH_MODE", "auto")

    server.search_kubeflow_all("q")

    assert calls["rerank"] is False


def test_all_tool_keeps_yaml_lines_intact_when_compressing(monkeypatch):
    yaml_lines = ["apiVersion: apps/v1", "kind: Deployment", "metadata:", "  name: ml-pipeline", "spec:"]
    for i in range(60):
        yaml_lines += [f"  - name: container-{i}", f"    image: example.com/image-{i}:v1"]
    prose = " ".join(f"Sentence {i} about the ml-pipeline Deployment and its containers." for i in range(80))
    federated_search(
        monkeypatch,
        {
            milvus_search.COLLECTION_NAME: [docs_hit(1, content_text=prose)],
            milvus_search.CODE_COLLECTION_NAME: [docs_hit(2, content_text="\n".join(yaml_lines))],
        },
    )

    result = server.search_kubeflow_all("ml-pipeline Deployment container image", top_k=2)

    body = text_of(result)
    assert "apiVersion: apps/v1\nkind: Deployment" in body
    assert "  name: ml-pipeline" in body


def test_all_tool_isolates_non_runtime_errors_from_one_collection(monkeypatch):
    def fake(collection, query, top_k, fields, filter_expr=""):
        if collection == milvus_search.CODE_COLLECTION_NAME:
            raise ValueError("describe collection failed")
        return [docs_hit(1)] if collection == milvus_search.COLLECTION_NAME else []

    monkeypatch.setattr(server, "search_collection", MagicMock(side_effect=fake))
    monkeypatch.setattr(milvus_search, "SEARCH_MODE", "dense")

    result = server.search_kubeflow_all("q")

    assert [c["source"] for c in result.structured_content["citations"]] == ["docs"]
    assert result.structured_content["retrieval"]["failures"] == {"code": "describe collection failed"}


def test_all_tool_drops_code_hit_whose_first_line_does_not_fit(monkeypatch):
    prose = " ".join(f"Sentence {i} about Kubeflow pipelines and Katib experiments." for i in range(80))
    federated_search(
        monkeypatch,
        {
            milvus_search.COLLECTION_NAME: [docs_hit(1, content_text=prose)],
            milvus_search.CODE_COLLECTION_NAME: [docs_hit(2, content_text="x" * 5000)],
        },
    )

    result = server.search_kubeflow_all("Kubeflow pipelines Katib", top_k=2)

    assert [c["source"] for c in result.structured_content["citations"]] == ["docs"]
    assert "xxxx" not in text_of(result)


def test_all_tool_explains_when_no_complete_evidence_fits(monkeypatch):
    federated_search(
        monkeypatch,
        {milvus_search.CODE_COLLECTION_NAME: [docs_hit(1, content_text="x" * 600)]},
    )
    monkeypatch.setattr(server, "DOCS_CONTEXT_MAX_CHARS", 500)

    result = server.search_kubeflow_all("q")

    assert text_of(result).startswith("No complete evidence fits the context budget")


def test_all_tool_keeps_failures_when_compression_empties_results(monkeypatch):
    federated_search(
        monkeypatch,
        {milvus_search.CODE_COLLECTION_NAME: [docs_hit(1, content_text="x" * 600)]},
        failures={milvus_search.COLLECTION_NAME: "docs down"},
    )
    monkeypatch.setattr(server, "DOCS_CONTEXT_MAX_CHARS", 500)

    result = server.search_kubeflow_all("q")

    assert "docs search unavailable" in text_of(result)
    assert "No complete evidence fits the context budget" in text_of(result)
    assert result.structured_content["retrieval"]["failures"] == {"docs": "docs down"}
