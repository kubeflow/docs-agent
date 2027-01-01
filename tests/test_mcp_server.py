"""MCP server search path: mcp-server/milvus_search.py and the tools in server.py.

Milvus and the embeddings service are mocked; no network or live Milvus.
Routing and reranking rules are covered in test_intent_router.py.
"""

import importlib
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


@pytest.mark.parametrize(
    ("collection", "mode_attr", "mode", "top_k", "depth"),
    [
        (milvus_search.ISSUES_COLLECTION_NAME, "ISSUES_SEARCH_MODE", "dense", 2, 4),
        (milvus_search.CODE_COLLECTION_NAME, "CODE_SEARCH_MODE", "hybrid", 2, 4),
        (milvus_search.CODE_COLLECTION_NAME, "CODE_SEARCH_MODE", "dense", 4, 2),
    ],
)
def test_search_collection_reranks_before_trimming(milvus, monkeypatch, collection, mode_attr, mode, top_k, depth):
    monkeypatch.setenv("RERANKER_URL", "http://reranker")
    monkeypatch.setattr(milvus_search, mode_attr, mode)
    monkeypatch.setattr(milvus_search, "RERANK_CANDIDATE_DEPTH", depth)
    candidates = [docs_hit(i) for i in range(4)]
    search = milvus.hybrid_search if mode == "hybrid" else milvus.search
    search.return_value = [candidates]
    rerank = MagicMock(return_value=candidates[::-1])
    monkeypatch.setattr(reranker_client, "rerank_hits", rerank)

    hits = milvus_search.search_collection(collection, "q", top_k, FIELDS)

    assert search.call_args.kwargs["limit"] == 4
    rerank.assert_called_once_with("q", candidates)
    assert hits == candidates[::-1][:top_k]


@pytest.mark.parametrize(
    ("collection", "configured", "rerank"),
    [
        (milvus_search.ISSUES_COLLECTION_NAME, False, True),
        (milvus_search.CODE_COLLECTION_NAME, False, True),
        (milvus_search.COLLECTION_NAME, True, True),
        (milvus_search.ISSUES_COLLECTION_NAME, True, False),
        (milvus_search.CODE_COLLECTION_NAME, True, False),
    ],
)
def test_search_collection_skips_reranking(milvus, monkeypatch, collection, configured, rerank):
    if configured:
        monkeypatch.setenv("RERANKER_URL", "http://reranker")
    monkeypatch.setattr(milvus_search, "RERANK_CANDIDATE_DEPTH", 4)
    milvus.describe_collection.return_value = DENSE_ONLY_SCHEMA
    rerank_hits = MagicMock()
    monkeypatch.setattr(reranker_client, "rerank_hits", rerank_hits)
    milvus.search.return_value = [[docs_hit(1), docs_hit(2)]]

    hits = milvus_search.search_collection(collection, "q", 2, FIELDS, rerank=rerank)

    assert milvus.search.call_args.kwargs["limit"] == 2
    assert hits == [docs_hit(1), docs_hit(2)]
    rerank_hits.assert_not_called()


def test_dense_search_ignores_invalid_timeout_when_reranker_disabled(milvus, monkeypatch):
    monkeypatch.setenv("RERANKER_TIMEOUT_SEC", "abc")
    monkeypatch.setenv("ISSUES_SEARCH_MODE", "dense")
    # Import both modules from scratch to exercise startup with the reranker disabled.
    monkeypatch.delitem(sys.modules, "reranker_client")
    monkeypatch.delitem(sys.modules, "milvus_search")
    search = importlib.import_module("milvus_search")
    search.client = milvus
    search.embed_query = milvus_search.embed_query
    milvus.search.return_value = [[docs_hit(1)]]

    hits = search.search_collection(search.ISSUES_COLLECTION_NAME, "q", 1, FIELDS)

    assert hits == [docs_hit(1)]
    milvus.search.assert_called_once()


def test_search_collection_keeps_top_k_on_reranker_failure(milvus, monkeypatch):
    monkeypatch.setenv("RERANKER_URL", "http://reranker")
    monkeypatch.setenv("RERANKER_TIMEOUT_SEC", "5")
    monkeypatch.setattr(milvus_search, "ISSUES_SEARCH_MODE", "hybrid")
    monkeypatch.setattr(milvus_search, "RERANK_CANDIDATE_DEPTH", 3)
    monkeypatch.setattr(reranker_client.requests, "post", MagicMock(side_effect=TimeoutError))
    milvus.describe_collection.return_value = DENSE_ONLY_SCHEMA
    candidates = [docs_hit(i) for i in range(3)]
    milvus.search.return_value = [candidates]

    hits = milvus_search.search_collection(milvus_search.ISSUES_COLLECTION_NAME, "q", 2, FIELDS, filter_expr="a == 1")

    reranker_client.requests.post.assert_called_once()
    assert reranker_client.requests.post.call_args.kwargs["timeout"] == 5
    assert milvus.search.call_args.kwargs["filter"] == "a == 1"
    assert milvus.search.call_args.kwargs["limit"] == 3
    assert hits == candidates[:2]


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
    monkeypatch.setattr(milvus_search, "query_rows", MagicMock(return_value=[]))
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

    assert server.search_kubeflow_docs("q").structured_content["retrieval"]["status"] == "backend_error"


def test_issues_tool_builds_repo_and_state_filter(search):
    server.search_github_issues("q", repo="kubeflow/pipelines", state="open")

    args, kwargs = search.call_args
    assert args[0] == milvus_search.ISSUES_COLLECTION_NAME
    assert kwargs["filter_expr"] == 'repo_name == "kubeflow/pipelines" and issue_state == "open"'


def test_code_tool_builds_kind_and_repo_filter(search):
    server.search_kubeflow_code("q", resource_kind="Deployment", repo="kubeflow/manifests")

    args, kwargs = search.call_args
    assert args[0] == milvus_search.CODE_COLLECTION_NAME
    assert 'resource_kind == "Deployment"' in kwargs["filter_expr"]
    assert "kubeflow/manifests" in kwargs["filter_expr"]
    assert "kubeflow/community-distribution" in kwargs["filter_expr"]
    assert "kubeflow/trainer" not in kwargs["filter_expr"]


def test_tools_without_repo_limit_hits_to_catalog(search):
    from retrieval import allowed_names
    import json

    server.search_github_issues("q")
    server.search_kubeflow_code("q")

    assert [c.kwargs["filter_expr"] for c in search.call_args_list] == [
        "repo_name in " + json.dumps(allowed_names(c)) for c in ("issues", "code")
    ]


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
    result = tool("q", **kwargs)
    assert result.structured_content["retrieval"]["status"] == "invalid_scope"
    assert not result.structured_content["citations"]
    search.assert_not_called()


def test_thread_labels_are_json_serializable(search, sample_issues_milvus_hits):
    from collections import deque

    hits = sample_issues_milvus_hits[0]
    hits[0]["entity"]["issue_labels"] = deque(["good first issue", "kind/bug"])
    search.return_value = hits
    result = server.search_github_issues("training")
    assert result.structured_content["citations"][0]["issue_labels"] == ["good first issue", "kind/bug"]
    assert "**Labels:** good first issue, kind/bug" in text_of(result)


def test_issue_results_carry_structured_citations(search, sample_issues_milvus_hits):
    search.return_value = sample_issues_milvus_hits[0]

    result = server.search_github_issues("model not loading")

    urls = [c["url"] for c in result.structured_content["citations"]]
    assert urls == [
        "https://github.com/kubeflow/kubeflow/issues/42",
        "https://github.com/kubeflow/pipelines/issues/100",
    ]


def test_indexed_results_preserve_only_verified_links(search, monkeypatch):
    monkeypatch.setattr(milvus_search, "SEARCH_MODE", "hybrid")
    search.return_value = [
        docs_hit(1, content_text="See https://invalid.example/"),
        docs_hit(2, citation_url="https://github.com@invalid.example/fake"),
        docs_hit(3, citation_url="javascript:bad"),
    ]
    rejected = server.docs_evidence("how to cache")
    assert rejected.structured_content["citations"] == []
    assert "chunk 3" not in text_of(rejected)
    search.return_value = search.return_value[:1]
    result = server.docs_evidence("how to cache")
    assert "invalid.example" not in text_of(result)
    assert "[c1] https://www.kubeflow.org/docs/1/" in text_of(result)
    assert [(c["id"], c["url"]) for c in result.structured_content["citations"]] == [
        ("c1", "https://www.kubeflow.org/docs/1/")
    ]
    search.return_value = []
    missing = server.docs_evidence("unknown")
    assert missing.structured_content["citations"] == []
    assert missing.structured_content["gaps"]


def test_resource_overview_recovers_component_from_deeper_hits(search, monkeypatch):
    monkeypatch.setattr(milvus_search, "SEARCH_MODE", "hybrid")
    search.return_value = [docs_hit(i, file_path="legacy/pipelines.md") for i in range(1, 7)] + [
        docs_hit(7, file_path="katib/concepts.md", content_text="Experiment, Trial, Suggestion")
    ]
    result = server.search_kubeflow_docs("Katib core custom resources", top_k=2)
    assert search.call_args.args[2] == 15
    assert result.structured_content["citations"][0]["file_path"] == "katib/concepts.md"
    assert len(result.structured_content["citations"]) == 2
    assert "Suggestion" in text_of(result)
    server.search_kubeflow_docs("error installing Katib CRDs", top_k=2)
    assert search.call_args.args[2] == 2


def test_resource_retry_is_bounded_and_survives_failure(search, monkeypatch):
    monkeypatch.setattr(milvus_search, "SEARCH_MODE", "hybrid")
    first = docs_hit(1, section_path="Example Architecture > Tuning")
    extra = docs_hit(2, section_path="Example Architecture > Control Plane Components")
    search.side_effect = [[first], [first, extra], [first], RuntimeError("timeout")]
    for expected in ("2", "1"):
        result = server.search_kubeflow_docs("Example custom resources")
        assert result.structured_content["citations"][0]["url"].endswith(f"/{expected}/")
    assert search.call_count == 4
    assert search.call_args.args[1] == "Example controller CRDs"


def test_missing_sdk_source_does_not_cite_manifests(search):
    search.return_value = []
    result = server.search_kubeflow_code("Check the SDK source for this API")
    assert "file_path" not in search.call_args.kwargs["filter_expr"]
    assert not result.structured_content["citations"]
    assert result.structured_content["retrieval"]["status"] == "no_match"


def test_exact_issue_page_skips_pr_and_preserves_next_page(monkeypatch):
    from unittest.mock import Mock
    from issue_listing import requests

    response = Mock(status_code=200, links={"next": {"url": "https://invalid.example"}})
    issue = {"id": 5, "state": "open", "number": 17, "title": "Try Katib", "labels": [{"name": "good first issue"}]}
    response.json.return_value = [issue, issue, {"pull_request": {}}]
    get = Mock(return_value=response)
    monkeypatch.setattr(requests, "get", get)
    result = server.list_github_issues("kubeflow/katib", "good first issue")
    assert result.structured_content["retrieval"] == {"complete": False, "page": 1, "next_page": 2}
    assert get.call_args.args[0] == "https://api.github.com/repos/kubeflow/katib/issues"
    assert not get.call_args.kwargs["allow_redirects"]
    assert len(result.structured_content["citations"]) == 2
    assert "Partial list" in text_of(result)
    response.status_code = 429
    assert server.list_github_issues("katib", "good first issue").is_error


def test_issue_listing_does_not_contact_unknown_repositories(monkeypatch):
    from unittest.mock import Mock
    from issue_listing import requests

    get = Mock()
    monkeypatch.setattr(requests, "get", get)
    for repo in ("somewhere/katib", "../katib", "kubeflow/not-configured"):
        assert server.list_github_issues(repo, "good first issue").is_error
    get.assert_not_called()


def test_code_defaults_are_not_bound_to_filenames(search):
    server.search_kubeflow_code("Notebook PVC storage defaults", repo="kubeflow/manifests")
    search.assert_called_once()
    expr = search.call_args.kwargs["filter_expr"]
    assert "kubeflow/community-distribution" in expr and "file_path" not in expr


def test_code_config_preference_never_overrides_explicit_kind(search):
    server.search_kubeflow_code("katib-config", resource_kind="ConfigMap")
    assert search.call_count == 1
    expr = search.call_args.kwargs["filter_expr"]
    assert 'resource_kind == "ConfigMap"' in expr and "file_path" not in expr


def issue_row(number=12, order=0, chunk=0, text="evidence", repo="kserve/kserve"):
    cid = order * 11
    return dict(
        issue_id=100 + number,
        issue_number=number,
        issue_state="open",
        repo_name=repo,
        comment_order=order,
        comment_id=cid,
        title="Question",
        chunk_index=chunk,
        citation_url=f"https://github.com/{repo}/issues/{number}" + (f"#issuecomment-{cid}" if cid else ""),
        content_text=f"{repo} #{number} Question\n{text}",
    )


@pytest.fixture
def threaded(search, monkeypatch):
    monkeypatch.setattr(milvus_search, "supports_threads", lambda: True)
    return search


def test_thread_chronology_citations_and_overlap(threaded):
    shared = "x" * 40
    match = issue_row(order=9, chunk=1, text=shared + "answer")
    threaded.return_value = [docs_hit(1, **match)] * 2
    milvus_search.query_rows.return_value = [
        issue_row(order=10, text="followup"),
        issue_row(order=9, text="a" * 160 + shared),
        issue_row(text="opening"),
        issue_row(13, text="other thread"),
        issue_row(repo="kubeflow/sdk", text="other repo"),
    ]
    result = server.search_github_issues("kserve/kserve#12 how did we resolve this?", state="open")
    expr = threaded.call_args.kwargs["filter_expr"]
    assert "issue_number == 12" in expr and 'issue_state == "open"' in expr
    assert threaded.call_args.args[2] == 20
    condition = milvus_search.query_rows.call_args.args[1]
    assert "issue_id == 112" in condition and "comment_order in [0, 8, 10]" in condition
    body = text_of(result)
    assert body.index("opening") < body.index("answer") < body.index("followup")
    assert "other" not in body and body.count(shared) == 1 and body.count("answer") == 1
    assert result.structured_content["retrieval"]["partial"]
    cites = result.structured_content["citations"]
    assert [c["comment_id"] for c in cites] == [0, 99, 99, 110]
    assert cites[-1]["url"].endswith("/issues/12#issuecomment-110")


def test_thread_exact_url_and_context_failure(threaded):
    milvus_search.query_rows.side_effect = [[issue_row()], RuntimeError("unavailable")]
    result = server.issue_evidence("https://github.com/kserve/kserve/issues/12")
    threaded.assert_not_called()
    assert result.structured_content["retrieval"]["context_degraded"]
    assert "evidence" in text_of(result)
    assert "kserve/kserve" in milvus_search.query_rows.call_args_list[0].args[1]


def test_thread_diversity_and_budget(threaded, monkeypatch):
    threaded.return_value = [docs_hit(i, **issue_row(number=n, order=i)) for i, n in enumerate([1, 1, 1, 2, 3, 4])]
    result = server.issue_evidence("investigate", repo="kserve")
    assert result.structured_content["retrieval"]["thread_count"] == 3
    assert len(text_of(result).encode()) <= 2500
    monkeypatch.setenv("ISSUE_CONTEXT_TOKENS", "1")
    assert server.issue_evidence("investigate").structured_content["gaps"] == ["context_limit"]


def test_issue_rejects_mismatched_comment_and_missing_scope(threaded):
    assert server.issue_evidence("#12").structured_content["gaps"] == ["ambiguous_scope"]
    assert server.issue_evidence("https://github.com/other/project/issues/12").structured_content["gaps"] == [
        "invalid_scope"
    ]
    threaded.assert_not_called()
    row = issue_row(order=1)
    row["citation_url"] += "-999"
    threaded.return_value = [docs_hit(1, **row)]
    assert server.issue_evidence("question").structured_content["gaps"] == ["untrusted_source"]


def test_code_scope_and_generic_ranking(search):
    def config(path, kind, body):
        return docs_hit(
            path,
            repo_name="kubeflow/trainer",
            file_path=path,
            resource_kind=kind,
            content_text=body,
            citation_url=f"https://github.com/kubeflow/trainer/blob/main/{path}",
        )

    schema = config("storage-crd.yaml", "CustomResourceDefinition", "storageClassName: {type: string}")
    setting = config("storage.yaml", "ConfigMap", "storageClassName: local")
    search.return_value = [schema, setting]
    result = server.search_kubeflow_code("default storageClassName?", top_k=1, repo="training-operator")
    expr = search.call_args.kwargs["filter_expr"]
    assert "kubeflow/trainer" in expr and "kubeflow/training-operator" in expr
    assert "local" in text_of(result)
    search.return_value = [setting, schema]
    assert "string" in text_of(server.search_kubeflow_code("storageClassName schema", top_k=1))
    server.code_evidence("show storage.yaml")
    assert 'file_name == "storage.yaml"' in search.call_args.kwargs["filter_expr"]
    setting["entity"]["citation_url"] = "https://github.com/kubeflow/trainer/blob/main/wrong/storage.yaml"
    assert server.code_evidence("show storage.yaml").structured_content["gaps"] == ["untrusted_source"]


def test_missing_coverage_vs_no_match_and_backend_error(search):
    assert server.code_evidence("query", repo="sdk").structured_content["gaps"] == ["missing_coverage"]
    milvus_search.query_rows.return_value = [{"id": "x"}]
    assert server.code_evidence("query", repo="sdk").structured_content["gaps"] == ["no_match"]
    search.side_effect = RuntimeError("do not leak")
    result = server.code_evidence("query")
    assert result.structured_content["gaps"] == ["backend_error"]
    assert "do not leak" not in text_of(result)
