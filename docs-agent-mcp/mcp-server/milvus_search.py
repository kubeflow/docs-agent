"""Talk to Milvus: connect, search, and (for docs auto) plan → search → rerank."""

from __future__ import annotations

import os
import threading

from pymilvus import AnnSearchRequest, MilvusClient, RRFRanker, WeightedRanker

import flo_tracing
from embeddings_client import embed_query
from intent_router import (
    downgrade_plan_for_collection,
    merge_release_and_general_hits,
    pick_search_plan,
    rerank_hits_after_search,
    retrieval_metadata,
)
from rag_collections import (
    CODE_COLLECTION,
    DOCS_COLLECTION,
    DENSE_DIM,
    DENSE_FIELD,
    ISSUES_COLLECTION,
    SPARSE_FIELD,
)

MILVUS_LOCAL_MODE = os.getenv("MILVUS_LOCAL_MODE", "").lower() in ("1", "true", "yes")
MILVUS_URI = os.getenv("MILVUS_URI", "").strip()
MILVUS_USER = os.getenv("MILVUS_USER", "").strip()
MILVUS_PASSWORD = os.getenv("MILVUS_PASSWORD", "")
EMBEDDINGS_URL = os.getenv("EMBEDDINGS_URL", "").strip()

SEARCH_MODE = os.getenv("SEARCH_MODE", "dense").strip().lower()
ISSUES_SEARCH_MODE = os.getenv("ISSUES_SEARCH_MODE", "dense").strip().lower()
CODE_SEARCH_MODE = os.getenv("CODE_SEARCH_MODE", "dense").strip().lower()

COLLECTION_NAME = os.getenv("COLLECTION_NAME") or DOCS_COLLECTION
ISSUES_COLLECTION_NAME = os.getenv("ISSUES_COLLECTION_NAME", ISSUES_COLLECTION)
CODE_COLLECTION_NAME = os.getenv("CODE_COLLECTION_NAME", CODE_COLLECTION)

HYBRID_RANKER = os.getenv("HYBRID_RANKER", "rrf").strip().lower()
HYBRID_DENSE_WEIGHT = float(os.getenv("HYBRID_DENSE_WEIGHT", "0.7"))
HYBRID_SPARSE_WEIGHT = float(os.getenv("HYBRID_SPARSE_WEIGHT", "0.3"))
HYBRID_RRF_K = int(os.getenv("HYBRID_RRF_K", "60"))
# With a reranker configured, fetch at least this many candidates for it to choose from.
# Reranking only the top_k that retrieval returned can reorder them but never rescue a
# good chunk that ranked just below.
RERANK_CANDIDATE_DEPTH = int(os.getenv("RERANK_CANDIDATE_DEPTH", "20"))

client: MilvusClient | None = None
_connect_lock = threading.Lock()
_schema_cache: dict[str, dict] = {}


def connect() -> None:
    """Open one Milvus client for this process."""
    global client
    if client is not None:
        return
    with _connect_lock:
        if client is not None:
            return
        if not MILVUS_URI:
            raise RuntimeError("MILVUS_URI is required")
        if not MILVUS_PASSWORD and not MILVUS_LOCAL_MODE:
            raise RuntimeError("MILVUS_PASSWORD is required (set via Kubernetes secret, not ConfigMap)")
        client = MilvusClient(uri=MILVUS_URI, user=MILVUS_USER, password=MILVUS_PASSWORD)


def _fields(collection_name: str) -> set[str]:
    connect()
    if collection_name not in _schema_cache:
        _schema_cache[collection_name] = client.describe_collection(collection_name)
    info = _schema_cache[collection_name]
    return {field.get("name") for field in (info.get("fields") or []) if field.get("name")}


def collection_has_bm25(collection_name: str) -> bool:
    """True when this collection has a sparse_vector field (BM25 / hybrid)."""
    return SPARSE_FIELD in _fields(collection_name)


def collection_has_release_fields(collection_name: str) -> bool:
    """True when this collection stores release_date (used to filter/rerank release notes)."""
    return "release_date" in _fields(collection_name)


def _search_mode_for(collection_name: str) -> str:
    if collection_name == COLLECTION_NAME:
        return SEARCH_MODE
    if collection_name == ISSUES_COLLECTION_NAME:
        return ISSUES_SEARCH_MODE
    if collection_name == CODE_COLLECTION_NAME:
        return CODE_SEARCH_MODE
    return "dense"


def _require_embedding(query: str) -> list[float]:
    try:
        embedding = embed_query(query, url=EMBEDDINGS_URL or None)
    except Exception as exc:
        raise RuntimeError(f"Embeddings service request failed: {exc}") from exc
    if len(embedding) != DENSE_DIM:
        raise RuntimeError(f"Embedding dimension mismatch: expected {DENSE_DIM}, got {len(embedding)}")
    return embedding


def _ranker():
    if HYBRID_RANKER == "weighted":
        return WeightedRanker(HYBRID_DENSE_WEIGHT, HYBRID_SPARSE_WEIGHT)
    return RRFRanker(k=HYBRID_RRF_K)


def dense_search(
    collection_name: str,
    embedding: list[float],
    top_k: int,
    output_fields: list[str],
    filter_expr: str = "",
) -> list[dict]:
    params = {
        "collection_name": collection_name,
        "data": [embedding],
        "anns_field": DENSE_FIELD,
        "limit": top_k,
        "output_fields": output_fields,
    }
    if filter_expr:
        params["filter"] = filter_expr
    return client.search(**params)[0]


def bm25_search(
    collection_name: str,
    query: str,
    top_k: int,
    output_fields: list[str],
    filter_expr: str = "",
) -> list[dict]:
    params = {
        "collection_name": collection_name,
        "data": [query],
        "anns_field": SPARSE_FIELD,
        "search_params": {"metric_type": "BM25"},
        "limit": top_k,
        "output_fields": output_fields,
    }
    if filter_expr:
        params["filter"] = filter_expr
    return client.search(**params)[0]


def hybrid_search(
    collection_name: str,
    query: str,
    embedding: list[float],
    top_k: int,
    output_fields: list[str],
    filter_expr: str = "",
    candidate_depth: int | None = None,
) -> list[dict]:
    per_leg = candidate_depth or top_k
    extra = {"limit": per_leg}
    if filter_expr:
        extra["expr"] = filter_expr

    dense_req = AnnSearchRequest(
        data=[embedding],
        anns_field=DENSE_FIELD,
        param={"metric_type": "COSINE"},
        **extra,
    )
    sparse_req = AnnSearchRequest(
        data=[query],
        anns_field=SPARSE_FIELD,
        param={"metric_type": "BM25"},
        **extra,
    )
    return client.hybrid_search(
        collection_name=collection_name,
        reqs=[dense_req, sparse_req],
        ranker=_ranker(),
        limit=top_k,
        output_fields=output_fields,
    )[0]


def _load(collection_name: str) -> None:
    connect()
    try:
        client.load_collection(collection_name)
    except Exception as exc:
        raise RuntimeError(f"Milvus load_collection failed for {collection_name}: {exc}") from exc


def _escape_filter_str(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"')


def fetch_chunks(
    collection_name: str,
    filter_expr: str,
    output_fields: list[str],
    limit: int = 100,
) -> list[dict]:
    """Fetch chunks matching a Milvus boolean filter expression."""
    connect()
    rows = client.query(
        collection_name=collection_name,
        filter=filter_expr,
        output_fields=output_fields,
        limit=limit,
    )
    return list(rows or [])


def expand_adjacent_chunks(
    collection_name: str,
    hits: list[dict],
    output_fields: list[str],
) -> list[dict]:
    """Expand hits with adjacent sibling chunks (chunk_index ± 1) within the same heading."""
    if not hits:
        return hits

    claimed: set[tuple[str, int]] = set()
    needed_by_file: dict[str, set[int]] = {}

    for hit in hits:
        entity = hit.get("entity") or {}
        fp = entity.get("file_path")
        idx = entity.get("chunk_index")
        if isinstance(fp, str) and fp and isinstance(idx, int) and not isinstance(idx, bool):
            claimed.add((fp, idx))

    for hit in hits:
        entity = hit.get("entity") or {}
        fp = entity.get("file_path")
        idx = entity.get("chunk_index")
        if not (isinstance(fp, str) and fp and isinstance(idx, int) and not isinstance(idx, bool)):
            continue
        for adj in (idx - 1, idx + 1):
            if adj >= 0 and (fp, adj) not in claimed:
                needed_by_file.setdefault(fp, set()).add(adj)

    if not needed_by_file:
        return hits

    clauses = [
        f'(file_path == "{_escape_filter_str(fp)}" and chunk_index in {sorted(indices)})'
        for fp, indices in needed_by_file.items()
    ]
    filter_expr = " or ".join(clauses)

    required_fields = ["content_text", "file_path", "chunk_index", "section_path"]
    query_fields = list(dict.fromkeys([*output_fields, *required_fields]))

    try:
        rows = fetch_chunks(
            collection_name,
            filter_expr,
            query_fields,
            limit=sum(len(v) for v in needed_by_file.values()),
        )
    except Exception as exc:
        print(f"Adjacent chunk expansion failed for {collection_name}: {exc}")
        return hits

    fetched: dict[tuple[str, int], dict] = {}
    for row in rows:
        data = row.get("entity", row) if isinstance(row, dict) else {}
        fp = data.get("file_path")
        idx = data.get("chunk_index")
        if isinstance(fp, str) and fp and isinstance(idx, int) and not isinstance(idx, bool):
            fetched[(fp, idx)] = data

    expanded: list[dict] = []
    for hit in hits:
        entity = hit.get("entity") or {}
        fp = entity.get("file_path")
        idx = entity.get("chunk_index")
        if not (isinstance(fp, str) and fp and isinstance(idx, int) and not isinstance(idx, bool)):
            expanded.append(hit)
            continue

        hit_section = entity.get("section_path")

        def _claim_neighbor(key: tuple[str, int]) -> str | None:
            row = fetched.get(key)
            if row is None or key in claimed:
                return None
            if hit_section is not None and row.get("section_path") != hit_section:
                return None
            text = row.get("content_text", "")
            if not text:
                return None
            claimed.add(key)
            return text

        prev_text = _claim_neighbor((fp, idx - 1))
        next_text = _claim_neighbor((fp, idx + 1))

        if prev_text is None and next_text is None:
            expanded.append(hit)
            continue

        parts = [p for p in (prev_text, entity.get("content_text", ""), next_text) if p]
        hit_copy = hit.copy()
        hit_copy["entity"] = entity.copy()
        hit_copy["entity"]["content_text"] = "\n\n".join(parts)
        expanded.append(hit_copy)

    return expanded


@flo_tracing.traced(
    "retriever",
    inputs=("query", "top_k"),
    output=lambda r: flo_tracing.retriever_output(r[0], mode=r[1].get("retrieval_mode"), intent=r[1].get("intent")),
)
def search_docs_auto(
    query: str,
    top_k: int,
    output_fields: list[str],
) -> tuple[list[dict], dict]:
    """Plan → search → rerank. Used when SEARCH_MODE=auto."""
    plan = pick_search_plan(query)
    _load(COLLECTION_NAME)
    plan = downgrade_plan_for_collection(
        plan,
        has_bm25=collection_has_bm25(COLLECTION_NAME),
        has_release_fields=collection_has_release_fields(COLLECTION_NAME),
    )

    import reranker_client

    fetch_limit = plan.candidate_depth or top_k
    if reranker_client.enabled() and not plan.rerank_by_release_date:
        fetch_limit = max(fetch_limit, RERANK_CANDIDATE_DEPTH)
    filter_expr = plan.filter_expr
    filter_fallback = False
    embedding = None
    if plan.retrieval_mode in ("dense", "hybrid"):
        embedding = _require_embedding(query)

    try:
        if plan.retrieval_mode == "bm25":
            hits = bm25_search(COLLECTION_NAME, query, fetch_limit, output_fields, filter_expr=filter_expr)
            if not hits and filter_expr:
                hits = bm25_search(COLLECTION_NAME, query, fetch_limit, output_fields, filter_expr="")
                filter_fallback = True
        elif plan.retrieval_mode == "hybrid":
            hits = hybrid_search(
                COLLECTION_NAME,
                query,
                embedding,
                fetch_limit,
                output_fields,
                filter_expr=filter_expr,
                candidate_depth=plan.candidate_depth,
            )
        else:
            hits = dense_search(COLLECTION_NAME, embedding, fetch_limit, output_fields, filter_expr=filter_expr)
    except Exception as exc:
        kind = "hybrid_search" if plan.retrieval_mode == "hybrid" else "search"
        raise RuntimeError(f"Milvus {kind} failed for {COLLECTION_NAME}: {exc}") from exc

    if plan.retrieval_mode == "bm25":
        hits = rerank_hits_after_search(plan, hits, query, fetch_limit)
        if not plan.rerank_by_release_date:
            hits = reranker_client.rerank_hits(query, hits)
        general_added = 0
        if plan.add_general_hits and not filter_fallback:
            general_depth = max(top_k, RERANK_CANDIDATE_DEPTH) if reranker_client.enabled() else top_k
            try:
                general = hybrid_search(
                    COLLECTION_NAME,
                    query,
                    _require_embedding(query),
                    general_depth,
                    output_fields,
                )
            except Exception as exc:
                # The release-note hits are still a valid answer to a "latest" question.
                print(f"General search for a latest/current query failed: {exc}")
                general = []
            general = reranker_client.rerank_hits(query, general)
            merged = merge_release_and_general_hits(hits[:top_k], general, top_k)
            general_added = sum(1 for hit in merged if hit.get("entity", {}).get("doc_type") != "release")
            hits = merged
        hits = hits[:top_k]
        meta = retrieval_metadata(
            plan,
            candidate_depth=fetch_limit,
            filter_expr=filter_expr or None,
            filter_fallback=filter_fallback,
            general_hits=general_added,
        )
        return hits, meta
    if plan.retrieval_mode == "hybrid":
        hits = reranker_client.rerank_hits(query, hits)[:top_k]
        meta = retrieval_metadata(
            plan,
            candidate_depth=fetch_limit,
            filter_expr=filter_expr or None,
        )
        return hits, meta

    hits = reranker_client.rerank_hits(query, hits)[:top_k]
    return hits, retrieval_metadata(plan)


@flo_tracing.traced(
    "retriever",
    inputs=("collection_name", "query", "top_k", "filter_expr"),
    output=flo_tracing.retriever_output,
)
def search_collection(
    collection_name: str,
    query: str,
    top_k: int,
    output_fields: list[str],
    filter_expr: str = "",
) -> list[dict]:
    """Embed the query and search (dense, or hybrid when that collection's mode is hybrid)."""
    mode = (
        "hybrid" if _search_mode_for(collection_name) == "hybrid" and collection_has_bm25(collection_name) else "dense"
    )
    _load(collection_name)
    embedding = _require_embedding(query)
    use_hybrid = mode == "hybrid"
    try:
        if use_hybrid:
            hits = hybrid_search(
                collection_name,
                query,
                embedding,
                top_k,
                output_fields,
                filter_expr=filter_expr,
            )
        else:
            hits = dense_search(collection_name, embedding, top_k, output_fields, filter_expr=filter_expr)
    except Exception as exc:
        kind = "hybrid_search" if use_hybrid else "search"
        raise RuntimeError(f"Milvus {kind} failed for {collection_name}: {exc}") from exc
    return hits


def query_rows(collection_name: str, expr: str, fields: list[str], limit: int) -> list[dict]:
    """Bounded metadata/neighbor lookup; skip query embedding for exact issue IDs."""
    try:
        _load(collection_name)
        return [
            dict(row)
            for row in client.query(
                collection_name=collection_name, filter=expr, output_fields=fields, limit=limit, timeout=5
            )
        ]
    except Exception as exc:
        raise RuntimeError("Metadata lookup failed") from exc


def supports_threads() -> bool:
    # Legacy reads must not ask Milvus for fields that do not exist.
    if ISSUES_COLLECTION_NAME == ISSUES_COLLECTION:
        return False
    try:
        return {"issue_id", "comment_id", "comment_order", "chunk_index", "title"} <= _fields(ISSUES_COLLECTION_NAME)
    except Exception as exc:
        raise RuntimeError("Issue collection unavailable") from exc
