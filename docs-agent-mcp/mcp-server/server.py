"""MCP tools: search docs, issues, and code."""

import os
import re
from concurrent.futures import ThreadPoolExecutor

from fastmcp import FastMCP
from fastmcp.tools import ToolResult

from citations import (
    format_all_hits,
    format_code_hits,
    format_docs_hits,
    format_issues_hits,
    search_tool_result,
    text_tool_result,
)
from intent_router import RetrievalPlan, retrieval_metadata
import flo_tracing
import milvus_search
import reranker_client
from milvus_search import search_collection, search_docs_auto

PORT = int(os.getenv("PORT", "8000"))
MAX_QUERY_CHARS = int(os.getenv("MAX_QUERY_CHARS", "512"))
MAX_TOP_K = int(os.getenv("MAX_TOP_K", "20"))
DOCS_CONTEXT_MAX_CHARS = int(os.getenv("DOCS_CONTEXT_MAX_CHARS", "4000"))

SAFE_FILTER = re.compile(r"^[A-Za-z0-9_/.\-]+$")

DOCS_OUTPUT_FIELDS = [
    "content_text",
    "citation_url",
    "file_path",
    "release_date",
    "doc_type",
    "version",
    "section_path",
]
ISSUES_OUTPUT_FIELDS = ["content_text", "citation_url", "repo_name", "issue_number", "issue_state", "issue_labels"]
CODE_OUTPUT_FIELDS = [
    "content_text",
    "citation_url",
    "file_path",
    "resource_kind",
    "resource_name",
    "resource_namespace",
    "file_type",
]

mcp = FastMCP("Kubeflow Docs MCP Server")


def _safe_filter_value(name: str, value: str) -> str:
    if not SAFE_FILTER.fullmatch(value):
        raise ValueError(f"Invalid {name} filter value: {value!r}")
    return value


def _search_args(query: str, top_k: int) -> tuple[str, int]:
    """Normalize bounded tool arguments before spending embedding/vector resources."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")
    query = " ".join(query.split())
    if len(query) > MAX_QUERY_CHARS:
        raise ValueError(f"query exceeds the {MAX_QUERY_CHARS}-character limit")
    try:
        top_k = int(top_k)
    except (TypeError, ValueError) as exc:
        raise ValueError("top_k must be an integer") from exc
    return query, min(MAX_TOP_K, max(1, top_k))


@mcp.tool()
@flo_tracing.traced("tool", inputs=("query", "top_k"))
def search_kubeflow_docs(query: str, top_k: int = 5) -> ToolResult:
    """Search Kubeflow documentation. Search mode is chosen here, not by the LLM."""
    try:
        query, top_k = _search_args(query, top_k)
    except ValueError as exc:
        return text_tool_result(f"Search rejected: {exc}")
    try:
        if milvus_search.SEARCH_MODE == "auto":
            hits, retrieval_meta = search_docs_auto(query, top_k, DOCS_OUTPUT_FIELDS)
        else:
            hits = search_collection(milvus_search.COLLECTION_NAME, query, top_k, DOCS_OUTPUT_FIELDS)
            retrieval_meta = retrieval_metadata(
                RetrievalPlan(
                    intent="explicit",
                    retrieval_mode=milvus_search.SEARCH_MODE,
                    reason=f"SEARCH_MODE={milvus_search.SEARCH_MODE}",
                )
            )
    except RuntimeError as exc:
        return text_tool_result(f"Search failed: {exc}")

    if not hits:
        return text_tool_result("No results found for your query.")

    import compressor

    hits = compressor.compress_hits(query, hits, DOCS_CONTEXT_MAX_CHARS)

    body, citations = format_docs_hits(hits)
    return search_tool_result(body, citations, retrieval=retrieval_meta)


@mcp.tool()
@flo_tracing.traced("tool", inputs=("query", "top_k", "repo", "state"))
def search_github_issues(query: str, top_k: int = 5, repo: str = "", state: str = "") -> ToolResult:
    """Search Kubeflow GitHub issues."""
    try:
        query, top_k = _search_args(query, top_k)
    except ValueError as exc:
        return text_tool_result(f"Search rejected: {exc}")
    filters = []
    if repo:
        repo = _safe_filter_value("repo", repo)
        filters.append(f'repo_name == "{repo}"')
    if state:
        state = _safe_filter_value("state", state)
        filters.append(f'issue_state == "{state}"')
    filter_expr = " and ".join(filters)

    try:
        hits = search_collection(
            milvus_search.ISSUES_COLLECTION_NAME,
            query,
            top_k,
            ISSUES_OUTPUT_FIELDS,
            filter_expr=filter_expr,
        )
    except RuntimeError as exc:
        return text_tool_result(f"Search failed: {exc}")

    if not hits:
        return text_tool_result("No issues found for your query.")

    body, citations = format_issues_hits(hits)
    return search_tool_result(body, citations)


@mcp.tool()
@flo_tracing.traced("tool", inputs=("query", "top_k", "resource_kind", "repo"))
def search_kubeflow_code(query: str, top_k: int = 5, resource_kind: str = "", repo: str = "") -> ToolResult:
    """Search Kubeflow code and YAML manifests."""
    try:
        query, top_k = _search_args(query, top_k)
    except ValueError as exc:
        return text_tool_result(f"Search rejected: {exc}")
    filters = []
    if resource_kind:
        resource_kind = _safe_filter_value("resource_kind", resource_kind)
        filters.append(f"resource_kind == '{resource_kind}'")
    if repo:
        repo = _safe_filter_value("repo", repo)
        filters.append(f'repo_name == "{repo}"')
    filter_expr = " and ".join(filters)

    try:
        hits = search_collection(
            milvus_search.CODE_COLLECTION_NAME,
            query,
            top_k,
            CODE_OUTPUT_FIELDS,
            filter_expr=filter_expr,
        )
    except RuntimeError as exc:
        return text_tool_result(f"Search failed: {exc}")

    if not hits:
        return text_tool_result("No code results found for your query.")

    body, citations = format_code_hits(hits)
    return search_tool_result(body, citations)


def _rank_federated_hits(query: str, hits_by_source: dict[str, list[dict]]) -> list[dict]:
    if reranker_client.enabled():
        hits = [hit for source_hits in hits_by_source.values() for hit in source_hits]
        return reranker_client.rerank_hits(query, hits)
    ranked = []
    depth = max((len(hits) for hits in hits_by_source.values()), default=0)
    for rank in range(depth):
        for hits in hits_by_source.values():
            if rank < len(hits):
                ranked.append(hits[rank])
    return ranked


def _select_federated_hits(ranked: list[dict], top_k: int) -> list[dict]:
    sources = {hit["source"] for hit in ranked}
    if top_k < len(sources):
        return ranked[:top_k]
    selected_ids = set()
    seen = set()
    for hit in ranked:
        if hit["source"] not in seen:
            selected_ids.add(id(hit))
            seen.add(hit["source"])
    for hit in ranked:
        if len(selected_ids) >= top_k:
            break
        selected_ids.add(id(hit))
    return [hit for hit in ranked if id(hit) in selected_ids]


def _compress_federated_hits(query: str, hits: list[dict], max_chars: int) -> list[dict]:
    import compressor

    total = sum(len(hit["entity"].get("content_text", "")) for hit in hits)
    if total <= max_chars:
        return hits
    code_hits = [hit for hit in hits if hit["source"] == "code"]
    prose_hits = [hit for hit in hits if hit["source"] != "code"]
    code_budget = min(sum(len(hit["entity"].get("content_text", "")) for hit in code_hits), max_chars)
    if prose_hits:
        code_budget = min(code_budget, max_chars // 2)
    compressed = {}
    remaining = code_budget
    for hit in code_hits:
        text = hit["entity"].get("content_text", "")
        if len(text) > remaining:
            text = text[:remaining].rsplit("\n", 1)[0] if "\n" in text[:remaining] else ""
        remaining -= len(text)
        compressed[id(hit)] = {**hit, "entity": {**hit["entity"], "content_text": text}}
    prose_budget = max_chars - (code_budget - remaining)
    prose_queue = []
    if prose_hits and prose_budget > 0:
        prose_queue = compressor.compress_hits(
            query,
            [hit for hit in prose_hits if hit["entity"].get("content_text")],
            prose_budget,
        )
    result = []
    for hit in hits:
        if hit["source"] == "code":
            if compressed[id(hit)]["entity"].get("content_text") or not hit["entity"].get("content_text"):
                result.append(compressed[id(hit)])
        elif not hit["entity"].get("content_text"):
            result.append(hit)
        elif prose_queue:
            result.append(prose_queue.pop(0))
    if sum(len(hit["entity"].get("content_text", "")) for hit in result) <= max_chars:
        return result
    bounded = []
    remaining = max_chars
    for hit in result:
        text = hit["entity"].get("content_text", "")
        if len(text) <= remaining:
            bounded.append(hit)
            remaining -= len(text)
        elif hit["source"] != "code" and remaining > 0:
            truncated = text[:remaining].rsplit(" ", 1)[0]
            if truncated:
                bounded.append({**hit, "entity": {**hit["entity"], "content_text": truncated}})
            remaining = 0
    return bounded


@mcp.tool()
@flo_tracing.traced("tool", inputs=("query", "top_k", "repo", "state", "resource_kind"))
def search_kubeflow_all(
    query: str, top_k: int = 5, repo: str = "", state: str = "", resource_kind: str = ""
) -> ToolResult:
    """Search docs, GitHub issues and code together, ranked as one result set."""
    try:
        query, top_k = _search_args(query, top_k)
        repo = _safe_filter_value("repo", repo) if repo else ""
        state = _safe_filter_value("state", state) if state else ""
        resource_kind = _safe_filter_value("resource_kind", resource_kind) if resource_kind else ""
    except ValueError as exc:
        return text_tool_result(f"Search rejected: {exc}")

    issues_filter = " and ".join(
        part
        for part in [
            f'repo_name == "{repo}"' if repo else "",
            f'issue_state == "{state}"' if state else "",
        ]
        if part
    )
    code_filter = " and ".join(
        part
        for part in [
            f"resource_kind == '{resource_kind}'" if resource_kind else "",
            f'repo_name == "{repo}"' if repo else "",
        ]
        if part
    )

    def search_docs() -> list[dict]:
        if milvus_search.SEARCH_MODE == "auto":
            hits, _ = search_docs_auto(query, top_k, DOCS_OUTPUT_FIELDS, rerank=False)
            return hits
        return search_collection(milvus_search.COLLECTION_NAME, query, top_k, DOCS_OUTPUT_FIELDS)

    searches = {
        "docs": search_docs,
        "issues": lambda: search_collection(
            milvus_search.ISSUES_COLLECTION_NAME, query, top_k, ISSUES_OUTPUT_FIELDS, filter_expr=issues_filter
        ),
        "code": lambda: search_collection(
            milvus_search.CODE_COLLECTION_NAME, query, top_k, CODE_OUTPUT_FIELDS, filter_expr=code_filter
        ),
    }
    hits_by_source: dict[str, list[dict]] = {}
    failures: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=len(searches)) as pool:
        futures = {source: pool.submit(search) for source, search in searches.items()}
        for source, future in futures.items():
            try:
                hits_by_source[source] = [{**hit, "source": source} for hit in future.result()]
            except Exception as exc:
                hits_by_source[source] = []
                failures[source] = str(exc)

    if not any(hits_by_source.values()):
        if failures:
            return text_tool_result(f"Search failed: {'; '.join(failures.values())}")
        return text_tool_result("No results found for your query.")

    ranked = _rank_federated_hits(query, hits_by_source)
    hits = _select_federated_hits(ranked, top_k)

    hits = _compress_federated_hits(query, hits, DOCS_CONTEXT_MAX_CHARS)
    if not hits:
        return text_tool_result(
            "No complete evidence fits the context budget for your query. "
            "Try a narrower query or a single-source search tool."
        )
    body, citations = format_all_hits(hits)
    if failures:
        body = f"Note: {', '.join(sorted(failures))} search unavailable.\n\n{body}"
    retrieval = retrieval_metadata(
        RetrievalPlan(
            intent="federated",
            retrieval_mode="federated",
            reason="docs, issues and code searched in one call",
        ),
        sources={source: len(source_hits) for source, source_hits in hits_by_source.items()},
        failures=failures,
    )
    return search_tool_result(body, citations, retrieval=retrieval)


if __name__ == "__main__":
    mcp.run(transport="http", host="0.0.0.0", port=PORT)
