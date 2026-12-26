"""MCP tools: search docs, issues, and code."""

import os
import re

from fastmcp import FastMCP
from fastmcp.tools import ToolResult

from citations import (
    indexed_packet,
    format_code_hits,
    format_docs_hits,
    format_issues_hits,
    search_tool_result,
    text_tool_result,
)
from intent_router import RetrievalPlan, retrieval_metadata, resource_overview, rank_overview, overview_retry
import requests
from issue_listing import issue_page
from citations import sanitize_evidence_text
import flo_tracing
import milvus_search
from milvus_search import search_collection, search_docs_auto

PORT = int(os.getenv("PORT", "8000"))
MAX_QUERY_CHARS = int(os.getenv("MAX_QUERY_CHARS", "512"))
MAX_TOP_K = int(os.getenv("MAX_TOP_K", "20"))
DOCS_CONTEXT_MAX_CHARS = int(os.getenv("DOCS_CONTEXT_MAX_CHARS", "4000"))

SDK_SOURCE = re.compile(r"\bsdk\s+(?:source|code|implementation)\b", re.I)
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
        overview = resource_overview(query)
        depth = max(top_k, min(MAX_TOP_K, 15)) if overview else top_k
        if milvus_search.SEARCH_MODE == "auto":
            hits, retrieval_meta = search_docs_auto(query, depth, DOCS_OUTPUT_FIELDS)
        else:
            hits = search_collection(milvus_search.COLLECTION_NAME, query, depth, DOCS_OUTPUT_FIELDS)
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

    if overview:
        retry = overview_retry(query, hits)
        if retry:
            try:
                if milvus_search.SEARCH_MODE == "auto":
                    extra, _ = search_docs_auto(retry, top_k, DOCS_OUTPUT_FIELDS)
                else:
                    extra = search_collection(milvus_search.COLLECTION_NAME, retry, top_k, DOCS_OUTPUT_FIELDS)
                seen = {hit["id"] for hit in hits if "id" in hit}
                hits = hits + [hit for hit in extra if hit.get("id") not in seen]
                retrieval_meta["overview_retry"] = True
            except RuntimeError:
                retrieval_meta["overview_retry"] = False
        hits = rank_overview(query, hits)[:top_k]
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
            ["content_text", "citation_url", "repo_name", "issue_number", "issue_state", "issue_labels"],
            filter_expr=filter_expr,
        )
    except RuntimeError as exc:
        return text_tool_result(f"Search failed: {exc}")

    if not hits:
        return text_tool_result("No issues found for your query.")

    body, citations = format_issues_hits(hits)
    return search_tool_result(body, citations)


def _config_path_hint(query: str) -> str:
    """Prefer the configuration source for defaults, then fall back to normal retrieval."""
    if re.search(r"\bkatib[-_]config(?:\.ya?ml)?\b", query, re.I):
        return 'file_path like "%/katib-config.yaml"'
    if re.search(r"\b(?:notebooks?|jupyter|spawner)\b", query, re.I) and re.search(
        r"\b(?:pvc|storageclass|storage|workspace|volume|persistentvolumeclaim)\b", query, re.I
    ):
        return 'file_path like "%/spawner_ui_config.yaml"'
    return ""


@mcp.tool()
@flo_tracing.traced("tool", inputs=("query", "top_k", "resource_kind", "repo"))
def search_kubeflow_code(query: str, top_k: int = 5, resource_kind: str = "", repo: str = "") -> ToolResult:
    """Search Kubeflow code and YAML manifests."""
    try:
        query, top_k = _search_args(query, top_k)
    except ValueError as exc:
        return text_tool_result(f"Search rejected: {exc}")
    filters = []
    if SDK_SOURCE.search(query):
        # A deployment manifest cannot verify an SDK API or method signature.
        filters.append('(file_path like "sdk/%" or file_path like "%/sdk/%")')
    if resource_kind:
        resource_kind = _safe_filter_value("resource_kind", resource_kind)
        filters.append(f"resource_kind == '{resource_kind}'")
    if repo:
        repo = _safe_filter_value("repo", repo)
        filters.append(f'repo_name == "{repo}"')
    filter_expr = " and ".join(filters)

    try:
        fields = [
            "content_text",
            "citation_url",
            "file_path",
            "repo_name",
            "resource_kind",
            "resource_name",
            "resource_namespace",
            "file_type",
        ]
        hint = _config_path_hint(query) if not resource_kind and not SDK_SOURCE.search(query) else ""
        hits = []
        if hint:
            hits = search_collection(
                milvus_search.CODE_COLLECTION_NAME,
                query,
                top_k,
                fields,
                filter_expr=" and ".join([*filters, hint]),
            )
        if not hits:
            hits = search_collection(milvus_search.CODE_COLLECTION_NAME, query, top_k, fields, filter_expr=filter_expr)
    except RuntimeError as exc:
        return text_tool_result(f"Search failed: {exc}")

    if not hits:
        if SDK_SOURCE.search(query):
            return search_tool_result("SDK implementation could not be verified. Report missing coverage.", [])
        return text_tool_result("No code results found for your query.")

    body, citations = format_code_hits(hits)
    return search_tool_result(body, citations)


@mcp.tool()
def list_github_issues(repo: str, label: str, state: str = "open", page: int = 1) -> ToolResult:
    """List a page of GitHub issues by exact label in one Kubeflow repo. Excludes PRs."""
    try:
        items, next_page, link = issue_page(repo, label, state, page)
    except (requests.RequestException, ValueError, RuntimeError, KeyError, TypeError):
        return text_tool_result(
            "Exact list unavailable. Check the repository and label or retry later. Do not infer a count.",
            is_error=True,
        )
    citations = [{"id": "c1", "url": link, "title": "Filtered GitHub issue list"}]
    lines = [f"GitHub issues, page {page} [c1]"]
    for i, item in enumerate(items, 2):
        lines.append(f"#{item['number']} ({item['state']}) [c{i}] {sanitize_evidence_text(item['title'])}")
        citations.append({"id": f"c{i}", "url": item["url"], "issue_number": item["number"]})
    lines.append(f"Partial list. Continue with page {next_page}." if next_page else "End of results.")
    return search_tool_result(
        "\n".join(lines),
        citations,
        retrieval={"page": page, "next_page": next_page, "complete": page == 1 and not next_page},
    )


@mcp.tool()
def docs_evidence(query: str) -> ToolResult:
    """Retrieve documentation excerpts and their trusted source references for the Docs scout."""
    return indexed_packet("docs", search_kubeflow_docs(query, top_k=3))


@mcp.tool()
def issue_evidence(query: str, repo: str = "", state: str = "") -> ToolResult:
    """Retrieve matching discussion excerpts and references for the Issues scout."""
    return indexed_packet("issues", search_github_issues(query, top_k=3, repo=repo, state=state))


@mcp.tool()
def code_evidence(query: str, resource_kind: str = "", repo: str = "") -> ToolResult:
    """Retrieve implementation excerpts and references for the Code scout."""
    result = search_kubeflow_code(query, top_k=3, resource_kind=resource_kind, repo=repo)
    if SDK_SOURCE.search(query) and not (result.structured_content or {}).get("citations"):
        return search_tool_result("SDK implementation could not be verified. Report missing coverage.", [])
    return indexed_packet("code", result)


if __name__ == "__main__":
    mcp.run(transport="http", host="0.0.0.0", port=PORT)
