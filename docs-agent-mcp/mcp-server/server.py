"""MCP tools: search docs, issues, and code."""

import json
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
import retrieval
import milvus_search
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
    "chunk_index",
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
    except RuntimeError:
        return _gap("Documentation search unavailable. Retry later.", "backend_error")

    if not hits:
        return _gap("No results found for your query.", "no_match")

    hits = milvus_search.expand_adjacent_chunks(
        milvus_search.COLLECTION_NAME,
        hits,
        DOCS_OUTPUT_FIELDS,
    )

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


def _gap(message, status):
    return search_tool_result(message, [], retrieval={"status": status})


def _empty(corpus, collection, names):
    # Only report absent coverage after checking the repository, without the
    # user's other constraints. A missing file or issue is not an empty index.
    if len({retrieval.resolve_repo(n, corpus) for n in names}) == 1:
        rows = milvus_search.query_rows(collection, "repo_name in " + json.dumps(names), ["id"], 1)
        if not rows:
            return _gap("No indexed coverage for the requested repository.", "missing_coverage")
    label = "issues" if corpus == "issues" else "code results"
    return _gap(f"No {label} found for your query.", "no_match")


@mcp.tool()
@flo_tracing.traced("tool", inputs=("query", "top_k", "repo", "state"))
def search_github_issues(query: str, top_k: int = 5, repo: str = "", state: str = "") -> ToolResult:
    """Search discussions. Set repo to owner/name for explicit scope. Use #number for exact issues."""
    try:
        query, top_k = _search_args(query, top_k)
        names, expr = retrieval.scope(query, repo, "issues")
        if state and state != "all":
            if state not in ("open", "closed"):
                raise ValueError("Invalid state filter value")
            expr += f' and issue_state == "{state}"'
        numbers = set(retrieval.ISSUE.findall(query))
        if numbers:
            if len(numbers) != 1 or len({retrieval.resolve_repo(n, "issues") for n in names}) != 1:
                return _gap("Specify one repository and issue number.", "ambiguous_scope")
            expr += f" and issue_number == {int(next(iter(numbers)))}"
    except ValueError as exc:
        return _gap(f"Search rejected: {exc}", "invalid_scope")

    collection = milvus_search.ISSUES_COLLECTION_NAME
    try:
        threaded = milvus_search.supports_threads()
        fields = retrieval.ISSUE_FIELDS + (retrieval.THREAD_FIELDS if threaded else [])
        depth = retrieval.limit("ISSUE_CANDIDATES", 20, 100) if threaded else top_k
        # An issue number narrows the search. For follow-up questions rank
        # within that thread instead of taking its first arbitrary N rows.
        exact_lookup = not re.search(r"\w", retrieval.ISSUE.sub("", retrieval.REPO.sub("", query)).strip())
        if numbers and (exact_lookup or retrieval.GITHUB_REPO.match(query) and " " not in query):
            rows = milvus_search.query_rows(collection, expr, fields, depth)
            hits = [{"entity": row, "distance": 1.0} for row in rows]
            if threaded:
                hits.sort(key=lambda h: (h["entity"]["comment_order"], h["entity"]["chunk_index"]))
        else:
            hits = search_collection(collection, query, depth, fields, filter_expr=expr)
        if not hits:
            return _empty("issues", collection, names)
        valid = [
            h
            for h in hits
            if retrieval.verified(h["entity"], names, "issues")
            and (not state or state == "all" or h["entity"]["issue_state"] == state)
            and (not numbers or str(h["entity"]["issue_number"]) in numbers)
        ]
        if not valid:
            return _gap("Unverified issue sources.", "untrusted_source")
        if threaded:
            groups, degraded = retrieval.issue_context(valid, expr, top_k)
            body, citations = retrieval.issue_packet(groups)
            if not citations:
                return _gap("No excerpt fits the issue context budget.", "context_limit")
            return search_tool_result(
                body,
                citations,
                retrieval={
                    "partial": True,
                    "context_degraded": degraded,
                    "thread_count": len({(c["repo_name"], c["issue_number"]) for c in citations}),
                },
            )
        body, citations = format_issues_hits(valid[:top_k])
        return search_tool_result(body, citations)
    except RuntimeError:
        return _gap("Issue search unavailable. Retry later.", "backend_error")


@mcp.tool()
@flo_tracing.traced("tool", inputs=("query", "top_k", "resource_kind", "repo"))
def search_kubeflow_code(query: str, top_k: int = 5, resource_kind: str = "", repo: str = "") -> ToolResult:
    """Search source and manifests. Set repo to owner/name and resource_kind only when explicitly specified."""
    try:
        query, top_k = _search_args(query, top_k)
        names, expr = retrieval.scope(query, repo, "code")
        if resource_kind:
            expr += " and resource_kind == " + json.dumps(_safe_filter_value("resource_kind", resource_kind))
        paths = set(retrieval.FILE.findall(query))
        if paths:
            clauses = []
            for path in sorted(paths):
                key = "file_path" if "/" in path else "file_name"
                clauses.append(key + " == " + json.dumps(path))
            expr += " and (" + " or ".join(clauses) + ")"
    except ValueError as exc:
        return _gap(f"Search rejected: {exc}", "invalid_scope")
    collection = milvus_search.CODE_COLLECTION_NAME
    try:
        depth = max(top_k, retrieval.limit("CODE_CANDIDATES", 20, 100))
        hits = search_collection(collection, query, depth, retrieval.CODE_FIELDS, filter_expr=expr)
        if not hits:
            return _empty("code", collection, names)
        valid = []
        for h in hits:
            row = h["entity"]
            if (
                not retrieval.verified(row, names, "code")
                or resource_kind
                and resource_kind != row.get("resource_kind")
            ):
                continue
            if paths and not paths.intersection({row["file_path"], row["file_path"].rsplit("/", 1)[-1]}):
                continue
            valid.append(h)
        if not valid:
            return _gap("Unverified code sources.", "untrusted_source")
        body, citations = format_code_hits(retrieval.rank_code(query, valid)[:top_k])
        return search_tool_result(body, citations)
    except RuntimeError:
        return _gap("Code search unavailable. Retry later.", "backend_error")


@mcp.tool()
@flo_tracing.traced("tool", inputs=("repo", "state", "page"))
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
    return indexed_packet("code", result)


if __name__ == "__main__":
    mcp.run(transport="http", host="0.0.0.0", port=PORT)
