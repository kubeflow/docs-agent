import re
from urllib.parse import urlsplit
from datetime import datetime, timezone

from fastmcp.tools import ToolResult

MARKDOWN_LINK = re.compile(r"\[([^\]]+)\]\(\s*https?://[^)]+\)")
BARE_HTTP_URL = re.compile(r"https?://[^\s<>()]+")


def sanitize_evidence_text(value: object) -> str:
    """Keep URLs out of LLM-facing evidence; structured citations retain them."""
    text = str(value or "")
    text = MARKDOWN_LINK.sub(r"\1", text)
    return BARE_HTTP_URL.sub("", text)


def issue_page_url(repo_name: object, issue_number: object, citation_url: object = "") -> str:
    """Prefer the stored citation; otherwise the GitHub issue page from repo + number."""
    url = str(citation_url or "").strip()
    if url.startswith("http"):
        return url
    repo = str(repo_name or "").strip().strip("/")
    try:
        n = int(issue_number)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return url
    if "/" in repo and n > 0:
        return f"https://github.com/{repo}/issues/{n}"
    return url


def format_release_date(value: object) -> str:
    """Milvus stores release_date as epoch seconds; models misread raw integers."""
    try:
        return datetime.fromtimestamp(int(value), tz=timezone.utc).strftime("%Y-%m-%d")
    except (TypeError, ValueError, OverflowError, OSError):
        return str(value)


def format_docs_hits(hits: list[dict]) -> tuple[str, list[dict]]:
    results: list[str] = []
    citations: list[dict] = []
    for i, hit in enumerate(hits, 1):
        cid = f"c{i}"
        entity = hit["entity"]
        entry = f"### Result {i} [{cid}] (score: {hit['distance']:.4f})"
        section_path = entity.get("section_path")
        if section_path:
            entry += f"\n**Section:** {section_path}"
        version = entity.get("version")
        if version:
            entry += f"\n**Version:** {version}"
        release_date = entity.get("release_date")
        if release_date is not None:
            entry += f"\n**Release date:** {format_release_date(release_date)}"
        entry += f"\n\n{sanitize_evidence_text(entity.get('content_text', ''))}\n"
        results.append(entry)

        citation: dict = {
            "id": cid,
            "url": entity.get("citation_url", ""),
            "score": hit["distance"],
        }
        if section_path:
            citation["section"] = section_path
        if version:
            citation["version"] = version
        if release_date is not None:
            citation["release_date"] = release_date
        doc_type = entity.get("doc_type")
        if doc_type:
            citation["doc_type"] = doc_type
        file_path = entity.get("file_path")
        if file_path:
            citation["file_path"] = file_path
        citations.append(citation)

    return "\n---\n".join(results), citations


def format_issues_hits(hits: list[dict]) -> tuple[str, list[dict]]:
    results: list[str] = []
    citations: list[dict] = []
    for i, hit in enumerate(hits, 1):
        cid = f"c{i}"
        entity = hit["entity"]
        entry = f"### Result {i} [{cid}] (score: {hit['distance']:.4f})"
        repo_name = entity.get("repo_name", "")
        if repo_name:
            entry += f"\n**Repo:** {repo_name}"

        issue_num = entity.get("issue_number", "")
        issue_state = entity.get("issue_state", "")
        labels = entity.get("issue_labels") or ""
        # Milvus ARRAY fields arrive as protobuf containers, which FastMCP cannot encode.
        if not isinstance(labels, str):
            labels = list(labels)
        if issue_num:
            head = f"#{issue_num}"
            if repo_name:
                head += f" {repo_name}"
            if issue_state:
                head += f" ({issue_state})"
            entry += f"\n**Issue:** {head}"
        elif issue_state:
            entry += f"\n**State:** {issue_state}"
        if labels:
            display_labels = labels if isinstance(labels, str) else ", ".join(labels)
            entry += f"\n**Labels:** {display_labels}"

        entry += f"\n\n{sanitize_evidence_text(entity.get('content_text', ''))}\n"
        results.append(entry)

        citation: dict = {
            "id": cid,
            "url": issue_page_url(repo_name, issue_num, entity.get("citation_url", "")),
            "score": hit["distance"],
        }
        if repo_name:
            citation["repo_name"] = repo_name
        if issue_num:
            citation["issue_number"] = issue_num
        if issue_state:
            citation["issue_state"] = issue_state
        if "comment_id" in entity:
            citation["comment_id"] = entity["comment_id"]
        if labels:
            citation["issue_labels"] = labels
        citations.append(citation)

    return "\n---\n".join(results), citations


def format_code_hits(hits: list[dict]) -> tuple[str, list[dict]]:
    results: list[str] = []
    citations: list[dict] = []
    for i, hit in enumerate(hits, 1):
        cid = f"c{i}"
        entity = hit["entity"]
        entry = f"### Result {i} [{cid}] (score: {hit['distance']:.4f})"

        kind = entity.get("resource_kind", "")
        name = entity.get("resource_name", "")
        ns = entity.get("resource_namespace", "")
        ftype = entity.get("file_type", "")
        repo = entity.get("repo_name", "")
        file_path = entity.get("file_path", "")
        if repo:
            entry += f"\n**Repo:** {repo}"
        if file_path:
            entry += f"\n**Path:** {file_path}"
        if kind or name:
            entry += f"\n**Resource:** {kind}"
            if name:
                entry += f" `{name}`"
            if ns:
                entry += f" (namespace: {ns})"
        if ftype:
            entry += f"\n**Type:** {ftype}"

        entry += f"\n\n```\n{sanitize_evidence_text(entity.get('content_text', ''))}\n```\n"
        results.append(entry)

        citation: dict = {
            "id": cid,
            "url": entity.get("citation_url", ""),
            "score": hit["distance"],
        }
        if repo:
            citation["repo_name"] = repo
        if file_path:
            citation["file_path"] = file_path
        if kind:
            citation["resource_kind"] = kind
        if name:
            citation["resource_name"] = name
        if ns:
            citation["resource_namespace"] = ns
        if ftype:
            citation["file_type"] = ftype
        citations.append(citation)

    return "\n---\n".join(results), citations


def text_tool_result(message: str, *, is_error: bool = False) -> ToolResult:
    return ToolResult(content=message, is_error=is_error)


def search_tool_result(
    body: str,
    citations: list[dict],
    retrieval: dict | None = None,
) -> ToolResult:
    structured: dict = {"citations": citations}
    if retrieval is not None:
        structured["retrieval"] = retrieval
    return ToolResult(content=body, structured_content=structured)


def indexed_packet(corpus: str, result: ToolResult) -> ToolResult:
    """Keep source provenance in MCP metadata. IDs are local to this tool result."""
    rows = (result.structured_content or {}).get("citations", [])
    metadata = (result.structured_content or {}).get("retrieval", {})
    if not rows:
        return ToolResult(
            content=result.content[0].text,
            structured_content={
                "corpus": corpus,
                "citations": [],
                "gaps": [metadata.get("status", "no_match")],
                "retrieval": metadata,
            },
        )
    text = result.content[0].text
    selected = []
    for row in rows:
        url = row.get("url", "")
        if not isinstance(url, str) or len(url) > 2048 or re.search(r"[\s\\\x00-\x1f]", url):
            continue
        try:
            parsed = urlsplit(url)
            host = parsed.hostname
            if parsed.scheme != "https" or parsed.username is not None or parsed.port not in (None, 443):
                continue
        except ValueError:
            continue
        if host not in {
            "kubeflow.org",
            "www.kubeflow.org",
            "github.com",
            "raw.githubusercontent.com",
            "kserve.github.io",
            "kserve.org",
        }:
            continue
        if host in {"github.com", "raw.githubusercontent.com"} and not parsed.path.startswith(
            ("/kubeflow/", "/kserve/")
        ):
            continue
        selected.append(
            {
                "id": row["id"],
                "url": url,
                "source": "indexed",
                "publisher": host,
                "title": row.get("section") or row.get("file_path") or row.get("repo_name") or host,
                "corpus": corpus,
            }
        )
    # Do not pass unattributed excerpts to the synthesizer if a source was rejected.
    if len(selected) != len(rows):
        return ToolResult(
            content="Unverified source metadata. Report this evidence gap.",
            structured_content={"corpus": corpus, "citations": [], "gaps": ["Unverified sources"]},
        )
    # Agent-as-tool transports may omit structuredContent. Keep trusted links
    # separate from retrieved prose, whose URLs have already been removed.
    if selected:
        references = "\n".join(f"[{row['id']}] {row['url']}" for row in selected)
        text = f"{text}\n\nSource references\n{references}"
    return ToolResult(
        content=text or "No indexed evidence available. Report this gap.",
        structured_content={
            "corpus": corpus,
            "citations": selected,
            "retrieval": metadata,
            "gaps": [] if selected else ["No verified sources"],
        },
    )
