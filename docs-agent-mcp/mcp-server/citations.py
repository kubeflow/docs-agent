import re
from datetime import datetime, timezone

from fastmcp.tools import ToolResult

MARKDOWN_LINK = re.compile(r"\[([^\]]+)\]\(\s*https?://[^)]+\)")
BARE_HTTP_URL = re.compile(r"https?://[^\s<>()]+")


def _sanitize_prose(text: str) -> str:
    text = MARKDOWN_LINK.sub(r"\1", text)
    return BARE_HTTP_URL.sub("", text)


def sanitize_evidence_text(text):
    """Strip URLs from prose and leave fenced code blocks as written.

    A chunk is not a whole Markdown document: the ingest strips the indent of a
    block's first line but keeps the indentation of the lines inside it, so a block
    that sat inside a list arrives with its opening fence at the margin and its
    closing fence still indented. The opener keeps CommonMark's three-space rule;
    a closing fence is accepted at any indentation, which is the shape the ingest
    leaves behind. A block whose fence never closes is still treated as prose.
    """
    lines = text.splitlines(keepends=True)
    out, prose = [], []
    i = 0

    def flush():
        if prose:
            out.append(_sanitize_prose("".join(prose)))
            prose.clear()

    while i < len(lines):
        line = lines[i].rstrip("\r\n")
        m = re.match(r"^( {0,3})(`{3,}|~{3,})(.*)$", line)
        if not m or (m.group(2)[0] == "`" and "`" in m.group(3)):
            prose.append(lines[i])
            i += 1
            continue
        marker = m.group(2)
        opener_indent = len(m.group(1))
        # A closing fence at or above the opener's indentation wins, so an outer block
        # that contains a deeper fence is not cut short. Only when there is none do we
        # take a deeper one, which is the shape the ingest leaves for a block that sat
        # inside a list item: the first line is dedented, the lines inside it are not.
               # But a shallower fence after unindented prose is a later block's opener, not
                # this block's closer: the deeper fence already closed this block, and the
                # prose between the two blocks must still be sanitised.
        close = None
        deeper = None
        for j in range(i + 1, len(lines)):
            cm = re.match(r"^([ \t]*)(`{3,}|~{3,})[ \t]*$", lines[j].rstrip("\r\n"))
            if not cm or cm.group(2)[0] != marker[0] or len(cm.group(2)) < len(marker):
                continue
            if len(cm.group(1)) <= opener_indent:
                if deeper is not None and any(
                    line.strip() and not line[0].isspace() for line in lines[deeper + 1 : j]
                ):
                    close = deeper
                else:
                    close = j
                break
            if deeper is None:
                deeper = j
        if close is None:
            close = deeper
        if close is None:
            prose.extend(lines[i:])
            break
        flush()
        out.extend(lines[i : close + 1])
        i = close + 1
    flush()
    return "".join(out)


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
        labels = entity.get("issue_labels", "")
        if issue_num:
            entry += f"\n**Issue:** #{issue_num}"
        if issue_state:
            entry += f" ({issue_state})"
        if labels:
            entry += f"\n**Labels:** {labels}"

        entry += f"\n\n{sanitize_evidence_text(entity.get('content_text', ''))}\n"
        results.append(entry)

        citation: dict = {
            "id": cid,
            "url": entity.get("citation_url", ""),
            "score": hit["distance"],
        }
        if repo_name:
            citation["repo_name"] = repo_name
        if issue_num:
            citation["issue_number"] = issue_num
        if issue_state:
            citation["issue_state"] = issue_state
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
        file_path = entity.get("file_path")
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
