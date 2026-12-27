import re
from datetime import datetime, timezone

from fastmcp.tools import ToolResult

MARKDOWN_LINK = re.compile(r"\[([^\]]+)\]\(\s*https?://[^)]+\)")
BARE_HTTP_URL = re.compile(r"https?://[^\s<>()]+")
# A fence line: optional indent, a run of three or more backticks or tildes, then an
# info string. A backtick fence's info string may not contain a backtick, so an inline
# ```snippet``` in a sentence is not an opener.
FENCE_OPEN = re.compile(r"^[ \t]*(?P<fence>`{3,}|~{3,})(?P<info>[^\n]*)$")


def _sanitize_prose(text: str) -> str:
    text = MARKDOWN_LINK.sub(r"\1", text)
    return BARE_HTTP_URL.sub("", text)


def _closer(fence: str) -> re.Pattern[str]:
    """A closing fence: the same character, at least as long, nothing else on the line."""
    return re.compile(r"^[ \t]*" + re.escape(fence[0]) + "{" + str(len(fence)) + r",}[ \t]*$")


def _split_fenced_blocks(text: str) -> list[tuple[bool, str]]:
    """Split text into (is_fenced_code, segment) pairs, one pass over the lines.

    A closer must be the same character as the opener, at least as long, with only
    whitespace after it, so a line like ```not-a-close inside a block does not end it
    and an empty block closes on the next line. An opener with no closer is prose, so
    an unclosed fence never protects a URL.
    """
    segments: list[tuple[bool, str]] = []
    prose: list[str] = []
    code: list[str] | None = None
    closer: re.Pattern[str] | None = None
    for line in text.splitlines(keepends=True):
        stripped = line.rstrip("\r\n")
        if code is not None:
            code.append(line)
            if closer is not None and closer.match(stripped):
                if prose:
                    segments.append((False, "".join(prose)))
                    prose = []
                segments.append((True, "".join(code)))
                code, closer = None, None
            continue
        match = FENCE_OPEN.match(stripped)
        if match and not (match.group("fence")[0] == "`" and "`" in match.group("info")):
            code = [line]
            closer = _closer(match.group("fence"))
            continue
        prose.append(line)
    if code is not None:
        prose.extend(code)
    if prose:
        segments.append((False, "".join(prose)))
    return segments


def sanitize_evidence_text(value: object) -> str:
    """Keep URLs out of LLM-facing evidence; structured citations retain them.

    A fenced code block is left verbatim: docs pages and issues carry install
    commands whose argument is a URL (``kubectl apply -f https://...``), and
    deleting it leaves the model with a command that cannot run.
    """
    text = str(value or "")
    return "".join(part if is_code else _sanitize_prose(part) for is_code, part in _split_fenced_blocks(text))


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
