"""Repository-scoped code matching and bounded comment context. No policy model."""

from collections import defaultdict
import json
import os
from pathlib import Path
import re
import sys
from urllib.parse import unquote, urlsplit

import milvus_search
from citations import format_issues_hits

try:
    from repo_catalog import allowed_names, resolve_repo
except ModuleNotFoundError:
    # Local checkout. The image packages the same catalog beside this module.
    sys.path.append(str(Path(__file__).resolve().parents[1] / "pipelines" / "utils"))
    from repo_catalog import allowed_names, resolve_repo

ISSUE_FIELDS = ["content_text", "citation_url", "repo_name", "issue_number", "issue_state", "issue_labels"]
THREAD_FIELDS = ["issue_id", "comment_id", "comment_order", "chunk_index", "title"]
CONTEXT_NOTE = "Selected excerpts only. Other comments may be missing. Do not infer a resolution from order or state."
CODE_FIELDS = [
    "content_text",
    "citation_url",
    "file_path",
    "repo_name",
    "resource_kind",
    "resource_name",
    "resource_namespace",
    "file_type",
]
REPO = re.compile(r"(?<![\w./-])([\w.-]+/[\w.-]+)(?=$|[\s,#:?!])")
FILE = re.compile(
    r"(?<![\w./-])((?:[\w.-]+/)*[\w.-]+\.(?:pyi?|go|tsx?|jsx?|ya?ml|json|toml|sh|tf|rs|md|proto|java|ipynb))\b", re.I
)
GITHUB_REPO = re.compile(r"https?://github\.com/([\w.-]+/[\w.-]+)", re.I)
ISSUE = re.compile(r"(?:#|/issues/)([1-9][0-9]{0,17})\b")


def limit(name, default, maximum):
    return min(maximum, max(1, int(os.getenv(name, str(default)))))


def scope(query, repo, corpus):
    """Resolve explicit scope, fail closed even if a configured repository was disabled."""
    names = list(allowed_names(corpus))
    owners = {name.split("/")[0] for name in names}
    requested = {resolve_repo(repo, corpus)} if repo else set()
    requested.update(resolve_repo(name.rstrip("."), corpus) for name in GITHUB_REPO.findall(query))
    for match in REPO.finditer(query.lower()):
        name = match[1].rstrip(".")
        if FILE.fullmatch(name):
            continue
        if name.split("/")[0] in owners or re.search(r"\brepo(?:sitory)?\s+$", query[: match.start()], re.I):
            requested.add(resolve_repo(name, corpus))
    if repo and len(requested) > 1:
        raise ValueError("Conflicting repository constraints.")
    selected = [name for name in names if not requested or resolve_repo(name, corpus) in requested]
    if not selected:
        raise ValueError("No enabled source for this request.")
    expr = "repo_name == " + json.dumps(selected[0]) if len(selected) == 1 else "repo_name in " + json.dumps(selected)
    return selected, expr


def verified(row, names, corpus):
    """Bind every URL to its approved repository and the exact evidence target."""
    repo = row.get("repo_name", "")
    url = row.get("citation_url", "")
    if repo not in names or not isinstance(url, str) or re.search(r"[\s\\\x00-\x1f]", url):
        return False
    try:
        target = urlsplit(url)
        if target.scheme != "https" or target.netloc != "github.com" or target.query:
            return False
        owner, name, suffix = target.path.lstrip("/").split("/", 2)
        if resolve_repo(f"{owner}/{name}", corpus) != resolve_repo(repo, corpus):
            return False
        if corpus == "issues":
            if suffix != f"issues/{int(row['issue_number'])}":
                return False
            if "comment_id" in row:
                return target.fragment == (f"issuecomment-{int(row['comment_id'])}" if row["comment_id"] else "")
            return not target.fragment or bool(re.fullmatch(r"issuecomment-\d+", target.fragment))
        path = row["file_path"]
        return bool(
            path
            and suffix.startswith("blob/")
            and unquote(suffix).split("/", 2)[-1] == path
            and suffix.count("/") >= 2
            and not set(unquote(suffix).split("/")) & {"..", ".", ""}
            and (not target.fragment or re.fullmatch(r"L\d+(?:-L\d+)?", target.fragment))
        )
    except (ValueError, KeyError, TypeError):
        return False


def words(text):
    split = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)
    return {word.removesuffix("s") if len(word) > 4 else word for word in re.findall(r"[a-z0-9]{3,}", split.lower())}


def rank_code(query, hits):
    """Keep dense order on ties. Prefer relevant assignments for values, definitions for schemas."""
    terms = words(query) - set("the what where which file find from how and for are its code repo".split())
    settings = bool(terms & {"default", "value", "setting", "configured", "configuration"})
    definition = bool(terms & {"schema", "definition", "type", "crd"})

    def score(hit):
        row = hit["entity"]
        terms_path = words(row["file_path"] + " " + str(row.get("resource_name", "")))
        text = row["content_text"]
        matches = terms & words(text)
        schema = bool(words(str(row.get("resource_kind", ""))) & {"definition", "schema"}) or bool(
            re.search(r"(?m)^\s*(?:properties|openAPIV3Schema):", text)
        )
        assignment = any(words(line) & terms and re.search(r"[:=]\s*[^\s#]", line) for line in text.splitlines())
        return (
            bool(matches or terms_path & terms),
            bool(terms_path & terms),
            schema if definition else (assignment and not schema if settings else False),
            len(terms_path & terms) + len(matches),
        )

    return sorted(hits, key=score, reverse=True)


def issue_context(hits, expr, top_k):
    """Group by stable issue ID. Reserve room for direct evidence before expanding context."""
    max_threads = limit("ISSUE_MAX_THREADS", 3, 10)
    max_chunks = limit("ISSUE_CHUNKS_PER_THREAD", 6, 12)
    groups = defaultdict(list)
    seen = set()
    for hit in hits:
        row = hit["entity"]
        key = (row["repo_name"], int(row["issue_id"]), int(row["issue_number"]))
        pos = (key, row["comment_id"], row["chunk_index"])
        if pos in seen:
            continue
        seen.add(pos)
        if key not in groups and len(groups) >= max_threads:
            continue
        if len(groups[key]) < max_chunks:
            groups[key].append(hit)
    # Round robin ensures long discussions cannot crowd out other matched issues.
    selected = {key: [] for key in groups}
    for i in range(max_chunks):
        for key, group in groups.items():
            if i < len(group) and top_k:
                selected[key].append(group[i])
                top_k -= 1
    degraded = False
    for (repo, issue_id, num), matches in selected.items():
        if not matches or len(matches) >= max_chunks:
            continue
        # Seek immediate neighbors of the strongest match and the first body chunk only.
        row = matches[0]["entity"]
        idx = int(row["chunk_index"])
        cid = int(row["comment_id"])
        order = int(row["comment_order"])
        neighbors = f"(comment_id == {cid} and chunk_index in [{max(0, idx - 1)}, {idx + 1}])"
        nearby = f"(comment_order in [0, {max(0, order - 1)}, {order + 1}] and chunk_index == 0)"
        condition = f"{expr} and repo_name == {json.dumps(repo)} and issue_id == {issue_id} and issue_number == {num} and ({neighbors} or {nearby})"
        try:
            context = milvus_search.query_rows(
                milvus_search.ISSUES_COLLECTION_NAME, condition, ISSUE_FIELDS + THREAD_FIELDS, 6
            )
        except RuntimeError:
            degraded = True
            continue
        seen = {(h["entity"]["comment_id"], h["entity"]["chunk_index"]) for h in matches}
        for extra in context:
            pos = (extra["comment_id"], extra["chunk_index"])
            if pos in seen or len(matches) >= max_chunks:
                continue
            if (
                extra["issue_id"] != issue_id
                or extra["issue_number"] != num
                or extra["issue_state"] != row["issue_state"]
                or not verified(extra, [repo], "issues")
            ):
                degraded = True
                continue
            matches.append({"entity": extra, "distance": 0.0, "context": True})
            seen.add(pos)
    return list(selected.values()), degraded


def excerpt_rows(groups):
    """Remove overlaps only for contiguous chunks from the same body or comment."""
    results = []
    for group in groups:
        previous = None
        for hit in sorted(group, key=lambda h: (h["entity"]["comment_order"], h["entity"]["chunk_index"])):
            row = hit["entity"]
            text = row["content_text"]
            if (
                previous
                and previous["comment_id"] == row["comment_id"]
                and previous["chunk_index"] + 1 == row["chunk_index"]
            ):
                # Earlier contiguous chunks have full width. Verify the shared
                # prefix and the same overlap as the writer before trimming it.
                prefix, delim, rest = text.partition("\n")
                prior = previous["content_text"]
                width = len(prior) - len(prefix) - 1
                overlap = min(40, width // 4)
                if (
                    delim
                    and prior.startswith(prefix + delim)
                    and overlap > 0
                    and len(rest) >= overlap
                    and prior.endswith(rest[:overlap])
                ):
                    text = rest[overlap:]
            previous = row
            if text:
                results.append({**hit, "entity": {**row, "content_text": text}})
    return results


def issue_packet(groups):
    """Conservative byte budget including source references. No extra tokenizer/model."""
    budget = limit("ISSUE_CONTEXT_TOKENS", 2500, 16000)
    kept = [[] for _ in groups]
    body, refs = "", []
    for context in (False, True):
        for layer in range(max(map(len, groups), default=0)):
            for i, group in enumerate(groups):
                if layer >= len(group) or bool(group[layer].get("context")) != context:
                    continue
                kept[i].append(group[layer])
                text, cites = format_issues_hits(excerpt_rows(kept))
                text = f"{CONTEXT_NOTE}\n{text}"
                links = "\n\nSource references\n" + "\n".join(f"[{r['id']}] {r['url']}" for r in cites)
                if len((text + links).encode()) <= budget:
                    body, refs = text, cites
                else:
                    kept[i].pop()
    return body, refs
