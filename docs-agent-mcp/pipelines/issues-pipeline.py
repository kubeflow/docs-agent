"""KFP pipeline for ingesting GitHub issues into Milvus for RAG.

Wires download_github_issues into a complete pipeline with issues-aware
chunking and a dedicated issues_rag Milvus collection.

download_github_issues emits JSONL with both human-readable markdown
(`content`) and machine-readable fields (title, repo_name, issue_number,
body, comments, …). chunk_and_embed_issues prefers the structured fields
and only regex-parses markdown as a legacy fallback.

Components are self-contained per KFP convention (KFP @dsl.component
functions cannot import sibling modules). Keep the mirrored helpers in
utils/issues_utils.py in sync for unit tests.
"""

import sys
from pathlib import Path

_UTILS_DIR = Path(__file__).resolve().parent / "utils"
if str(_UTILS_DIR) not in sys.path:
    sys.path.insert(0, str(_UTILS_DIR))

import kfp
import kfp.kubernetes as k8s
from kfp import dsl
from kfp.dsl import *
from typing import *

from utils import DEFAULT_EMBEDDING_BATCH_SIZE, ISSUES_COLLECTION

@dsl.component(
    base_image="docker.io/library/python:3.9",
    packages_to_install=["requests"]
)
def download_github_issues(
    repos: str,
    labels: str,
    state: str,
    max_issues_per_repo: int,
    updated_within_hours: int,
    github_token: str,
    issues_data: dsl.Output[dsl.Dataset]
):
    """Fetch GitHub issues and comments from multiple repos for RAG indexing.

    Each JSONL record carries:
    - content: human-readable markdown (for RAG embedding text)
    - structured fields (title, repo_name, issue_number, issue_state,
      issue_labels, body, comments, …): machine-readable metadata so
      downstream steps do not need to regex-parse markdown

    Args:
        repos: Comma-separated list of repos (e.g., "kubeflow/kubeflow,kubeflow/pipelines")
        labels: Comma-separated labels to filter (e.g., "kind/bug,kind/question")
        state: Issue state - "open", "closed", or "all"
        max_issues_per_repo: Maximum issues to fetch per repository
        updated_within_hours: Only issues updated in the last N hours (0 = no limit).
            Scheduled runs use a window longer than their interval; a first backfill uses 0.
        github_token: GitHub personal access token for API authentication
        issues_data: Output dataset path (JSONL)
    """
    import requests
    import json
    import time
    import os

    def resolve_github_token(token):
        for candidate in (token, os.environ.get("Github_Pat"), os.environ.get("GITHUB_TOKEN")):
            if candidate and str(candidate).strip():
                return str(candidate).strip()
        return ""

    github_token = resolve_github_token(github_token)
    if github_token:
        print("Using authenticated GitHub API requests")
    else:
        print("WARNING: No github_token or Github_Pat env set; rate limits will be low (60 req/hr)")

    headers = {"Authorization": f"token {github_token}"} if github_token else {}
    all_issues = []

    def api_request(url, params=None):
        """Make GitHub API request with rate limit handling."""
        max_retries = 3
        for attempt in range(max_retries):
            try:
                resp = requests.get(url, params=params, headers=headers)

                # Handle rate limiting
                if resp.status_code == 403:
                    remaining = resp.headers.get("X-RateLimit-Remaining", "0")
                    if remaining == "0":
                        reset_time = int(resp.headers.get("X-RateLimit-Reset", 0))
                        wait_time = max(reset_time - int(time.time()), 60)
                        print(f"Rate limited. Waiting {wait_time}s...")
                        time.sleep(min(wait_time, 300))  # Max 5 min wait
                        continue

                if resp.status_code == 200:
                    return resp.json()
                else:
                    print(f"API error: HTTP {resp.status_code}")
                    return None

            except Exception as e:
                print(f"Request failed (attempt {attempt+1}): {e}")
                time.sleep(2 ** attempt)  # Exponential backoff

        return None

    def fetch_comments(owner, name, issue_number):
        """Fetch all comments for a single issue as structured dicts."""
        comments_url = f"https://api.github.com/repos/{owner}/{name}/issues/{issue_number}/comments"
        comments_list = []
        page = 1

        while True:
            comments = api_request(comments_url, {"per_page": 100, "page": page})
            if comments is None:
                print(
                    f"WARNING: Failed to fetch comments for "
                    f"{owner}/{name}#{issue_number} (page {page}); "
                    f"indexing with {len(comments_list)} comments "
                    f"fetched so far."
                )
                break
            if not comments:
                break

            for comment in comments:
                if not isinstance(comment, dict):
                    continue
                user = comment.get("user") or {}
                if not isinstance(user, dict):
                    user = {}
                comments_list.append({
                    "author": user.get("login", "unknown"),
                    "created_at": (comment.get("created_at", "") or "")[:10],
                    "body": comment.get("body", "") or "",
                    "url": comment.get("html_url", "") or "",
                })

            if len(comments) < 100:
                break
            page += 1

        return comments_list

    def format_issue_markdown(title, repo_name, issue_number, url, labels_str, issue_state,
                              created_at, updated_at, body, comments):
        """Human-readable markdown kept alongside structured fields."""
        content = f"# {title}\n\n"
        content += f"**Repository:** {repo_name}\n"
        content += f"**Issue:** #{issue_number}\n"
        content += f"**URL:** {url}\n"
        content += f"**Labels:** {labels_str}\n"
        content += f"**State:** {issue_state}\n"
        content += f"**Created:** {created_at}\n"
        content += f"**Updated:** {updated_at}\n\n"
        content += body or ""
        for comment in comments:
            header = (
                f"**Comment by @{comment['author']}** "
                f"({comment['created_at']}):"
            )
            curl = comment.get("url", "") or ""
            if curl:
                header += f" {curl}"
            content += f"\n\n---\n{header}\n{comment['body']}"
        return content

    since = ""
    if int(updated_within_hours) > 0:
        from datetime import datetime, timedelta, timezone

        cutoff = datetime.now(timezone.utc) - timedelta(hours=int(updated_within_hours))
        since = cutoff.strftime("%Y-%m-%dT%H:%M:%SZ")
        print(f"Only issues updated since {since}")

    for repo in repos.split(","):
        repo = repo.strip()
        if "/" not in repo:
            print(f"Skipping invalid repo format: {repo}")
            continue

        owner, name = repo.split("/", 1)
        print(f"Fetching issues from {owner}/{name}...")

        page = 1
        repo_issues = []

        while len(repo_issues) < max_issues_per_repo:
            url = f"https://api.github.com/repos/{owner}/{name}/issues"
            params = {
                "state": state,
                "labels": labels,
                # Most recently updated first, so the per-repo cap keeps active issues.
                "sort": "updated",
                "direction": "desc",
                "per_page": 100,
                "page": page
            }
            if since:
                params["since"] = since

            issues = api_request(url, params)
            if not issues:
                break

            for issue in issues:
                if "pull_request" in issue:
                    continue

                labels_str = ", ".join([l["name"] for l in issue.get("labels", [])])
                issue_url = issue.get("html_url", "")
                created_at = issue.get("created_at", "")[:10]
                updated_at = issue.get("updated_at", "")[:10]
                title = issue.get("title", "") or ""
                issue_number = int(issue["number"])
                issue_state = issue.get("state", "") or ""
                body = issue.get("body", "") or ""

                comments = []
                if issue.get("comments", 0) > 0:
                    comments = fetch_comments(owner, name, issue_number)

                content = format_issue_markdown(
                    title, repo, issue_number, issue_url, labels_str, issue_state,
                    created_at, updated_at, body, comments,
                )

                # Machine-readable fields live alongside human-readable content
                repo_issues.append({
                    "path": f"issues/{name}/{issue_number}",
                    "content": content,
                    "file_name": f"issue-{name}-{issue_number}.md",
                    "url": issue_url,
                    "title": title,
                    "repo_name": repo,
                    "issue_number": issue_number,
                    "issue_state": issue_state,
                    "issue_labels": labels_str,
                    "created_at": created_at,
                    "updated_at": updated_at,
                    "body": body,
                    "comments": comments,
                })

                if len(repo_issues) >= max_issues_per_repo:
                    break

            page += 1

        all_issues.extend(repo_issues)
        print(f"  Fetched {len(repo_issues)} issues from {repo}")

    print(f"Total issues fetched: {len(all_issues)}")

    with open(issues_data.path, 'w', encoding='utf-8') as f:
        for issue_data in all_issues:
            f.write(json.dumps(issue_data, ensure_ascii=False) + '\n')


@dsl.component(
    base_image="python:3.11-slim",
    packages_to_install=["requests", "langchain-text-splitters"],
)
def chunk_and_embed_issues(
    issues_data: dsl.Input[dsl.Dataset],
    chunk_size: int,
    chunk_overlap: int,
    embeddings_service_url: str,
    embedding_batch_size: int,
    embedded_data: dsl.Output[dsl.Dataset],
):
    """Chunk GitHub issues at comment boundaries and generate embeddings.

    Chunking strategy:
    - Prefer machine-readable fields from download_github_issues JSONL
      (title/repo/issue_number/…); fall back to regex on markdown content
    - Prepend a metadata prefix to every chunk for self-contained retrieval
    - Split on structured body/comments when present, else --- separators
    - Subdivide oversized segments with RecursiveCharacterTextSplitter
    - Short issues (body + comments < chunk_size) become a single chunk
    """
    import json
    import re
    import requests
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    print(f"Using embeddings service: {embeddings_service_url}")
    embedding_batch_size = max(1, int(embedding_batch_size))

    def parse_metadata_from_markdown(content):
        """Legacy fallback: regex-parse human-readable markdown content."""
        title_match = re.search(r'^#\s+(.+)', content, re.MULTILINE)
        repo_match = re.search(r'\*\*Repository:\*\*\s*(.+)', content)
        number_match = re.search(r'\*\*Issue:\*\*\s*#(\d+)', content)
        url_match = re.search(r'\*\*URL:\*\*\s*(.+)', content)
        labels_match = re.search(r'\*\*Labels:\*\*[ \t]*(.*)', content)
        state_match = re.search(r'\*\*State:\*\*\s*(\w+)', content)
        return {
            "title": title_match.group(1).strip() if title_match else "",
            "repo_name": repo_match.group(1).strip() if repo_match else "",
            "issue_number": int(number_match.group(1)) if number_match else 0,
            "issue_state": state_match.group(1).strip() if state_match else "",
            "issue_labels": labels_match.group(1).strip() if labels_match else "",
            "citation_url": url_match.group(1).strip() if url_match else "",
        }

    def has_structured_metadata(issue):
        if "issue_number" in issue and issue.get("issue_number") not in (None, ""):
            return True
        return bool(issue.get("title") or issue.get("repo_name") or issue.get("issue_state"))

    def resolve_metadata(issue):
        """Prefer structured JSON fields; fall back to markdown regex."""
        if has_structured_metadata(issue):
            try:
                issue_number = int(issue.get("issue_number") or 0)
            except (TypeError, ValueError):
                issue_number = 0
            return {
                "title": (issue.get("title") or "").strip(),
                "repo_name": (issue.get("repo_name") or "").strip(),
                "issue_number": issue_number,
                "issue_state": (issue.get("issue_state") or "").strip(),
                "issue_labels": (issue.get("issue_labels") or "").strip(),
                "citation_url": (
                    issue.get("url") or issue.get("citation_url") or ""
                ).strip(),
            }

        metadata = parse_metadata_from_markdown(issue.get("content", "") or "")
        if (
            not metadata["title"]
            and not metadata["repo_name"]
            and not metadata["issue_state"]
            and not metadata["issue_labels"]
            and not metadata["citation_url"]
            and metadata["issue_number"] == 0
        ):
            print(
                "WARNING: Failed to parse GitHub issue metadata. "
                "Upstream markdown format may have changed."
            )
        return metadata

    def build_prefix(meta):
        """Build metadata prefix for each chunk."""
        parts = [f"[Issue #{meta['issue_number']}] {meta['title']}"]
        if meta["repo_name"]:
            parts.append(f"Repo: {meta['repo_name']}")
        if meta["issue_state"]:
            parts.append(f"State: {meta['issue_state']}")
        if meta["issue_labels"]:
            parts.append(f"Labels: {meta['issue_labels']}")
        return " | ".join(parts) + "\n\n"

    def content_segments(issue):
        """Prefer structured body/comments; else split markdown on ---."""
        if isinstance(issue.get("body"), str) and (
            "comments" in issue or has_structured_metadata(issue)
        ):
            segments = []
            title = (issue.get("title") or "").strip()
            body = issue.get("body") or ""
            header_bits = []
            if title:
                header_bits.append(f"# {title}")
            if issue.get("repo_name"):
                header_bits.append(f"**Repository:** {issue['repo_name']}")
            if issue.get("issue_number"):
                header_bits.append(f"**Issue:** #{issue['issue_number']}")
            url = issue.get("url") or issue.get("citation_url") or ""
            if url:
                header_bits.append(f"**URL:** {url}")
            if issue.get("issue_labels") is not None:
                header_bits.append(f"**Labels:** {issue.get('issue_labels') or ''}")
            if issue.get("issue_state"):
                header_bits.append(f"**State:** {issue['issue_state']}")
            if issue.get("created_at"):
                header_bits.append(f"**Created:** {issue['created_at']}")
            if issue.get("updated_at"):
                header_bits.append(f"**Updated:** {issue['updated_at']}")

            first = "\n".join(header_bits)
            if first and body:
                first = f"{first}\n\n{body}"
            elif body:
                first = body
            if first.strip():
                segments.append(first.strip())

            for comment in issue.get("comments") or []:
                author = comment.get("author", "unknown")
                created = comment.get("created_at", "")
                cbody = comment.get("body", "") or ""
                curl = comment.get("url", "") or ""
                header = f"**Comment by @{author}** ({created}):"
                if curl:
                    header += f" {curl}"
                seg = f"{header}\n{cbody}".strip()
                if seg:
                    segments.append(seg)
            return segments if segments else [issue.get("content", "") or ""]

        content = issue.get("content", "") or ""
        return [s.strip() for s in re.split(r"\n\n---\n", content) if s.strip()] or [content]

    records = []
    with open(issues_data.path, 'r', encoding='utf-8') as f:
        for line in f:
            issue = json.loads(line)
            content = issue.get("content", "") or ""
            metadata = resolve_metadata(issue)
            prefix = build_prefix(metadata)
            effective_size = chunk_size - len(prefix)
            if effective_size < 100:
                effective_size = 100

            overlap = min(chunk_overlap, max(0, effective_size - 1))
            splitter = RecursiveCharacterTextSplitter(
                chunk_size=effective_size,
                chunk_overlap=overlap,
                length_function=len,
                separators=["\n\n", "\n", ". ", " ", ""],
            )

            segments = content_segments(issue)
            joined = "\n\n".join(segments)
            if len(joined) <= effective_size:
                chunks = [prefix + (joined or content)]
            else:
                chunks = []
                for segment in segments:
                    if not segment:
                        continue
                    if len(segment) <= effective_size:
                        chunks.append(prefix + segment)
                    else:
                        for sub in splitter.split_text(segment):
                            chunks.append(prefix + sub)
                if not chunks:
                    chunks = [prefix + content[:effective_size]]

            for chunk_idx, chunk_text in enumerate(chunks):
                records.append({
                    "file_unique_id": f"{metadata['repo_name']}:issues/{metadata['issue_number']}",
                    "repo_name": metadata["repo_name"],
                    "issue_number": metadata["issue_number"],
                    "issue_state": metadata["issue_state"],
                    "issue_labels": metadata["issue_labels"],
                    "citation_url": metadata["citation_url"],
                    "chunk_index": chunk_idx,
                    "content_text": chunk_text[:2000],
                    "source_type": "issue",
                })

            print(f"Issue #{metadata['issue_number']}: {len(chunks)} chunks")

    print(f"Total chunks: {len(records)}; requesting embeddings from TEI service...")

    max_tei_chars = 1000
    for i in range(0, len(records), embedding_batch_size):
        batch = records[i:i + embedding_batch_size]
        texts = [r["content_text"][:max_tei_chars] for r in batch]
        response = requests.post(
            embeddings_service_url,
            json={"inputs": texts},
            headers={"Content-Type": "application/json"},
            timeout=120,
        )
        response.raise_for_status()
        vectors = response.json()
        for idx, vector in enumerate(vectors):
            batch[idx]["embedding"] = vector

    with open(embedded_data.path, 'w', encoding='utf-8') as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + '\n')


@dsl.component(
    base_image="docker.io/library/python:3.9",
    packages_to_install=["pymilvus", "numpy"]
)
def store_issues_milvus(
    embedded_data: dsl.Input[dsl.Dataset],
    milvus_host: str,
    milvus_port: str,
    collection_name: str
):
    """Store issue embeddings in a dedicated Milvus collection.

    Creates the issues_rag collection with issue-specific schema fields
    (issue_number, issue_state, issue_labels, source_type).
    """
    from pymilvus import connections, utility, FieldSchema, CollectionSchema, DataType, Collection
    import json
    import os
    import re
    import time
    from datetime import datetime

    SCHEMA_VERSION = 1
    SCHEMA_DESCRIPTION = f"RAG collection for GitHub issues (v={SCHEMA_VERSION})"
    DELETE_BATCH_SIZE = 100
    PK_DELETE_BATCH_SIZE = 1000
    CLEANUP_ATTEMPTS = 3
    CLEANUP_RETRY_SECONDS = 5

    milvus_user = os.environ.get("MILVUS_USER", "root")
    milvus_password = os.environ.get("MILVUS_PASSWORD", "")
    if not milvus_password:
        raise RuntimeError("MILVUS_PASSWORD must be set via pipeline secret (not in source code)")

    connections.connect(
        "default",
        host=milvus_host,
        port=milvus_port,
        user=milvus_user,
        password=milvus_password,
    )

    fields = [
        FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
        FieldSchema(name="file_unique_id", dtype=DataType.VARCHAR, max_length=512),
        FieldSchema(name="repo_name", dtype=DataType.VARCHAR, max_length=256),
        FieldSchema(name="issue_number", dtype=DataType.INT64),
        FieldSchema(name="issue_state", dtype=DataType.VARCHAR, max_length=32),
        FieldSchema(name="issue_labels", dtype=DataType.VARCHAR, max_length=1024),
        FieldSchema(name="citation_url", dtype=DataType.VARCHAR, max_length=1024),
        FieldSchema(name="chunk_index", dtype=DataType.INT64),
        FieldSchema(name="content_text", dtype=DataType.VARCHAR, max_length=2000),
        FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=768),
        FieldSchema(name="last_updated", dtype=DataType.INT64),
        FieldSchema(name="source_type", dtype=DataType.VARCHAR, max_length=64),
    ]

    schema = CollectionSchema(fields, SCHEMA_DESCRIPTION)
    collection_existed = utility.has_collection(collection_name)

    if collection_existed:
        collection = Collection(collection_name)
        existing_desc = collection.description or ""
        version_match = re.search(r'\bv=(\d+)\b', existing_desc)
        existing_version = int(version_match.group(1)) if version_match else None
        if existing_version != SCHEMA_VERSION:
            raise RuntimeError(
                f"Schema version mismatch for {collection_name}. "
                f"Expected v={SCHEMA_VERSION}, found v={existing_version} (description: '{existing_desc}'). "
                f"Run a migration job to drop+recreate before re-indexing."
            )
        print(f"Using existing collection: {collection_name} (schema v={SCHEMA_VERSION})")
    else:
        collection = Collection(collection_name, schema)
        print(f"Created collection: {collection_name} (schema v={SCHEMA_VERSION})")

    records = []
    timestamp = int(datetime.now().timestamp())

    with open(embedded_data.path, 'r', encoding='utf-8') as f:
        for line in f:
            record = json.loads(line)
            records.append({
                "file_unique_id": record["file_unique_id"],
                "repo_name": record["repo_name"],
                "issue_number": record["issue_number"],
                "issue_state": record["issue_state"],
                "issue_labels": record["issue_labels"],
                "citation_url": record["citation_url"],
                "chunk_index": record["chunk_index"],
                "content_text": record["content_text"],
                "vector": record["embedding"],
                "last_updated": timestamp,
                "source_type": record["source_type"],
            })

    def delete_primary_keys(keys):
        for i in range(0, len(keys), PK_DELETE_BATCH_SIZE):
            collection.delete(f"id in [{', '.join(str(pk) for pk in keys[i:i + PK_DELETE_BATCH_SIZE])}]")

    if records:
        # Replace by inserting the new chunks before deleting the old ones, so a failed run
        # leaves each issue's previous chunks searchable instead of missing.
        unique_ids = sorted(set(r["file_unique_id"] for r in records))
        previous_keys = []
        # Collect existing chunks only when collection pre-existed and has an index loadable
        if collection_existed and len(collection.indexes) > 0:
            collection.load()
            for i in range(0, len(unique_ids), DELETE_BATCH_SIZE):
                quoted = ", ".join(f'"{uid}"' for uid in unique_ids[i:i + DELETE_BATCH_SIZE])
                iterator = collection.query_iterator(
                    batch_size=1000, expr=f"file_unique_id in [{quoted}]", output_fields=["id"]
                )
                try:
                    while True:
                        page = iterator.next()
                        if not page:
                            break
                        previous_keys.extend(row["id"] for row in page)
                finally:
                    iterator.close()

        # Insert new chunks (failure-aware: capture failing batch inside the loop)
        batch_size = 1000
        inserted = 0
        inserted_keys = []
        current_batch = None
        current_batch_start = 0
        try:
            for i in range(0, len(records), batch_size):
                current_batch_start = i
                current_batch = records[i:i + batch_size]
                result = collection.insert(current_batch)
                inserted_keys.extend(result.primary_keys)
                err_count = getattr(result, "err_count", 0)
                if len(result.primary_keys) != len(current_batch) or err_count:
                    # A partial insert must not retire the old chunks of the rows it dropped.
                    raise RuntimeError(
                        f"Milvus inserted {len(result.primary_keys)} of {len(current_batch)} rows "
                        f"(err_count={err_count})"
                    )
                inserted += len(current_batch)
            current_batch = None  # successful insert phase
            collection.flush()
        except Exception as e:
            print(f"ERROR during insert/flush. Inserted={inserted}/{len(records)}. Error: {e}")
            if current_batch is not None:
                failed_ids = sorted(set(r["file_unique_id"] for r in current_batch))
                print(f"Failed insert batch starts at record {current_batch_start}, file_unique_ids: {failed_ids}")
            else:
                print("Failure occurred during flush() after all batches were submitted")
            try:
                delete_primary_keys(inserted_keys)
                print(f"Removed {len(inserted_keys)} chunks inserted by this run; previous chunks are unchanged")
            except Exception as cleanup_error:
                # The previous chunks are still indexed. Like the replaced chunks below, these
                # duplicates are only removed when a later run fetches these issues again.
                print(f"Could not remove {len(inserted_keys)} partially inserted chunks: {cleanup_error}")
                print(
                    "These issues keep duplicate chunks until they are re-ingested "
                    "(for example with updated_within_hours=0 and a max_issues_per_repo high "
                    f"enough to include them): {unique_ids}"
                )
            raise

        if previous_keys:
            for attempt in range(1, CLEANUP_ATTEMPTS + 1):
                try:
                    delete_primary_keys(previous_keys)  # deleting by primary key is idempotent
                    collection.flush()
                    break
                except Exception as e:
                    if attempt == CLEANUP_ATTEMPTS:
                        # The new chunks are indexed. A later run only retires the old ones if it
                        # fetches these issues again, which a recurring run with a short
                        # updated_within_hours window may never do.
                        print(f"ERROR deleting {len(previous_keys)} replaced chunks after {attempt} attempts: {e}")
                        print(
                            "These issues keep their previous chunks until they are re-ingested "
                            "(for example with updated_within_hours=0 and a max_issues_per_repo high "
                            f"enough to include them): {unique_ids}"
                        )
                        raise
                    print(f"Deleting replaced chunks failed (attempt {attempt}/{CLEANUP_ATTEMPTS}), retrying: {e}")
                    time.sleep(CLEANUP_RETRY_SECONDS * attempt)
            print(f"Replaced {len(previous_keys)} old chunks for {len(unique_ids)} issues")

        # Create index if not already present (post-flush so num_entities reflects total)
        if len(collection.indexes) == 0:
            nlist = max(16, min(1024, collection.num_entities))
            index_params = {
                "metric_type": "COSINE",
                "index_type": "FLAT",
                "params": {"nlist": nlist}
            }
            collection.create_index("vector", index_params, timeout=120)
        collection.load()
        print(f"Inserted {len(records)} records. Total: {collection.num_entities}")


@dsl.pipeline(
    name="github-issues-rag",
    description="RAG pipeline for GitHub issues ingestion"
)
def github_issues_rag_pipeline(
    repos: str = (
        "kubeflow/pipelines,kubeflow/trainer,kubeflow/notebooks,kubeflow/katib,kubeflow/sdk,"
        "kubeflow/hub,kubeflow/spark-operator,kubeflow/community-distribution,kubeflow/dashboard,"
        "kubeflow/website"
    ),
    labels: str = "",
    state: str = "all",
    max_issues_per_repo: int = 200,
    # 0 = no limit (backfill). Scheduled runs pass a window longer than their interval.
    updated_within_hours: int = 0,
    github_token: str = "",
    chunk_size: int = 1500,
    chunk_overlap: int = 150,
    embeddings_service_url: str = (
        "http://embeddings-service-predictor.ml-infra.svc.cluster.local/embed"
    ),
    embedding_batch_size: int = DEFAULT_EMBEDDING_BATCH_SIZE,
    milvus_host: str = "milvus-milvus.ml-infra.svc.cluster.local",
    milvus_port: str = "19530",
    collection_name: str = ISSUES_COLLECTION,
):
    download_task = download_github_issues(
        repos=repos,
        labels=labels,
        state=state,
        max_issues_per_repo=max_issues_per_repo,
        updated_within_hours=updated_within_hours,
        github_token=github_token,
    )

    if k8s is not None:
        k8s.use_secret_as_env(
            download_task,
            secret_name="github-pat",
            secret_key_to_env={"Github_Pat": "Github_Pat"},
        )

    chunk_task = chunk_and_embed_issues(
        issues_data=download_task.outputs["issues_data"],
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        embeddings_service_url=embeddings_service_url,
        embedding_batch_size=embedding_batch_size,
    )

    store_task = store_issues_milvus(
        embedded_data=chunk_task.outputs["embedded_data"],
        milvus_host=milvus_host,
        milvus_port=milvus_port,
        collection_name=collection_name,
    )

    if k8s is not None:
        k8s.use_secret_as_env(
            store_task,
            secret_name="milvus-auth",
            secret_key_to_env={
                "MILVUS_USER": "MILVUS_USER",
                "MILVUS_PASSWORD": "MILVUS_PASSWORD",
            },
        )


if __name__ == "__main__":
    import os
    os.environ['KFP_DISABLE_EXECUTION_CACHING_BY_DEFAULT'] = 'true'
    kfp.compiler.Compiler().compile(
        pipeline_func=github_issues_rag_pipeline,
        package_path="github_issues_rag_pipeline.yaml"
    )
    print("Compiled: github_issues_rag_pipeline.yaml")
