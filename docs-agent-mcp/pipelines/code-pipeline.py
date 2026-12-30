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

from utils import CODE_COLLECTION, DEFAULT_EMBEDDING_BATCH_SIZE

@dsl.component(
    base_image="docker.io/python:3.9",
    packages_to_install=["requests"]
)
def download_github_code(
    repos: str,
    directory_paths: str,
    file_extensions: str,
    github_token: str,
    code_data: dsl.Output[dsl.Dataset],
    crawl_state: dsl.Output[dsl.Dataset],
):
    """Fetch code files from GitHub repositories for RAG indexing.

    Recursively downloads files matching given extensions from specified
    directories across multiple repositories.

    Args:
        repos: Comma-separated repos (e.g., "kubeflow/manifests,kubeflow/pipelines").
        directory_paths: Comma-separated directory paths to crawl per repo
            (e.g., "apps/pipeline,common/istio").
        file_extensions: Comma-separated extensions to include
            (e.g., "yaml,yml,py,json").
        github_token: GitHub personal access token.
        code_data: Output dataset path.
    """
    import requests
    import json
    import base64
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
    extensions = [ext.strip().lstrip(".") for ext in file_extensions.split(",")]
    # Record crawl completeness in crawl_state rather than aborting ingestion:
    # a failed listing skips pruning for that prefix, while a failed file fetch
    # keeps that file's existing chunks by leaving it out of the stale set.
    crawled_files = []
    failed_files = []
    failed_listings = []

    def api_request(url, params=None):
        """GitHub API request with rate limit handling and retries."""
        max_retries = 3
        for attempt in range(max_retries):
            try:
                resp = requests.get(url, params=params, headers=headers)

                if resp.status_code == 403:
                    remaining = resp.headers.get("X-RateLimit-Remaining", "0")
                    if remaining == "0":
                        reset_time = int(resp.headers.get("X-RateLimit-Reset", 0))
                        wait_time = max(reset_time - int(time.time()), 60)
                        print(f"Rate limited. Waiting {wait_time}s...")
                        time.sleep(min(wait_time, 300))
                        continue

                if resp.status_code == 200:
                    return resp.json()
                else:
                    print(f"API error: HTTP {resp.status_code} for {url}")
                    return None

            except Exception as e:
                print(f"Request failed (attempt {attempt+1}): {e}")
                time.sleep(2 ** attempt)

        return None

    def get_files_recursive(owner, name, path):
        """Recursively fetch files from a GitHub directory."""
        files = []
        url = f"https://api.github.com/repos/{owner}/{name}/contents/{path}"
        items = api_request(url)

        if items is None or not isinstance(items, list):
            failed_listings.append(f"{owner}/{name}:{path}")
            return files

        # The GitHub Contents API caps directory listings at 1000 entries.
        # A capped response is indistinguishable from a complete one, so fail
        # closed and skip pruning under this prefix.
        if len(items) >= 1000:
            print(f"Directory listing hit the 1000-entry API cap: {owner}/{name}:{path}")
            failed_listings.append(f"{owner}/{name}:{path}")
            return files

        for item in items:
            if item["type"] == "file":
                ext = item["name"].rsplit(".", 1)[-1].lower() if "." in item["name"] else ""
                # Also include extensionless files like Dockerfile, Makefile
                include_no_ext = item["name"] in ("Dockerfile", "Makefile", "Kustomization")
                if ext in extensions or include_no_ext:
                    try:
                        file_resp = api_request(item["url"])
                        # Large blobs can return HTTP 200 with "encoding": "none"
                        # and empty content. Only base64 bodies are decoded here;
                        # a non-base64 body is a failed file, not an empty file.
                        if (
                            file_resp
                            and "content" in file_resp
                            and file_resp.get("encoding", "base64") == "base64"
                        ):
                            content = base64.b64decode(file_resp["content"]).decode("utf-8")
                            files.append({
                                "path": item["path"],
                                "content": content,
                                "file_name": item["name"],
                                "repo": f"{owner}/{name}",
                                # Preserve GitHub's canonical page URL. Repositories do
                                # not all use `main` (kubeflow/katib uses `master`), and
                                # reconstructing this URL downstream creates dead or
                                # non-canonical citations even when retrieval is correct.
                                "citation_url": file_resp.get("html_url") or item.get("html_url", ""),
                            })
                            crawled_files.append(f"{owner}/{name}:{item['path']}")
                        else:
                            failed_files.append(f"{owner}/{name}:{item['path']}")
                    except Exception as e:
                        failed_files.append(f"{owner}/{name}:{item['path']}")
                        print(f"Error decoding {item['path']}: {e}")
            elif item["type"] == "dir":
                files.extend(get_files_recursive(owner, name, item["path"]))

        return files

    all_files = []
    dirs = [d.strip() for d in directory_paths.split(",")]

    for repo in repos.split(","):
        repo = repo.strip()
        if "/" not in repo:
            print(f"Skipping invalid repo format: {repo}")
            continue

        owner, name = repo.split("/", 1)
        print(f"Fetching code from {owner}/{name}...")

        for dir_path in dirs:
            print(f"  Scanning {dir_path}/ ...")
            files = get_files_recursive(owner, name, dir_path)
            all_files.extend(files)
            print(f"  Found {len(files)} files in {dir_path}/")

    print(f"Total code files fetched: {len(all_files)}")

    with open(code_data.path, "w", encoding="utf-8") as f:
        for file_data in all_files:
            f.write(json.dumps(file_data, ensure_ascii=False) + "\n")

    with open(crawl_state.path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "files": crawled_files,
                "failed_files": failed_files,
                "failed_listings": failed_listings,
            },
            f,
            ensure_ascii=False,
        )
    if failed_listings or failed_files:
        print(
            f"Crawl incomplete: {len(failed_listings)} listing(s), {len(failed_files)} file(s) "
            "failed. Pruning is skipped for prefixes with failed listings; failed files "
            "keep their existing chunks."
        )


@dsl.component(
    base_image="python:3.11-slim",
    packages_to_install=["requests", "langchain-text-splitters", "pyyaml"],
)
def chunk_and_embed_code(
    code_data: dsl.Input[dsl.Dataset],
    chunk_size: int,
    chunk_overlap: int,
    exclude_resource_kinds: str,
    embeddings_service_url: str,
    embedding_batch_size: int,
    embedded_data: dsl.Output[dsl.Dataset],
):
    """Chunk code files using YAML-aware and Python AST-aware parsing, then embed.

    exclude_resource_kinds: comma-separated Kubernetes kinds to leave out. Generated
    CustomResourceDefinitions were more than half of the index and crowd out the
    manifests people ask about.

    Routes files to the appropriate parser:
    - .yaml/.yml: Split at --- boundaries, extract K8s metadata
    - .py: Split at function/class boundaries using ast
    - .json: Index as single chunk
    - Others: Text-based fallback

    Oversized chunks are sub-split with RecursiveCharacterTextSplitter.
    """
    import json
    import re
    import ast as ast_module
    import yaml
    import requests
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    print(f"Using embeddings service: {embeddings_service_url}")
    embedding_batch_size = max(1, int(embedding_batch_size))

    # --- Inline chunking logic (KFP components can't import local modules) ---

    def parse_yaml_documents(content, file_path=""):
        chunks = []
        file_name = file_path.rsplit("/", 1)[-1] if file_path else ""
        if file_name in ("kustomization.yaml", "kustomization.yml"):
            file_type = "kustomize"
        else:
            file_type = "yaml"

        raw_docs = re.split(r'^---\s*$', content, flags=re.MULTILINE)
        for raw_doc in raw_docs:
            raw_doc = raw_doc.strip()
            if not raw_doc or len(raw_doc) < 10:
                continue

            resource_kind = ""
            resource_name = ""
            resource_namespace = ""
            try:
                parsed = yaml.safe_load(raw_doc)
                if isinstance(parsed, dict):
                    resource_kind = str(parsed.get("kind", ""))
                    metadata = parsed.get("metadata", {})
                    if isinstance(metadata, dict):
                        resource_name = str(metadata.get("name", ""))
                        resource_namespace = str(metadata.get("namespace", ""))
            except yaml.YAMLError:
                pass

            chunks.append({
                "content": raw_doc,
                "resource_kind": resource_kind,
                "resource_name": resource_name,
                "resource_namespace": resource_namespace,
                "file_type": file_type,
            })
        return chunks

    def parse_python_ast(content, file_path=""):
        chunks = []
        lines = content.split("\n")
        try:
            tree = ast_module.parse(content)
        except SyntaxError:
            return [{
                "content": content,
                "resource_kind": "",
                "resource_name": "",
                "resource_namespace": "",
                "file_type": "python",
            }]

        nodes = []
        for node in ast_module.iter_child_nodes(tree):
            if isinstance(node, (ast_module.FunctionDef, ast_module.AsyncFunctionDef, ast_module.ClassDef)):
                nodes.append(node)

        if not nodes:
            return [{
                "content": content,
                "resource_kind": "module",
                "resource_name": file_path.rsplit("/", 1)[-1] if file_path else "",
                "resource_namespace": "",
                "file_type": "python",
            }]

        first_node_line = nodes[0].lineno
        if first_node_line > 1:
            header = "\n".join(lines[:first_node_line - 1]).strip()
            if header and len(header) >= 10:
                chunks.append({
                    "content": header,
                    "resource_kind": "module_header",
                    "resource_name": file_path.rsplit("/", 1)[-1] if file_path else "",
                    "resource_namespace": "",
                    "file_type": "python",
                })

        for i, node in enumerate(nodes):
            start_line = node.lineno - 1
            if node.decorator_list:
                start_line = node.decorator_list[0].lineno - 1
            if i + 1 < len(nodes):
                next_start = nodes[i + 1].lineno - 1
                if nodes[i + 1].decorator_list:
                    next_start = nodes[i + 1].decorator_list[0].lineno - 1
                end_line = next_start
            else:
                end_line = len(lines)

            chunk_content = "\n".join(lines[start_line:end_line]).rstrip()
            if not chunk_content or len(chunk_content) < 10:
                continue

            if isinstance(node, ast_module.ClassDef):
                kind = "class"
            elif isinstance(node, ast_module.AsyncFunctionDef):
                kind = "async_function"
            else:
                kind = "function"

            chunks.append({
                "content": chunk_content,
                "resource_kind": kind,
                "resource_name": node.name,
                "resource_namespace": "",
                "file_type": "python",
            })
        return chunks

    def chunk_code_file(content, file_path, c_size, c_overlap):
        ext = file_path.rsplit(".", 1)[-1].lower() if "." in file_path else ""
        if ext in ("yaml", "yml"):
            raw_chunks = parse_yaml_documents(content, file_path)
        elif ext == "py":
            raw_chunks = parse_python_ast(content, file_path)
        elif ext == "json":
            raw_chunks = [{
                "content": content,
                "resource_kind": "",
                "resource_name": file_path.rsplit("/", 1)[-1] if file_path else "",
                "resource_namespace": "",
                "file_type": "json",
            }]
        else:
            raw_chunks = [{
                "content": content,
                "resource_kind": "",
                "resource_name": file_path.rsplit("/", 1)[-1] if file_path else "",
                "resource_namespace": "",
                "file_type": ext if ext else "text",
            }]

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=c_size,
            chunk_overlap=c_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        result = []
        for chunk in raw_chunks:
            text = chunk["content"]
            if len(text) <= c_size:
                result.append(chunk)
            else:
                for sub_text in splitter.split_text(text):
                    result.append({
                        "content": sub_text,
                        "resource_kind": chunk["resource_kind"],
                        "resource_name": chunk["resource_name"],
                        "resource_namespace": chunk["resource_namespace"],
                        "file_type": chunk["file_type"],
                    })
        return result

    # --- End inline chunking logic ---

    excluded_kinds = {kind.strip() for kind in exclude_resource_kinds.split(",") if kind.strip()}
    records = []

    with open(code_data.path, "r", encoding="utf-8") as f:
        for line in f:
            file_data = json.loads(line)
            content = file_data["content"]
            file_path = file_data["path"]
            repo = file_data.get("repo", "")

            # Light cleaning: normalize whitespace but preserve structure
            # (YAML/Python are whitespace-sensitive, so no aggressive cleaning)
            content = content.rstrip()
            if len(content) < 10:
                print(f"Skipping tiny file: {file_path} ({len(content)} chars)")
                continue

            file_unique_id = f"{repo}:{file_path}"
            # Prefer the canonical URL supplied by the GitHub Contents API so the
            # repository's real default branch is retained. Keep the fallback for
            # legacy JSONL artifacts created before citation_url was recorded.
            citation_url = file_data.get("citation_url") or f"https://github.com/{repo}/blob/main/{file_path}"

            chunks = chunk_code_file(content, file_path, chunk_size, chunk_overlap)
            chunks = [chunk for chunk in chunks if chunk["resource_kind"] not in excluded_kinds]

            print(f"File: {file_path} -> {len(chunks)} chunks")
            if not chunks:
                continue

            for chunk_idx, chunk in enumerate(chunks):
                records.append({
                    "file_unique_id": file_unique_id,
                    "repo_name": repo,
                    "file_path": file_path,
                    "file_name": file_data["file_name"],
                    "citation_url": citation_url[:1024],
                    "chunk_index": chunk_idx,
                    "content_text": chunk["content"][:2000],
                    "resource_kind": chunk["resource_kind"][:128],
                    "resource_name": chunk["resource_name"][:256],
                    "resource_namespace": chunk["resource_namespace"][:256],
                    "file_type": chunk["file_type"][:64],
                })

    print(f"Created {len(records)} code chunks; requesting embeddings from TEI service...")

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

    print(f"Embedded {len(records)} code chunks")

    with open(embedded_data.path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


@dsl.component(
    base_image="docker.io/python:3.9",
    packages_to_install=["pymilvus", "numpy"]
)
def store_code_milvus(
    embedded_data: dsl.Input[dsl.Dataset],
    milvus_host: str,
    milvus_port: str,
    collection_name: str,
    repos: str = "",
    directory_paths: str = "",
    prune_removed: bool = True,
    crawl_state: dsl.Input[dsl.Dataset] = None,
):
    """Store code embeddings in the code_rag Milvus collection.

    Idempotent upsert: creates collection if absent, deletes old chunks
    by file_unique_id, then inserts new chunks. Schema version is checked
    against the existing collection description to detect drift.

    When prune_removed is set, files indexed under the crawled
    <repo>:<directory>/ prefixes that this run did not return are deleted
    too, so files removed or renamed upstream leave the index. The prune
    is refused when more than 20% of a prefix is gone, which almost always
    means the download was incomplete rather than files being removed.

    crawl_state carries the complete set of files returned by the download
    (including files that produced zero chunks) plus any failed listings and
    failed file fetches. Failed listings skip pruning for that prefix; failed
    files keep their existing chunks.
    """
    from pymilvus import connections, utility, FieldSchema, CollectionSchema, DataType, Collection
    import json
    import os
    from datetime import datetime

    SCHEMA_VERSION = 1
    SCHEMA_DESCRIPTION = f"RAG collection for Kubeflow code and manifests (v={SCHEMA_VERSION})"
    DELETE_BATCH_SIZE = 100
    # Same guard as milvus_store.find_stale_document_ids: refuse to prune a
    # prefix when more than this share of its indexed files is missing.
    MAX_PRUNE_FRACTION = 0.2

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

    # code_rag schema: kubeflow_docs fields + resource_kind, resource_name,
    # resource_namespace, file_type
    fields = [
        FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
        FieldSchema(name="file_unique_id", dtype=DataType.VARCHAR, max_length=512),
        FieldSchema(name="repo_name", dtype=DataType.VARCHAR, max_length=256),
        FieldSchema(name="file_path", dtype=DataType.VARCHAR, max_length=512),
        FieldSchema(name="file_name", dtype=DataType.VARCHAR, max_length=256),
        FieldSchema(name="citation_url", dtype=DataType.VARCHAR, max_length=1024),
        FieldSchema(name="chunk_index", dtype=DataType.INT64),
        FieldSchema(name="content_text", dtype=DataType.VARCHAR, max_length=2000),
        FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=768),
        FieldSchema(name="last_updated", dtype=DataType.INT64),
        # Code-specific fields
        FieldSchema(name="resource_kind", dtype=DataType.VARCHAR, max_length=128),
        FieldSchema(name="resource_name", dtype=DataType.VARCHAR, max_length=256),
        FieldSchema(name="resource_namespace", dtype=DataType.VARCHAR, max_length=256),
        FieldSchema(name="file_type", dtype=DataType.VARCHAR, max_length=64),
    ]

    schema = CollectionSchema(fields, SCHEMA_DESCRIPTION)

    collection_existed = utility.has_collection(collection_name)
    if collection_existed:
        collection = Collection(collection_name)
        existing_desc = collection.description or ""
        if f"v={SCHEMA_VERSION}" not in existing_desc:
            raise RuntimeError(
                f"Schema version mismatch for {collection_name}. "
                f"Expected v={SCHEMA_VERSION}, found description: '{existing_desc}'. "
                f"Run a migration job to drop+recreate before re-indexing."
            )
        print(f"Using existing collection: {collection_name} (schema v={SCHEMA_VERSION})")
    else:
        collection = Collection(collection_name, schema)
        print(f"Created new collection: {collection_name} (schema v={SCHEMA_VERSION})")

    records = []
    timestamp = int(datetime.now().timestamp())

    with open(embedded_data.path, "r", encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            records.append({
                "file_unique_id": record["file_unique_id"],
                "repo_name": record["repo_name"],
                "file_path": record["file_path"],
                "file_name": record["file_name"],
                "citation_url": record["citation_url"],
                "chunk_index": record["chunk_index"],
                "content_text": record["content_text"],
                "vector": record["embedding"],
                "last_updated": timestamp,
                "resource_kind": record.get("resource_kind", ""),
                "resource_name": record.get("resource_name", ""),
                "resource_namespace": record.get("resource_namespace", ""),
                "file_type": record.get("file_type", ""),
            })

    # The complete download membership, not just embedded rows: a crawled file
    # whose chunks were all excluded still exists upstream and must not be
    # mistaken for a removed file.
    has_crawl_state = False
    crawl_files: set[str] = set()
    failed_files: set[str] = set()
    failed_listings: list[str] = []
    if crawl_state is not None and os.path.exists(crawl_state.path):
        has_crawl_state = True
        with open(crawl_state.path, "r", encoding="utf-8") as f:
            state = json.load(f)
        crawl_files = set(state.get("files", []))
        failed_files = set(state.get("failed_files", []))
        failed_listings = [p.rstrip("/") for p in state.get("failed_listings", [])]

    def listing_failed(prefix: str) -> bool:
        repo, _, directory = prefix.partition(":")
        directory = directory.strip("/")
        for failed in failed_listings:
            failed_repo, _, failed_dir = failed.partition(":")
            if failed_repo != repo:
                continue
            failed_dir = failed_dir.strip("/")
            # A repository-root prefix has no directory boundary, so any nested
            # listing failure under that repo makes the crawl incomplete.
            if not directory or not failed_dir:
                return True
            if (
                failed_dir == directory
                or failed_dir.startswith(directory + "/")
                or directory.startswith(failed_dir + "/")
            ):
                return True
        return False

    if records or (collection_existed and len(collection.indexes) > 0):
        if collection_existed and len(collection.indexes) > 0:
            collection.load()
            unique_ids = sorted(set(r["file_unique_id"] for r in records))
            current_ids = (crawl_files if has_crawl_state else set(unique_ids)) | failed_files
            # Crawled files that produced no chunks still need their old chunks
            # (e.g. from before an exclusion rule changed) removed.
            zero_chunk_ids = sorted((crawl_files if has_crawl_state else set()) - set(unique_ids))
            stale_ids: list[str] = []
            try:
                if prune_removed and repos:
                    # Discover stale files before any write, so a refused
                    # prune leaves the index untouched.
                    prefixes = []
                    for repo_name in repos.split(","):
                        repo_name = repo_name.strip()
                        if not repo_name:
                            continue
                        for directory in directory_paths.split(","):
                            directory = directory.strip().strip("/")
                            prefixes.append(f"{repo_name}:{directory}/" if directory else f"{repo_name}:")
                    for prefix in sorted(set(prefixes)):
                        if listing_failed(prefix):
                            print(f"Skipping pruning under '{prefix}': directory listing failed")
                            continue
                        indexed_ids: set[str] = set()
                        escaped_prefix = prefix.replace("\\", "\\\\").replace('"', '\\"')
                        iterator = collection.query_iterator(
                            expr=f'file_unique_id like "{escaped_prefix}%"',
                            output_fields=["file_unique_id"],
                            batch_size=1000,
                        )
                        try:
                            while True:
                                rows = iterator.next()
                                if not rows:
                                    break
                                indexed_ids.update(row["file_unique_id"] for row in rows)
                        finally:
                            iterator.close()
                        stale = sorted(indexed_ids - current_ids)
                        if indexed_ids and len(stale) > MAX_PRUNE_FRACTION * len(indexed_ids):
                            raise RuntimeError(
                                f"Refusing to prune {len(stale)} of {len(indexed_ids)} indexed files "
                                f"under '{prefix}' (limit {MAX_PRUNE_FRACTION:.0%}). The download is "
                                "probably incomplete; nothing was written."
                            )
                        stale_ids.extend(stale)
                    stale_ids = sorted(set(stale_ids))

                ids_to_delete = sorted(set(unique_ids) | set(stale_ids) | set(zero_chunk_ids))
                deleted = 0
                for i in range(0, len(ids_to_delete), DELETE_BATCH_SIZE):
                    batch_ids = ids_to_delete[i:i + DELETE_BATCH_SIZE]
                    quoted = ", ".join(json.dumps(uid) for uid in batch_ids)
                    expr = f"file_unique_id in [{quoted}]"
                    old = collection.query(expr=expr, output_fields=["id"], limit=16384)
                    if old:
                        collection.delete(expr)
                        deleted += len(old)
                if deleted:
                    collection.flush()
                    print(f"Deleted {deleted} old chunks for {len(ids_to_delete)} files")
                if stale_ids:
                    print(f"Pruned {len(stale_ids)} files no longer in the source: {stale_ids[:20]}")
            except Exception as e:
                print(f"ERROR during delete phase: {e}")
                raise

        if records:
            # Insert new chunks (failure-aware)
            batch_size = 1000
            inserted = 0
            try:
                for i in range(0, len(records), batch_size):
                    batch = records[i:i + batch_size]
                    collection.insert(batch)
                    inserted += len(batch)
                collection.flush()
            except Exception as e:
                print(f"ERROR during insert. Inserted={inserted}/{len(records)}. Error: {e}")
                failed_ids = sorted(set(r["file_unique_id"] for r in records[i:i + batch_size]))
                print(f"Failed batch starts at record {i}, file_unique_ids in failing batch: {failed_ids}")
                raise

            # Create index if not already present
            if not collection.has_index():
                index_params = {
                    "metric_type": "COSINE",
                    "index_type": "FLAT",
                    "params": {"nlist": min(1024, len(records))},
                }
                collection.create_index("vector", index_params, timeout=120)
            collection.load()
            print(f"Inserted {len(records)} records. Total: {collection.num_entities}")
        else:
            print("No records to insert")
    else:
        print("No records to insert")


@dsl.pipeline(
    name="code-rag",
    description="RAG pipeline for ingesting Kubeflow code and YAML manifests"
)
def code_rag_pipeline(
    # Pruning removes chunks of files deleted inside a crawled repo. A renamed
    # repo is different: its old prefix is no longer crawled, so chunks indexed
    # under the old repo name (e.g. kubeflow/manifests) still need a one-time
    # manual delete (repo_name == "kubeflow/manifests") after the first run.
    repos: str = "kubeflow/community-distribution",
    directory_paths: str = "applications,common,experimental/helm",
    file_extensions: str = "yaml,yml,py,json",
    github_token: str = "",
    chunk_size: int = 1000,
    chunk_overlap: int = 100,
    exclude_resource_kinds: str = "CustomResourceDefinition",
    embeddings_service_url: str = (
        "http://embeddings-service-predictor.ml-infra.svc.cluster.local/embed"
    ),
    embedding_batch_size: int = DEFAULT_EMBEDDING_BATCH_SIZE,
    milvus_host: str = "milvus-milvus.ml-infra.svc.cluster.local",
    milvus_port: str = "19530",
    collection_name: str = CODE_COLLECTION,
    prune_removed: bool = True,
):
    download_task = download_github_code(
        repos=repos,
        directory_paths=directory_paths,
        file_extensions=file_extensions,
        github_token=github_token,
    )

    if k8s is not None:
        k8s.use_secret_as_env(
            download_task,
            secret_name="github-pat",
            secret_key_to_env={"Github_Pat": "Github_Pat"},
        )

    chunk_task = chunk_and_embed_code(
        code_data=download_task.outputs["code_data"],
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        exclude_resource_kinds=exclude_resource_kinds,
        embeddings_service_url=embeddings_service_url,
        embedding_batch_size=embedding_batch_size,
    )

    store_task = store_code_milvus(
        embedded_data=chunk_task.outputs["embedded_data"],
        milvus_host=milvus_host,
        milvus_port=milvus_port,
        collection_name=collection_name,
        repos=repos,
        directory_paths=directory_paths,
        prune_removed=prune_removed,
        crawl_state=download_task.outputs["crawl_state"],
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
    os.environ["KFP_DISABLE_EXECUTION_CACHING_BY_DEFAULT"] = "true"

    kfp.compiler.Compiler().compile(
        pipeline_func=code_rag_pipeline,
        package_path="code_rag_pipeline.yaml",
    )
