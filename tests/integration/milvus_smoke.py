"""Run with the MCP image on the isolated flo427-isolated Docker network.

Mount this checkout read-only at /repo and run python /repo/tests/integration/milvus_smoke.py.
GitHub and embeddings use fixtures. The disposable server must support BM25.
"""

import asyncio
from datetime import datetime, timezone
from pathlib import Path
import sqlite3
import sys
from types import SimpleNamespace
from unittest.mock import patch
import uuid

from fastmcp import Client
from pymilvus import MilvusClient

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "docs-agent-mcp" / "mcp-server"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "docs-agent-mcp" / "pipelines" / "utils"))

import code_sync
import milvus_search
import server
from code_store import CodeStore
from issue_store import COLLECTION, IssueStore
from issue_sync import Journal, sync
from repo_catalog import repositories

URI = "http://flo427-milvus:19530"
COMMIT = "a" * 40
REPOS = repositories("code")
assert REPOS.keys() == repositories("issues").keys()


def vector(text, **kwargs):
    return [float("repair" in text), 0.1] + [0.0] * 766


def embed(texts):
    return [vector(text) for text in texts]


def seed(client):
    issues = IssueStore(client, embed)
    code = CodeStore(client, embed)
    journal = Journal(":memory:")
    files = sqlite3.connect(":memory:")
    for key, repo in enumerate(REPOS, 1):
        issue = dict(
            id=key,
            number=42,
            title="Storage",
            body="Volume unavailable",
            labels=[{"name": "bug"}],
            state="open",
            comments=1,
            updated_at="2026-01-01T00:00:00Z",
        )
        comment = dict(id=key + 100, body="Old content " * 100, updated_at=issue["updated_at"])
        source = SimpleNamespace(
            repo=repo, repo_id=key, issues=lambda since, until: [issue], comments=lambda row: [comment]
        )
        sync(source, issues, journal, datetime(2026, 1, 2, tzinfo=timezone.utc), 1)
        # The issue body and a new comment remain indexable even if the old
        # comment disappears from the response. A later complete read heals it.
        issue.update(body="Storage volume unavailable", comments=2)
        visible = dict(id=key + 200, body="Temporary workaround", updated_at=issue["updated_at"])
        source.comments = lambda row: [visible]
        partial = sync(source, issues, journal, datetime(2026, 1, 3, tzinfo=timezone.utc), 1)
        assert partial["comment_mismatches"] == 1
        assert journal.checkpoint(f"{issues.name}:{key}") == partial["through"]
        rows = client.query(
            COLLECTION, filter=f"issue_id == {key}", output_fields=["comment_id"], consistency_level="Strong"
        )
        assert {row["comment_id"] for row in rows} == {0, comment["id"], visible["id"]}
        source.comments = lambda row: [comment, visible]
        healed = sync(source, issues, journal, datetime(2026, 1, 4, tzinfo=timezone.utc), 1)
        assert healed["comment_mismatches"] == 0
        issue["comments"] = 1
        source.comments = lambda row: [comment]
        sync(source, issues, journal, datetime(2026, 1, 5, tzinfo=timezone.utc), 1)
        comment["body"] = "Use repair for this volume"
        # Manual audit must catch a same-count comment edit even with unchanged issue metadata.
        audit = sync(source, issues, journal, datetime(2026, 1, 9, tzinfo=timezone.utc), 0)
        replay = sync(source, issues, journal, datetime(2026, 1, 10, tzinfo=timezone.utc), 1)
        assert audit["verified"] == 1 and replay["verified"] == 0
        assert len(issues.inventory(key)) == 2
        assert issues.issue_ids(repo) == {key}
        path = "src/storage.py"
        for commit in ("b" * 40, COMMIT):
            with (
                patch.object(code_sync, "inventory", return_value=(commit, {path: commit})),
                patch.object(code_sync, "_stream_changes", return_value=[(path, b"def repair():\n    return True\n")]),
            ):
                result = code_sync.sync_code(repo, code, files)
                assert result["changed"] == 1
                assert result["retired_chunks"] == int(commit == COMMIT)
                assert code_sync.sync_code(repo, code, files)["unchanged"] == 1
    files.close()
    journal.db.close()
    client.flush(code.name)
    client.flush(COLLECTION)


async def exercise():
    async with Client(server.mcp) as mcp:
        for key, repo in enumerate(REPOS, 1):
            for query in ("#42", "repair"):
                result = await mcp.call_tool("search_github_issues", {"query": query, "repo": repo, "state": "open"})
                data = result.structured_content
                assert data and data.get("citations"), result
                root = f"https://github.com/{repo}/issues/42"
                assert {c["url"] for c in data["citations"]} == {root, f"{root}#issuecomment-{key + 100}"}, data
                assert data["retrieval"]["thread_count"] == 1 and not data["retrieval"]["context_degraded"]
                assert "Old content" not in str(result.content)
            result = await mcp.call_tool("search_kubeflow_code", {"query": "repair src/storage.py", "repo": repo})
            data = result.structured_content
            assert data and data.get("citations"), result
            assert all(
                c["url"].startswith(f"https://github.com/{repo}/blob/{COMMIT}/src/storage.py#L")
                for c in data["citations"]
            ), data


def main():
    admin = MilvusClient(uri=URI)
    database = "smoke_" + uuid.uuid4().hex
    admin.create_database(db_name=database)
    client = MilvusClient(uri=URI, db_name=database)
    try:
        seed(client)
        milvus_search.client = client
        milvus_search.ISSUES_COLLECTION_NAME = COLLECTION
        milvus_search.ISSUES_SEARCH_MODE = "hybrid"
        milvus_search.embed_query = vector
        assert milvus_search.collection_has_bm25(COLLECTION)
        asyncio.run(exercise())
        print(
            f"PASS {len(REPOS)} repositories, Milvus replacement, hybrid and exact issues, dense code, scoped citations"
        )
    finally:
        for name in {COLLECTION, "code_rag"}.intersection(client.list_collections()):
            client.drop_collection(name)
        client.close()
        admin.drop_database(db_name=database)
        admin.close()


if __name__ == "__main__":
    main()
