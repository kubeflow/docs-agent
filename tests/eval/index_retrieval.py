"""Opt-in, read-only retrieval check. Run with MCP service environment and dependencies."""

import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent


def evaluate(search, cases):
    ranks = []
    for case in cases:
        if "retrieval" not in case:
            continue
        repo = case["expect"]["repo"]
        query, target = case["retrieval"]["query"], case["retrieval"]["target"]
        issues = isinstance(target, int)
        collection = "issues_rag_threads" if issues else "code_rag"
        key = "issue_number" if issues else "file_path"
        hits = search(
            collection, query, 5, [key, "repo_name", "citation_url"], filter_expr="repo_name == " + json.dumps(repo)
        )
        rows = [hit["entity"] for hit in hits]
        if any(
            row["repo_name"] != repo or not row["citation_url"].startswith(f"https://github.com/{repo}/")
            for row in rows
        ):
            raise ValueError(f"Wrong repository or citation in {case['id']}")
        rank = next((i for i, row in enumerate(rows, 1) if row[key] == target), 0)
        print(case["id"], rank or "miss")
        ranks.append(rank)
    if not ranks:
        raise ValueError("No retrieval cases")
    print("Hit@5", sum(bool(r) for r in ranks) / len(ranks), "MRR@5", sum(1 / r for r in ranks if r) / len(ranks))
    return all(ranks)


if __name__ == "__main__":
    sys.path.insert(0, str(HERE.parents[1] / "docs-agent-mcp/mcp-server"))
    import milvus_search as search
    from pymilvus import MilvusClient

    search.ISSUES_COLLECTION_NAME = "issues_rag_threads"
    search.ISSUES_SEARCH_MODE = "hybrid"
    search.client = MilvusClient(uri=search.MILVUS_URI, user=search.MILVUS_USER, password=search.MILVUS_PASSWORD)
    try:
        cases = json.loads((HERE / "flo_eval_dataset.json").read_text(encoding="utf-8"))["cases"]
        raise SystemExit(0 if evaluate(search.search_collection, cases) else 1)
    finally:
        search.client.close()
