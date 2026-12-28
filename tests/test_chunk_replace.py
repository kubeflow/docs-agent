import re
import sys
from pathlib import Path

import pytest

PIPELINES_DIR = Path(__file__).parent.parent / "docs-agent-mcp" / "pipelines"
sys.path.insert(0, str(PIPELINES_DIR / "utils"))

import chunk_replace  # noqa: E402
from chunk_replace import replace_chunks  # noqa: E402


class FakeCollection:
    def __init__(self, rows):
        self.rows = [dict(r) for r in rows]
        self.next_id = max((r["id"] for r in self.rows), default=0) + 1
        self.fail_insert_on_call = None
        self.insert_calls = 0

    def query(self, expr, output_fields, limit):
        wanted = set(re.findall(r'"([^"]+)"', expr))
        return [{"id": r["id"]} for r in self.rows if r["file_unique_id"] in wanted][:limit]

    def insert(self, batch):
        self.insert_calls += 1
        if self.insert_calls == self.fail_insert_on_call:
            raise RuntimeError("milvus rejected batch")
        for row in batch:
            self.rows.append({**row, "id": self.next_id})
            self.next_id += 1

    def delete(self, expr):
        ids = {int(x) for x in re.findall(r"\d+", expr)}
        self.rows = [r for r in self.rows if r["id"] not in ids]

    def flush(self):
        pass


def chunk(uid, text):
    return {"file_unique_id": uid, "content_text": text}


def stored(collection, uid):
    return sorted(r["content_text"] for r in collection.rows if r["file_unique_id"] == uid)


def test_replace_swaps_old_chunks_for_new():
    coll = FakeCollection(
        [
            {"id": 1, "file_unique_id": "issue-a", "content_text": "a old 1"},
            {"id": 2, "file_unique_id": "issue-a", "content_text": "a old 2"},
            {"id": 3, "file_unique_id": "issue-b", "content_text": "b kept"},
        ]
    )
    removed = replace_chunks(
        coll, [chunk("issue-a", "a new 1"), chunk("issue-a", "a new 2"), chunk("issue-a", "a new 3")], "file_unique_id"
    )

    assert removed == 2
    assert stored(coll, "issue-a") == ["a new 1", "a new 2", "a new 3"]
    assert stored(coll, "issue-b") == ["b kept"]


def test_failed_insert_keeps_old_chunks():
    coll = FakeCollection([{"id": 1, "file_unique_id": "issue-a", "content_text": "a old"}])
    coll.fail_insert_on_call = 1

    with pytest.raises(RuntimeError):
        replace_chunks(coll, [chunk("issue-a", "a new")], "file_unique_id")

    assert stored(coll, "issue-a") == ["a old"]


def test_failed_second_batch_keeps_old_chunks():
    coll = FakeCollection([{"id": 1, "file_unique_id": "issue-a", "content_text": "a old"}])
    coll.fail_insert_on_call = 2
    records = [chunk("issue-a", "a new 1"), chunk("issue-a", "a new 2"), chunk("issue-a", "a new 3")]

    with pytest.raises(RuntimeError):
        replace_chunks(coll, records, "file_unique_id", insert_batch=2)

    assert "a old" in stored(coll, "issue-a")


def test_refuses_partial_replace_when_query_truncates(monkeypatch):
    monkeypatch.setattr(chunk_replace, "QUERY_LIMIT", 2)
    coll = FakeCollection(
        [
            {"id": 1, "file_unique_id": "issue-a", "content_text": "a 1"},
            {"id": 2, "file_unique_id": "issue-a", "content_text": "a 2"},
        ]
    )

    with pytest.raises(RuntimeError):
        replace_chunks(coll, [chunk("issue-a", "a new")], "file_unique_id")

    assert stored(coll, "issue-a") == ["a 1", "a 2"]
