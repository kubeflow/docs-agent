import re
import sys
from pathlib import Path

import pytest

PIPELINES_DIR = Path(__file__).parent.parent / "docs-agent-mcp" / "pipelines"
sys.path.insert(0, str(PIPELINES_DIR / "utils"))

import chunk_replace  # noqa: E402
from chunk_replace import replace_chunks  # noqa: E402


class FakeIterator:
    """Pages through matches the way pymilvus QueryIterator does: empty page means done."""

    def __init__(self, hits, batch_size):
        self.hits = hits
        self.batch_size = batch_size
        self.pos = 0
        self.closed = False

    def next(self):
        page = self.hits[self.pos : self.pos + self.batch_size]
        self.pos += len(page)
        return page

    def close(self):
        self.closed = True


class FakeCollection:
    def __init__(self, rows):
        self.rows = [dict(r) for r in rows]
        self.next_id = max((r["id"] for r in self.rows), default=0) + 1
        self.fail_insert_on_call = None
        self.insert_calls = 0

    def query_iterator(self, batch_size, expr, output_fields):
        wanted = set(re.findall(r'"([^"]+)"', expr))
        hits = [{"id": r["id"]} for r in self.rows if r["file_unique_id"] in wanted]
        return FakeIterator(hits, batch_size)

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


def test_finds_ids_across_pages(monkeypatch):
    monkeypatch.setattr(chunk_replace, "QUERY_BATCH", 2)
    coll = FakeCollection([{"id": i, "file_unique_id": "issue-a", "content_text": f"a {i}"} for i in range(1, 6)])

    assert sorted(chunk_replace.find_chunk_ids(coll, ["issue-a"], "file_unique_id")) == [1, 2, 3, 4, 5]


def test_replace_recovers_after_failed_cleanup(monkeypatch):
    # Leftover duplicates from a failed cleanup must not block later runs
    monkeypatch.setattr(chunk_replace, "QUERY_BATCH", 2)
    rows = [{"id": i, "file_unique_id": "issue-a", "content_text": f"dup {i}"} for i in range(1, 21)]
    coll = FakeCollection(rows)

    removed = replace_chunks(coll, [chunk("issue-a", "a new")], "file_unique_id")

    assert removed == 20
    assert stored(coll, "issue-a") == ["a new"]


def test_iterator_is_closed_after_use():
    coll = FakeCollection([{"id": 1, "file_unique_id": "issue-a", "content_text": "a"}])
    seen = []
    original = coll.query_iterator

    def spy(**kwargs):
        iterator = original(**kwargs)
        seen.append(iterator)
        return iterator

    coll.query_iterator = spy
    chunk_replace.find_chunk_ids(coll, ["issue-a"], "file_unique_id")

    assert seen and all(it.closed for it in seen)
