"""store_embedded_records must not lose a document's chunks when replacing them fails (#270)."""

import json
import re
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

sys.modules.setdefault("pymilvus", MagicMock())
ROOT = Path(__file__).resolve().parents[1] / "docs-agent-mcp"
for path in (ROOT / "pipelines", ROOT / "pipelines" / "utils"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import milvus_store  # noqa: E402

COLLECTION = "kubeflow_docs_staging"
DOC_A = "website:content/en/docs/a.md"
DOC_B = "website:content/en/docs/b.md"


class InsertFailed(RuntimeError):
    pass


class FakeIterator:
    def __init__(self, rows, batch_size):
        self.rows = rows
        self.batch_size = batch_size

    def next(self):
        page, self.rows = self.rows[: self.batch_size], self.rows[self.batch_size :]
        return page

    def close(self):
        pass


class FakeMilvus:
    """In-memory collection with auto_id primary keys and the filters milvus_store uses."""

    def __init__(self, rows=()):
        self.rows = {}
        self.next_id = 1
        self.fail_insert_call = None
        self.drop_last_row_on_insert = False
        self.under_report_insert_count = False
        self.fail_delete = False
        self.insert_calls = 0
        for row in rows:
            self._add(row)

    def _add(self, row):
        pk = self.next_id
        self.next_id += 1
        self.rows[pk] = {**row, "id": pk}
        return pk

    def _matches(self, row, expr):
        if match := re.fullmatch(r"document_id in \[(.*)\]", expr):
            return row["document_id"] in json.loads(f"[{match.group(1)}]")
        if match := re.fullmatch(r'document_id like "(.*)%"', expr):
            return row["document_id"].startswith(match.group(1))
        raise AssertionError(f"unexpected filter {expr!r}")

    def contents(self):
        return sorted((row["document_id"], row["content_text"]) for row in self.rows.values())

    # MilvusClient API surface used by store_embedded_records
    def get_server_version(self):
        return "2.6.0"

    def has_collection(self, name):
        return True

    def describe_collection(self, name):
        return {"description": milvus_store.SCHEMA_DESCRIPTION}

    def load_collection(self, name):
        pass

    def query_iterator(self, collection_name, filter, output_fields, batch_size):
        rows = [
            {field: row[field] for field in output_fields} for row in self.rows.values() if self._matches(row, filter)
        ]
        return FakeIterator(rows, batch_size)

    def insert(self, collection_name, data):
        self.insert_calls += 1
        if self.insert_calls == self.fail_insert_call:
            raise InsertFailed("insert batch rejected")
        if self.drop_last_row_on_insert:
            data = data[:-1]
        ids = [self._add(row) for row in data]
        return {"insert_count": len(ids) - self.under_report_insert_count, "ids": ids}

    def delete(self, collection_name, filter=None, ids=None):
        if self.fail_delete:
            raise RuntimeError("delete rejected")
        doomed = [pk for pk, row in self.rows.items() if (pk in ids if ids is not None else self._matches(row, filter))]
        for pk in doomed:
            del self.rows[pk]
        return {"delete_count": len(doomed)}

    def flush(self, name):
        pass

    def get_collection_stats(self, name):
        return {"row_count": len(self.rows)}

    def list_indexes(self, collection_name):
        return [milvus_store.DENSE_FIELD, milvus_store.SPARSE_FIELD]


def indexed_row(document_id, text):
    return {"document_id": document_id, "content_text": text}


def write_records(tmp_path, chunks):
    path = tmp_path / "embedded.jsonl"
    lines = []
    for index, (document_id, text) in enumerate(chunks):
        record = {
            "file_unique_id": document_id,
            "content_text": text,
            "embedding": [0.0] * milvus_store.DENSE_DIM,
            "chunk_index": index,
            "citation_url": "https://www.kubeflow.org/docs/",
            "file_path": document_id.split(":", 1)[1],
        }
        lines.append(json.dumps(record))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(path)


def store(path, client, **kwargs):
    return milvus_store.store_embedded_records(
        path,
        milvus_host="",
        milvus_port="",
        collection_name=COLLECTION,
        clean_rebuild=False,
        clean_rebuild_confirmation="",
        maintenance_lock_token="",
        client=client,
        **kwargs,
    )


OLD = [(DOC_A, "a old 0"), (DOC_A, "a old 1"), (DOC_B, "b old 0")]
NEW = [(DOC_A, "a new 0"), (DOC_A, "a new 1"), (DOC_A, "a new 2"), (DOC_B, "b new 0")]


@pytest.fixture
def client():
    return FakeMilvus(indexed_row(*chunk) for chunk in OLD)


def test_successful_run_replaces_each_document_chunks(client, tmp_path):
    metrics = store(write_records(tmp_path, NEW), client)

    assert client.contents() == sorted(NEW)
    assert metrics["inserted_count"] == len(NEW)
    assert metrics["entity_count"] == len(NEW)


def test_failed_first_insert_batch_keeps_previous_chunks(client, tmp_path):
    client.fail_insert_call = 1

    with pytest.raises(InsertFailed):
        store(write_records(tmp_path, NEW), client)

    assert client.contents() == sorted(OLD)


def test_failed_later_insert_batch_keeps_previous_chunks_and_removes_partial_ones(client, tmp_path, monkeypatch):
    monkeypatch.setattr(milvus_store, "INSERT_BATCH_SIZE", 2)
    client.fail_insert_call = 2

    with pytest.raises(InsertFailed):
        store(write_records(tmp_path, NEW), client)

    assert client.contents() == sorted(OLD)


def test_failed_cleanup_leaves_duplicates_not_gaps_and_next_run_converges(client, tmp_path):
    path = write_records(tmp_path, NEW)
    client.fail_delete = True

    with pytest.raises(RuntimeError, match="delete rejected"):
        store(path, client)
    assert client.contents() == sorted(OLD + NEW)

    client.fail_delete = False
    store(path, client)
    assert client.contents() == sorted(NEW)


def test_failed_insert_whose_rollback_also_fails_converges_on_next_run(client, tmp_path, monkeypatch):
    monkeypatch.setattr(milvus_store, "INSERT_BATCH_SIZE", 2)
    path = write_records(tmp_path, NEW)
    client.fail_insert_call = 2
    client.fail_delete = True

    with pytest.raises(InsertFailed):
        store(path, client)
    assert set(OLD) <= set(client.contents())

    client.fail_delete = False
    store(path, client)
    assert client.contents() == sorted(NEW)


def test_failed_insert_does_not_prune_removed_documents(client, tmp_path):
    client = FakeMilvus(
        indexed_row(*chunk) for chunk in OLD + [(f"website:content/en/docs/p{i}.md", "kept") for i in range(8)]
    )
    client.fail_insert_call = 1
    current = NEW + [(f"website:content/en/docs/p{i}.md", "kept") for i in range(7)]
    before = client.contents()

    with pytest.raises(InsertFailed):
        store(write_records(tmp_path, current), client, prune_prefix="website:content/en/docs/")

    assert client.contents() == before


def test_successful_run_prunes_removed_documents(client, tmp_path):
    client = FakeMilvus(
        indexed_row(*chunk) for chunk in OLD + [(f"website:content/en/docs/p{i}.md", "kept") for i in range(8)]
    )
    current = NEW + [(f"website:content/en/docs/p{i}.md", "kept") for i in range(7)]

    metrics = store(write_records(tmp_path, current), client, prune_prefix="website:content/en/docs/")

    assert client.contents() == sorted(current)
    assert metrics["pruned_documents"] == 1


def test_partial_insert_keeps_previous_chunks(client, tmp_path):
    # Milvus reports success but stores only 3 of the 4 rows; the dropped one is the
    # only replacement for DOC_B, so retiring DOC_B's old chunk would leave it empty.
    client.drop_last_row_on_insert = True

    with pytest.raises(RuntimeError, match="inserted 3 of 4 rows"):
        store(write_records(tmp_path, NEW), client)

    assert client.contents() == sorted(OLD)


def test_lower_insert_count_than_ids_is_a_partial_insert(client, tmp_path):
    client.under_report_insert_count = True

    with pytest.raises(RuntimeError, match=r"inserted 3 of 4 rows \(insert_count=3, ids=4\)"):
        store(write_records(tmp_path, NEW), client)

    assert client.contents() == sorted(OLD)
