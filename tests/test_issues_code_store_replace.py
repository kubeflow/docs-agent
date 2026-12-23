"""The issues and code store steps must not lose indexed chunks when replacing them fails.

The store components run in their own containers, so they are loaded from the pipeline
files and called directly, with a stateful in-memory stand-in for the pymilvus ORM API.
"""

import importlib.util
import json
import re
import sys
import time
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

PIPELINES_DIR = Path(__file__).resolve().parents[1] / "docs-agent-mcp" / "pipelines"
DOC_A = "kubeflow/sdk#1"
DOC_B = "kubeflow/sdk#2"


class InsertFailed(RuntimeError):
    pass


# --- a minimal kfp, enough to import the pipeline modules without the KFP SDK -----------


class _Subscriptable:
    def __class_getitem__(cls, item):
        return cls


def fake_kfp_modules():
    def component(*args, **kwargs):
        return lambda func: SimpleNamespace(python_func=func)

    def pipeline(*args, **kwargs):
        return lambda func: func

    dsl = ModuleType("kfp.dsl")
    dsl.component = component
    dsl.pipeline = pipeline
    dsl.Input = dsl.Output = _Subscriptable
    dsl.Dataset = object
    dsl.__all__ = []
    kfp = ModuleType("kfp")
    kfp.dsl = dsl
    kfp.kubernetes = ModuleType("kfp.kubernetes")
    kfp.compiler = ModuleType("kfp.compiler")
    return {"kfp": kfp, "kfp.dsl": dsl, "kfp.kubernetes": kfp.kubernetes, "kfp.compiler": kfp.compiler}


def load_pipeline(file_name, monkeypatch):
    for name, module in fake_kfp_modules().items():
        monkeypatch.setitem(sys.modules, name, module)
    for path in (PIPELINES_DIR, PIPELINES_DIR / "utils"):
        monkeypatch.syspath_prepend(str(path))
    spec = importlib.util.spec_from_file_location(file_name.replace("-", "_")[:-3], PIPELINES_DIR / file_name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --- in-memory pymilvus ORM collection ---------------------------------------------------


class FakeIterator:
    def __init__(self, rows, batch_size):
        self.rows = rows
        self.batch_size = batch_size

    def next(self):
        page, self.rows = self.rows[: self.batch_size], self.rows[self.batch_size :]
        return page

    def close(self):
        pass


class FakeCollection:
    """Auto-id primary keys, plus the `in` filters the store components use."""

    def __init__(self, description, rows=()):
        self.description = description
        self.indexes = [object()]
        self.rows = {}
        self.next_id = 1
        self.fail_insert_call = None
        self.drop_last_row_on_insert = False
        self.err_count_on_insert = 0
        self.fail_flush_call = None
        self.flush_calls = 0
        self.fail_delete = False
        self.failing_delete_calls = 0
        self.insert_calls = 0
        for row in rows:
            self._add(row)

    def _add(self, row):
        pk = self.next_id
        self.next_id += 1
        self.rows[pk] = {**row, "id": pk}
        return pk

    def _matches(self, row, expr):
        match = re.fullmatch(r"(file_unique_id|id) in \[(.*)\]", expr)
        if not match:
            raise AssertionError(f"unexpected expr {expr!r}")
        return row[match.group(1)] in json.loads(f"[{match.group(2)}]")

    def contents(self):
        return sorted((row["file_unique_id"], row["content_text"]) for row in self.rows.values())

    def load(self):
        pass

    def flush(self):
        self.flush_calls += 1
        if self.flush_calls == self.fail_flush_call:
            raise RuntimeError("flush rejected")

    def has_index(self):
        return True

    @property
    def num_entities(self):
        return len(self.rows)

    def query(self, expr, output_fields, limit=None):
        rows = [
            {field: row[field] for field in output_fields} for row in self.rows.values() if self._matches(row, expr)
        ]
        return rows[:limit] if limit else rows

    def query_iterator(self, batch_size=1000, expr=None, output_fields=None, **kwargs):
        return FakeIterator(self.query(expr, output_fields), batch_size)

    def insert(self, data):
        self.insert_calls += 1
        if self.insert_calls == self.fail_insert_call:
            raise InsertFailed("insert batch rejected")
        if self.drop_last_row_on_insert:
            data = data[:-1]
        return SimpleNamespace(
            primary_keys=[self._add(row) for row in data], insert_count=len(data), err_count=self.err_count_on_insert
        )

    def delete(self, expr):
        if self.fail_delete or self.failing_delete_calls:
            self.failing_delete_calls = max(0, self.failing_delete_calls - 1)
            raise RuntimeError("delete rejected")
        doomed = [pk for pk, row in self.rows.items() if self._matches(row, expr)]
        for pk in doomed:
            del self.rows[pk]
        return SimpleNamespace(delete_count=len(doomed))


def fake_pymilvus(collection):
    module = ModuleType("pymilvus")
    module.connections = SimpleNamespace(connect=lambda *args, **kwargs: None)
    module.utility = SimpleNamespace(has_collection=lambda name: True)
    module.Collection = lambda *args, **kwargs: collection
    module.FieldSchema = lambda *args, **kwargs: None
    module.CollectionSchema = lambda *args, **kwargs: None
    module.DataType = SimpleNamespace(INT64="INT64", VARCHAR="VARCHAR", FLOAT_VECTOR="FLOAT_VECTOR")
    return module


# --- the two store steps ----------------------------------------------------------------


def issue_record(document_id, text):
    return {
        "file_unique_id": document_id,
        "repo_name": "kubeflow/sdk",
        "issue_number": int(document_id.split("#")[1]),
        "issue_state": "open",
        "issue_labels": "",
        "citation_url": "https://github.com/kubeflow/sdk/issues/1",
        "chunk_index": 0,
        "content_text": text,
        "embedding": [0.0],
        "source_type": "issue",
    }


def code_record(document_id, text):
    return {
        "file_unique_id": document_id,
        "repo_name": "kubeflow/sdk",
        "file_path": "file.py",
        "file_name": "file.py",
        "citation_url": "https://github.com/kubeflow/sdk/blob/main/file.py",
        "chunk_index": 0,
        "content_text": text,
        "embedding": [0.0],
    }


STEPS = {
    "issues": ("issues-pipeline.py", "store_issues_milvus", "RAG collection for GitHub issues (v=1)", issue_record),
    "code": ("code-pipeline.py", "store_code_milvus", "RAG collection for Kubeflow code (v=1)", code_record),
}

OLD = [(DOC_A, "a old 0"), (DOC_A, "a old 1"), (DOC_B, "b old 0")]
NEW = [(DOC_A, "a new 0"), (DOC_A, "a new 1"), (DOC_A, "a new 2"), (DOC_B, "b new 0")]
# The components insert in batches of 1000, so this needs a second batch.
MANY_NEW = [(DOC_A, f"a new {i}") for i in range(1000)] + [(DOC_B, "b new 0")]


@pytest.fixture(params=sorted(STEPS))
def step(request, monkeypatch, tmp_path):
    file_name, component, description, make_record = STEPS[request.param]
    collection = FakeCollection(description, ({"file_unique_id": doc, "content_text": text} for doc, text in OLD))
    monkeypatch.setitem(sys.modules, "pymilvus", fake_pymilvus(collection))
    monkeypatch.setenv("MILVUS_PASSWORD", "test-password")
    monkeypatch.setattr(time, "sleep", lambda seconds: None)
    store = getattr(load_pipeline(file_name, monkeypatch), component).python_func

    def run(chunks):
        path = tmp_path / "embedded.jsonl"
        path.write_text("\n".join(json.dumps(make_record(doc, text)) for doc, text in chunks) + "\n", encoding="utf-8")
        store(
            embedded_data=SimpleNamespace(path=str(path)),
            milvus_host="milvus.test",
            milvus_port="19530",
            collection_name="test_collection",
        )

    return SimpleNamespace(name=request.param, run=run, collection=collection)


def test_successful_run_replaces_each_document_chunks(step):
    step.run(NEW)

    assert step.collection.contents() == sorted(NEW)


def test_failed_first_insert_batch_keeps_previous_chunks(step):
    step.collection.fail_insert_call = 1

    with pytest.raises(InsertFailed):
        step.run(NEW)

    assert step.collection.contents() == sorted(OLD)


def test_failed_later_insert_batch_keeps_previous_chunks_and_removes_partial_ones(step):
    step.collection.fail_insert_call = 2

    with pytest.raises(InsertFailed):
        step.run(MANY_NEW)

    assert step.collection.contents() == sorted(OLD)


def test_failed_cleanup_leaves_duplicates_not_gaps_and_next_run_converges(step):
    step.collection.fail_delete = True

    with pytest.raises(RuntimeError, match="delete rejected"):
        step.run(NEW)
    assert step.collection.contents() == sorted(OLD + NEW)

    step.collection.fail_delete = False
    step.run(NEW)
    assert step.collection.contents() == sorted(NEW)


def test_partial_insert_keeps_previous_chunks(step):
    # Milvus reports success but stores only 3 of the 4 rows; the dropped one is the
    # only replacement for DOC_B, so retiring DOC_B's old chunk would leave it empty.
    step.collection.drop_last_row_on_insert = True

    with pytest.raises(RuntimeError, match="inserted 3 of 4 rows"):
        step.run(NEW)

    assert step.collection.contents() == sorted(OLD)


def test_transient_cleanup_failure_is_retried(step):
    step.collection.failing_delete_calls = 1

    step.run(NEW)

    assert step.collection.contents() == sorted(NEW)


def test_issues_cleanup_failure_names_the_issues_to_re_ingest(step, capsys):
    if step.name != "issues":
        pytest.skip("the code pipeline crawls every file again on the next run")
    step.collection.fail_delete = True

    with pytest.raises(RuntimeError, match="delete rejected"):
        step.run(NEW)

    output = capsys.readouterr().out
    assert "after 3 attempts" in output
    assert f"high enough to include them): {[DOC_A, DOC_B]}" in output


def test_insert_with_err_count_keeps_previous_chunks_and_reports_it(step):
    # Milvus returns a key for every row but still reports errors.
    step.collection.err_count_on_insert = 1

    with pytest.raises(RuntimeError, match=r"inserted 4 of 4 rows \(err_count=1\)"):
        step.run(NEW)

    assert step.collection.contents() == sorted(OLD)


def test_flush_failure_is_reported_as_a_flush_failure(step, capsys):
    step.collection.fail_flush_call = 1

    with pytest.raises(RuntimeError, match="flush rejected"):
        step.run(NEW)

    output = capsys.readouterr().out
    assert "Failure occurred during flush() after all batches were submitted" in output
    assert "Failed insert batch" not in output
    assert step.collection.contents() == sorted(OLD)


def test_issues_rollback_failure_names_the_issues_to_re_ingest(step, capsys):
    if step.name != "issues":
        pytest.skip("the code pipeline crawls every file again on the next run")
    step.collection.fail_insert_call = 2
    step.collection.fail_delete = True

    with pytest.raises(InsertFailed):
        step.run(MANY_NEW)

    output = capsys.readouterr().out
    assert (
        f"keep duplicate chunks until they are re-ingested (for example with updated_within_hours=0 and a max_issues_per_repo high enough to include them): {[DOC_A, DOC_B]}"
        in output
    )
