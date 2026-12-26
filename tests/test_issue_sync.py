"""Exercise the modules shipped in the actual pipeline image, with no network access."""

from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import Mock
import sys
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "docs-agent-mcp/pipelines/utils"))
from issue_source import GitHub
from issue_sync import Journal, chunks, digest, sync
from issue_store import IssueStore

NOW = datetime(2026, 1, 2, 12, 0, 30, tzinfo=timezone.utc)


def issue(i=1):
    return dict(
        id=i,
        number=i,
        updated_at="2026-01-02T11:59:31Z",
        title="Training",
        comments=0,
        body="body",
        labels=[{"name": "good first issue"}],
        state="open",
    )


def source():
    s = GitHub.__new__(GitHub)
    s.repo = "kubeflow/trainer"
    s.repo_id = 95700338
    return s


def test_paginate_beyond_cap_skip_pr_and_future_keep_full_precision():
    s = source()
    s.get = Mock(
        side_effect=[
            [issue(i) for i in range(100)],
            [issue(i) for i in range(100, 200)],
            [issue(200), dict(issue(201), pull_request={}), dict(issue(202), updated_at="2026-01-02T12:00:01Z")],
        ]
    )
    rows = list(s.issues("2026-01-01T11:58:17Z", "2026-01-02T12:00:00Z"))
    assert len(rows) == 201
    assert s.get.call_args.kwargs["since"] == "2026-01-01T11:58:17Z"
    assert s.get.call_args.kwargs["page"] == 3


def test_partial_thread_does_not_reach_store():
    s = source()
    s.get = Mock(return_value=[{"id": 9}])
    with pytest.raises(RuntimeError, match="Incomplete"):
        s.comments(dict(issue(), comments=2))


def test_restart_after_failure_and_moving_inventory(tmp_path):
    j = Journal(tmp_path / "sync.db")
    store = Mock()
    store.name = "threads"
    store.issue_ids.return_value = set()
    store.inventory.return_value = {"chunk": "value"}
    s = source()
    s.issues = Mock(return_value=[issue(1), issue(2)])
    store.replace.side_effect = [digest(store.inventory.return_value), RuntimeError("partial")]
    with pytest.raises(RuntimeError, match="partial"):
        sync(s, store, j, NOW, 24)
    assert j.checkpoint("threads:95700338") is None
    store.replace.side_effect = None
    store.replace.return_value = digest(store.inventory.return_value)
    assert sync(s, store, j, NOW, 24)["verified"] == 1
    assert store.replace.call_count == 3
    s.issues.side_effect = [[issue(3)], []]
    with pytest.raises(RuntimeError, match="incomplete"):
        sync(s, store, j, NOW + timedelta(days=6), 24)
    assert s.issues.call_args.args[0] == "2026-01-01T12:00:00Z"
    assert j.checkpoint("threads:95700338") == "2026-01-02T12:00:00Z"
    j.db.close()


class FakeMilvus:
    def __init__(self):
        self.rows = {}
        self.fail = False

    def has_collection(self, *a):
        return True

    def load_collection(self, *a):
        pass

    def describe_collection(self, *a):
        return {"collection_id": 7}

    def query_iterator(self, **kwargs):
        cursor = Mock()
        cursor.next.side_effect = [list(self.rows.values()), []]
        return cursor

    def get(self, ids, **kwargs):
        return [self.rows[i] for i in ids]

    def delete(self, ids, **kwargs):
        for i in ids:
            del self.rows[i]

    def upsert(self, data, **kwargs):
        if not self.fail:
            self.rows.update({r["id"]: r for r in data})


def test_verified_replace_reuses_embeddings_then_retires_obsolete_chunks():
    db = FakeMilvus()
    embed = Mock(side_effect=lambda texts: [[1] for _ in texts])
    store = IssueStore(db, embed)
    row = issue()
    comment = dict(id=99, body="🧪" * 1220, updated_at=row["updated_at"])
    rows = list(chunks("kubeflow/trainer", row, [comment]))
    assert len(rows) > 3 and rows[-1]["citation_url"].endswith("#issuecomment-99")
    assert all(len(r["content_text"].encode()) < 4096 for r in rows)
    store.replace(1, rows)
    row["state"] = "closed"
    row["labels"] = [{"name": "kind/bug"}]
    store.replace(1, list(chunks("kubeflow/trainer", row, [comment])))
    embed.assert_called_once()
    assert all(r["issue_state"] == "closed" for r in db.rows.values())
    original = set(db.rows)
    row["body"] = "edited"
    replacement = list(chunks("kubeflow/trainer", row, []))
    db.fail = True
    with pytest.raises(RuntimeError, match="old chunks retained"):
        store.replace(1, replacement)
    assert set(db.rows) == original
    db.fail = False
    store.replace(1, replacement)
    assert list(db.rows) == [replacement[0]["id"]]


def test_unchanged_source_repairs_milvus_drift_without_refetching_healthy_rows():
    s = source()
    s.issues = Mock(return_value=[issue()])
    s.comments = Mock(return_value=[])
    j = Journal(":memory:")
    db = FakeMilvus()
    embed = Mock(side_effect=lambda texts: [[1] for _ in texts])
    store = IssueStore(db, embed)
    assert sync(s, store, j, NOW, 24)["verified"] == 1
    assert sync(s, store, j, NOW + timedelta(hours=6), 24)["verified"] == 0
    s.comments.assert_called_once()
    embed.assert_called_once()
    db.rows.clear()
    assert sync(s, store, j, NOW + timedelta(hours=12), 24)["verified"] == 1
    assert len(db.rows) == 1 and embed.call_count == 2
    j.db.close()


def test_full_inventory_detects_missing_issue_even_after_journal_loss():
    s = source()
    s.issues = Mock(return_value=[issue()])
    db = FakeMilvus()
    store = IssueStore(db, lambda texts: [[1] for _ in texts])
    j = Journal(":memory:")
    sync(s, store, j, NOW, 24)
    checkpoint = j.checkpoint("threads:7:95700338")
    s.issues.return_value = []
    for days, overlap in [(1, 0), (8, 24)]:
        with pytest.raises(RuntimeError, match="missing from repository"):
            sync(s, store, j, NOW + timedelta(days=days), overlap)
        assert j.checkpoint("threads:7:95700338") == checkpoint
    j.db.close()
    recovered = Journal(":memory:")
    with pytest.raises(RuntimeError, match="missing from repository"):
        sync(s, store, recovered, NOW + timedelta(days=9), 24)
    assert recovered.checkpoint("threads:7:95700338") is None
    assert len(db.rows) == 1
    recovered.db.close()


def test_same_timestamp_changed_label_invalidates_window():
    s = source()
    s.issues = Mock(side_effect=[[issue()], [dict(issue(), labels=[])]])
    store = IssueStore(FakeMilvus(), lambda texts: [[1] for _ in texts])
    j = Journal(":memory:")
    with pytest.raises(RuntimeError, match="Inventory moved"):
        sync(s, store, j, NOW, 24)
    assert j.checkpoint("threads:7:95700338") is None
    j.db.close()


def test_forced_refresh_repairs_same_count_comment_edit():
    s = source()
    row = dict(issue(), comments=1)
    s.issues = Mock(return_value=[row])
    s.comments = Mock(side_effect=[[dict(id=2, body=body, updated_at=row["updated_at"])] for body in ("old", "new")])
    j = Journal(":memory:")
    db = FakeMilvus()
    store = IssueStore(db, lambda texts: [[1] for _ in texts])
    sync(s, store, j, NOW, 24)
    sync(s, store, j, NOW + timedelta(hours=6), 0)
    body = [v["content_text"] for v in db.rows.values() if v["comment_id"] == 2]
    assert len(body) == 1 and body[0].endswith("new")
    j.db.close()


@pytest.mark.parametrize(("length", "count"), [(0, 1), (400, 1), (401, 1), (440, 1), (441, 2), (840, 2)])
def test_overlap_does_not_make_tail_only_chunk(length, count):
    records = list(chunks("kubeflow/trainer", dict(issue(), body="x" * length), []))
    assert len(records) == count


def test_timestamp_window_replays_boundary_without_losing_ties(monkeypatch):
    monkeypatch.setattr("issue_source.WINDOW_PAGES", 1)
    s = source()
    rows = [dict(issue(i), updated_at="2026-01-02T11:59:29Z") for i in range(99)] + [issue(99)]
    s.get = Mock(side_effect=[rows, [issue(99), issue(100)]])
    assert [r["id"] for r in s.issues(None, "2026-01-02T12:00:00Z")] == list(range(101))
    assert s.get.call_args.kwargs["page"] == 1
    assert s.get.call_args.kwargs["since"] == "2026-01-02T11:59:28Z"


def test_retry_partial_thread_checks_source_again():
    s = source()
    row = dict(issue(), comments=2)
    s.get = Mock(side_effect=[[{"id": 1}], [{"id": 1}, {"id": 2}], row])
    assert len(s.comments(row)) == 2


def test_oversized_embedding_batch_splits_in_order(monkeypatch):
    from utils import embed_texts

    oversized = Mock(status_code=413)
    responses = [oversized]
    for value in [1, 2]:
        r = Mock(status_code=200)
        r.json.return_value = [[value]]
        responses.append(r)
    monkeypatch.setattr("requests.post", Mock(side_effect=responses))
    assert embed_texts(["a", "b"], "https://example.test/embed", batch_size=2) == [[1], [2]]


def test_mixed_page_keeps_older_rows_after_future_entry():
    s = source()
    s.get = Mock(return_value=[dict(issue(2), updated_at="2026-01-03T00:00:00Z"), issue(1)])
    assert list(s.issues(None, "2026-01-02T12:00:00Z")) == [issue(1)]
