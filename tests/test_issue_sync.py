"""Exercise the modules shipped in the actual pipeline image, with no network access."""

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from unittest.mock import Mock
import sys
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "docs-agent-mcp/pipelines/utils"))
from issue_source import GitHub, IncompleteThread
from issue_sync import Journal, chunks, digest, sync
from issue_store import INT_FIELDS, TEXT_FIELDS, IssueStore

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


def test_changed_thread_does_not_reach_store():
    s = source()
    s.get = Mock(side_effect=[[{"id": 9}], [{"id": 9}], dict(issue(), comments=3)])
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
        fields = [
            {"name": name} for name in (*INT_FIELDS, *TEXT_FIELDS, "issue_labels", "content_text", "sparse_vector")
        ]
        fields.extend([{"name": "id", "is_primary": True}, {"name": "vector", "params": {"dim": 768}}])
        return {"collection_id": 7, "fields": fields}

    def list_indexes(self, *a):
        return ["vector", "sparse_vector", "issue_id"]

    def query_iterator(self, **kwargs):
        cursor = Mock()
        field, value = kwargs["filter"].split(" == ")
        cursor.next.side_effect = [[row for row in self.rows.values() if row[field] == json.loads(value)], []]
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


def test_missing_issue_retained_and_recovered_after_restart(tmp_path):
    s = source()
    s.issues = Mock(return_value=[issue()])
    db = FakeMilvus()
    store = IssueStore(db, lambda texts: [[1] for _ in texts])
    path = tmp_path / "sync.db"
    j = Journal(path)
    scope = f"{store.name}:{s.repo_id}"
    sync(s, store, j, NOW, 24)
    prior = dict(db.rows)
    s.issues.return_value = []
    for days in (1, 8):
        result = sync(s, store, j, NOW + timedelta(days=days), 0)
        assert result["missing_issues"] == 1
        assert j.checkpoint(scope) == result["through"]
        assert db.rows == prior
    assert j.db.execute("SELECT first_missing, last_missing FROM missing_issues").fetchone() == (
        "2026-01-03T12:00:00Z",
        "2026-01-10T12:00:00Z",
    )
    j.db.close()
    j = Journal(path)
    assert j.missing(scope) == {1}
    assert not j.missing("other")
    sync(s, store, j, NOW + timedelta(days=9), 24)
    assert s.issues.call_args.args[0] == "2026-01-09T12:00:00Z"
    assert j.missing(scope) == {1}
    s.issues.return_value = [issue()]
    assert sync(s, store, j, NOW + timedelta(days=10), 24)["missing_issues"] == 0
    j.db.close()


def test_lost_journal_recovers_missing_ids_from_milvus_only_after_matching_scans():
    s = source()
    store = IssueStore(FakeMilvus(), lambda texts: [[1] for _ in texts])
    store.replace(1, list(chunks(s.repo, issue(), [])))
    j = Journal(":memory:")
    scope = f"{store.name}:{s.repo_id}"
    s.issues = Mock(side_effect=[[], [issue()], [], []])
    with pytest.raises(RuntimeError, match="Inventory moved"):
        sync(s, store, j, NOW, 24)
    assert j.missing(scope) == set() and j.checkpoint(scope) is None
    result = sync(s, store, j, NOW, 24)
    assert j.missing(scope) == {1} and j.checkpoint(scope) == result["through"]
    assert store.inventory(1)
    j.db.close()


def test_failed_manual_run_does_not_expand_or_block_scheduled_window():
    s = source()
    store = IssueStore(FakeMilvus(), lambda texts: [[1] for _ in texts])
    j = Journal(":memory:")
    scope = f"{store.name}:{s.repo_id}"
    s.issues = Mock(return_value=[issue()])
    sync(s, store, j, NOW, 24)
    s.issues.return_value = [issue(), issue(2)]
    s.comments = Mock(side_effect=[[], IncompleteThread()])
    with pytest.raises(RuntimeError, match="Checkpoint retained"):
        sync(s, store, j, NOW + timedelta(days=3), 0)
    assert j.pending(scope) == {2: "incomplete_comments"}
    s.issues.return_value = []
    result = sync(s, store, j, NOW + timedelta(days=4), 24)
    assert s.issues.call_args.args[0] == "2026-01-01T12:00:00Z"
    assert j.checkpoint(scope) == result["through"]
    assert j.pending(scope) and j.audited_items(scope, result["through"])
    s.issues.return_value = [issue()]
    sync(s, store, j, NOW + timedelta(days=5), 0)
    assert j.missing(scope) == {2}
    assert not j.pending(scope)
    j.db.close()


def test_issue_updated_past_cutoff_is_not_missing():
    s = source()
    store = IssueStore(FakeMilvus(), lambda texts: [[1] for _ in texts])
    store.replace(1, list(chunks(s.repo, issue(), [])))
    j = Journal(":memory:")
    s.get = Mock(return_value=[dict(issue(), updated_at="2026-01-02T12:00:30Z")])
    assert sync(s, store, j, NOW, 0)["missing_issues"] == 0
    j.db.close()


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


def test_partial_comments_isolate_gap_and_resume_after_restart(tmp_path):
    """An incomplete issue must neither erase its last good rows nor block later issues."""
    s = source()
    db = FakeMilvus()
    store = IssueStore(db, lambda texts: [[1] for _ in texts])
    dbpath = tmp_path / "issues.sqlite"
    j = Journal(dbpath)
    scope = f"{store.name}:{s.repo_id}"
    thread = dict(issue(), comments=2)
    comments = [dict(id=i, body=f"comment {i}", updated_at=thread["updated_at"]) for i in (8, 9)]
    s.issues = Mock(return_value=[thread])
    s.get = Mock(side_effect=[comments, thread])
    sync(s, store, j, NOW, 24)
    previous = dict(db.rows)
    last = j.checkpoint(scope)
    thread["body"] = "edited"
    s.issues.return_value = [thread, issue(2)]
    s.get.side_effect = [comments[:1], comments[:1], thread]
    result = sync(s, store, j, NOW + timedelta(hours=6), 24)
    assert result["comment_mismatches"] == 1
    assert all(db.rows[k] == r for k, r in previous.items() if r["comment_id"] == 9)
    assert any("edited" in r["content_text"] for r in db.rows.values())
    assert not any(
        r["issue_id"] == 1 and r["comment_id"] == 0 and "body" in r["content_text"] for r in db.rows.values()
    )
    assert any(r["issue_id"] == 2 for r in db.rows.values())
    assert j.checkpoint(scope) > last
    j.db.close()
    j = Journal(dbpath)
    assert j.pending(scope) == {}
    assert j.comment_retries(scope) == {1: 1}
    s.issues.return_value = []
    s.get.side_effect = [thread, comments, thread]
    assert sync(s, store, j, NOW + timedelta(hours=12), 24)["verified"] == 1
    assert j.mismatch_count(scope) == 0
    assert j.pending(scope) == {}
    assert j.checkpoint(scope) > last
    assert any("edited" in r["content_text"] for r in db.rows.values())
    j.db.close()


def test_checkpoint_age_never_forces_full_scan_but_manual_scan_repairs_comments():
    s = source()
    db = FakeMilvus()
    store = IssueStore(db, lambda texts: [[1] for _ in texts])
    j = Journal(":memory:")
    row = dict(issue(), comments=1)
    s.issues = Mock(return_value=[row])
    s.comments = Mock(side_effect=[[dict(id=5, body=body, updated_at=row["updated_at"])] for body in ("old", "new")])
    sync(s, store, j, NOW, 24)
    for days in (7, 30, 365):
        sync(s, store, j, NOW + timedelta(days=days), 24)
        assert s.issues.call_args.args[0] is not None
        assert s.comments.call_count == 1
    sync(s, store, j, NOW + timedelta(days=366), 0)
    assert s.issues.call_args.args[0] is None
    assert s.comments.call_count == 2
    assert [r["content_text"].split("\n", 1)[1] for r in db.rows.values() if r["comment_id"]] == ["new"]
    j.db.close()


def test_forced_audit_resumes_after_quota_but_partial_thread_never_advances(tmp_path):
    from github_budget import BudgetDeferred

    s = source()
    store = IssueStore(FakeMilvus(), lambda texts: [[1] for _ in texts])
    path = tmp_path / "progress.db"
    j = Journal(path)
    scope = f"{store.name}:{s.repo_id}"
    s.issues = Mock(return_value=[issue(1), issue(2)])
    s.comments = Mock(side_effect=[[], BudgetDeferred("retry later")])
    with pytest.raises(BudgetDeferred):
        sync(s, store, j, NOW, 0)
    j.db.close()
    j = Journal(path)
    s.comments.side_effect = [IncompleteThread()]
    with pytest.raises(RuntimeError, match="1 unresolved"):
        sync(s, store, j, NOW + timedelta(hours=6), 0)
    assert s.comments.call_args.args[0]["id"] == 2
    assert j.checkpoint(scope) is None
    s.comments.side_effect = [[], []]
    sync(s, store, j, NOW + timedelta(days=8), 24)
    assert s.comments.call_count == 5  # expired checks were refreshed
    assert not j.pending(scope)
    j.db.close()


def test_single_413_regenerates_overlapping_chunks_without_losing_unicode(monkeypatch):
    from requests import Response
    from utils import embed_texts

    s = source()
    db = FakeMilvus()
    store = IssueStore(db, lambda texts: embed_texts(texts, "https://example.test/embed"))
    j = Journal(":memory:")
    body = "漢字🙂" * 280
    row = dict(issue(), body=body)
    s.issues = Mock(return_value=[row])

    def tei(url, json, **kwargs):
        if any(len(t) > 145 for t in json["inputs"]):
            response = Response()
            response.status_code = 413
            return response
        response = Mock(status_code=200)
        response.json.return_value = [[0.5] for _ in json["inputs"]]
        return response

    monkeypatch.setattr("requests.post", tei)
    sync(s, store, j, NOW, 24)
    expected = list(chunks(s.repo, row, [], width=110))
    assert set(db.rows) == {r["id"] for r in expected}
    texts = [r["content_text"].split("\n", 1)[1] for r in expected]
    assert texts[0] + "".join(t[27:] for t in texts[1:]) == body
    assert all(x["citation_url"].endswith("/issues/1") for x in db.rows.values())
    j.db.close()


def test_unsplittable_413_does_not_leave_a_partial_write():
    from requests import HTTPError, Response

    s = source()
    j = Journal(":memory:")
    db = FakeMilvus()
    store = IssueStore(db, lambda texts: [[1] for _ in texts])
    s.issues = Mock(return_value=[issue()])
    sync(s, store, j, NOW, 24)
    before = dict(db.rows)
    s.issues.return_value = [dict(issue(), body="A" * 29000 + "B"), issue(2)]

    def embed(texts):
        if any(t.endswith("B") for t in texts):
            response = Response()
            response.status_code = 413
            raise HTTPError(response=response)
        return [[1] for _ in texts]

    store.embed = embed
    with pytest.raises(RuntimeError, match="1 oversized"):
        sync(s, store, j, NOW + timedelta(hours=6), 24)
    assert j.pending(f"{store.name}:{s.repo_id}") == {1: "embedding_too_large"}
    assert {k: r for k, r in db.rows.items() if r["issue_id"] == 1} == before
    assert any(r["issue_id"] == 2 for r in db.rows.values())
    j.db.close()


def test_catalog_rejects_unknown_repositories_and_changed_identity(monkeypatch):
    api = Mock()
    monkeypatch.setattr("issue_source.github_get", api)
    with pytest.raises(ValueError):
        GitHub("untrusted/repo", "")
    api.assert_not_called()
    info = {"id": 1, "private": False, "full_name": "kubeflow/trainer", "has_issues": True}
    api.return_value.json.return_value = info
    with pytest.raises(RuntimeError, match="identity"):
        GitHub("kubeflow/training-operator", "")
    info["id"] = 95700338
    source = GitHub("kubeflow/training-operator", "")
    assert source.repo == "kubeflow/trainer"
    source.session.close()


def test_incompatible_collection_stops_before_any_issue_write():
    db = FakeMilvus()
    info = db.describe_collection()
    db.describe_collection = Mock(return_value=dict(info, auto_id=True))
    with pytest.raises(RuntimeError, match="schema"):
        IssueStore(db, Mock())
    db.describe_collection.return_value = info
    db.list_indexes = Mock(return_value=["vector"])
    with pytest.raises(RuntimeError, match="indexes"):
        IssueStore(db, Mock())
    assert not db.rows


@pytest.mark.parametrize("expected,received", [(3, 2), (45, 44), (1, 0)])
def test_stable_shortfall_indexes_all_visible_comments_and_bounds_retry(expected, received):
    s = source()
    store = IssueStore(FakeMilvus(), Mock(side_effect=lambda texts: [[1] for _ in texts]))
    journal = Journal(":memory:")
    scope = f"{store.name}:{s.repo_id}"
    thread = dict(issue(123), number=42, comments=expected)
    visible = [dict(id=i + 1, body=f"text {i}", updated_at=thread["updated_at"]) for i in range(received)]
    s.issues = Mock(return_value=[thread])
    s.get = Mock(side_effect=lambda path, **kw: visible if path.endswith("/comments") else thread)
    # A gap written by the old worker must become non-blocking after a verified partial write.
    journal.defer(scope, 123, "incomplete_comments", "2026-01-01T00:00:00Z")
    result = sync(s, store, journal, NOW, 24)
    assert result["comment_mismatches"] == 1
    assert journal.checkpoint(scope) == result["through"]
    assert not journal.pending(scope)
    assert journal.db.execute("SELECT number,expected,received FROM comment_mismatches").fetchone() == (
        42,
        expected,
        received,
    )
    assert {r["comment_id"] for r in store.client.rows.values()} == set(range(received + 1))
    writes = store.embed.call_count
    s.issues.return_value = []
    for i in range(1, 5):
        sync(s, store, journal, NOW + timedelta(hours=6 * i), 24)
    assert journal.mismatch_count(scope) == 1
    assert journal.comment_retries(scope) == {}
    assert s.get.call_count == 3 + 3 * 4
    assert store.embed.call_count == writes
    journal.db.close()


@pytest.mark.parametrize("first,second", [([1], [2]), ([1, 1], [1, 1]), ([1, 2, 3], [1, 2, 3])])
def test_unstable_or_duplicate_pages_still_block_checkpoint(first, second):
    s = source()
    thread = dict(issue(), comments=2)
    s.issues = Mock(return_value=[thread])
    s.get = Mock(side_effect=[[{"id": x} for x in page] for page in (first, second)])
    store = IssueStore(FakeMilvus(), Mock())
    j = Journal(":memory:")
    with pytest.raises(RuntimeError, match="Checkpoint retained"):
        sync(s, store, j, NOW, 24)
    assert j.checkpoint(f"{store.name}:{s.repo_id}") is None
    assert not store.client.rows
    j.db.close()


def test_missing_issue_does_not_consume_comment_retry_slot():
    journal = Journal(":memory:")
    journal.db.execute("INSERT INTO comment_mismatches VALUES ('scope', 1, 42, 3, 2, 'now', 0)")
    journal.advance("scope", "now", audited=True, missing={1}, recovered=set())
    assert journal.comment_retries("scope") == {}
    assert journal.mismatch_count("scope") == 1
    journal.db.close()
