"""Exercise the pipeline image modules against pinned Git archive and Milvus fakes."""

from contextlib import closing
import hashlib
from io import BytesIO
import json
from pathlib import Path
import sqlite3
import sys
import tarfile
from unittest.mock import Mock

import pytest
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "docs-agent-mcp/pipelines/utils"))
import code_sync  # noqa: E402
from code_store import CodeStore, LENGTHS, records  # noqa: E402
from code_utils import eligible, chunk_code_file  # noqa: E402

REPO = "kubeflow/docs-agent"
COMMIT = "a" * 40


def archive(files):
    data = BytesIO()
    with tarfile.open(fileobj=data, mode="w:gz") as tar:
        for path, body in files.items():
            member = tarfile.TarInfo(f"repo-{COMMIT}/{path}")
            member.size = len(body)
            tar.addfile(member, BytesIO(body))
    data.seek(0)
    return closing(Mock(raw=data, status_code=200))


class Client:
    def __init__(self):
        self.rows = {}
        self.counter = 0
        self.bad_read = False

    def describe_collection(self, name):
        fields = [{"name": name, "params": {"max_length": size}} for name, size in LENGTHS.items()]
        fields.extend(
            [
                {"name": "id", "is_primary": True},
                {"name": "vector", "params": {"dim": 768}},
                {"name": "chunk_index"},
                {"name": "last_updated"},
            ]
        )
        return {"collection_id": 1, "auto_id": True, "fields": fields}

    def has_collection(self, name):
        return True

    def load_collection(self, name):
        pass

    def query_iterator(self, filter, **kwargs):
        repo = json.loads(filter.split(" == ")[1])
        rows = [r for r in self.rows.values() if r["repo_name"] == repo]
        cursor = Mock()
        cursor.next.side_effect = [rows, []]
        return cursor

    def insert(self, data, **kwargs):
        ids = []
        for row in data:
            self.counter += 1
            self.rows[self.counter] = dict(row, id=self.counter)
            ids.append(self.counter)
        return {"ids": ids}

    def get(self, ids, **kwargs):
        if self.bad_read:
            return []
        return [self.rows[i] for i in ids]

    def delete(self, ids, **kwargs):
        for i in ids:
            del self.rows[i]


@pytest.fixture
def db():
    with closing(sqlite3.connect(":memory:")) as db:
        yield db


@pytest.fixture
def store():
    return CodeStore(Client(), Mock(side_effect=lambda texts: [[0.1] * 768 for _ in texts]))


@pytest.fixture
def source(monkeypatch):
    files = {"core/run.py": b"def run():\n    return True\n", "example.yaml": b"kind: Pod\nmetadata: {name: demo}\n"}
    config = code_sync.repositories("code")[REPO]

    def github_get(session, url, **kwargs):
        assert url.startswith(f"https://api.github.com/repos/{REPO}")
        if url.endswith(REPO):
            data = dict(id=config["id"], full_name=REPO, private=False, default_branch=config["branch"])
        elif url.endswith("/branches/" + config["branch"]):
            data = dict(name=config["branch"], commit=dict(sha=COMMIT))
        else:
            assert url.endswith("/git/trees/" + COMMIT)
            assert kwargs["params"] == {"recursive": "1"}
            rows = []
            for path, body in files.items():
                sha = hashlib.sha1(f"blob {len(body)}\0".encode() + body, usedforsecurity=False).hexdigest()
                rows.append(dict(path=path, sha=sha, size=len(body), type="blob", mode="100644"))
            data = dict(tree=rows, truncated=False)
        response = Mock()
        response.json.return_value = data
        return response

    def fetch(url, **kwargs):
        assert url == f"https://codeload.github.com/{REPO}/tar.gz/{COMMIT}"
        assert "headers" not in kwargs and kwargs["allow_redirects"] is False
        return archive(files)

    monkeypatch.setenv("Github_Pat", "fixture")
    monkeypatch.setattr(code_sync, "github_get", github_get)
    monkeypatch.setattr(requests, "get", Mock(side_effect=fetch))
    return files


def test_pinned_sync_skip_replay_rename_and_removal(source, db, store):
    source["agents/SKILL.md"] = b"not indexed"
    source["private.yaml"] = b"apiVersion: v1\nkind: Secret\ndata: {}\n"
    report = code_sync.sync_code(REPO, store, db)
    assert report["indexed_files"] == 2 and report["sensitive"] == 1 and report["excluded"] == 1
    rows = store.client.rows
    assert all(len(row) == 14 for row in rows.values())
    assert rows[1]["citation_url"] == f"https://github.com/{REPO}/blob/{COMMIT}/core/run.py#L1-L2"
    assert rows[2]["resource_kind"] == "Pod"
    assert code_sync.sync_code(REPO, store, db)["changed"] == 0
    assert store.embed.call_count == 2
    assert requests.get.call_count == 1
    source["new dir/run.py"] = source.pop("core/run.py")
    del source["example.yaml"]
    rows[101] = dict(rows[1], id=101, repo_name="kubeflow/sdk")
    code_sync.sync_code(REPO, store, db)
    assert set(rows) == {3, 101}
    assert "/new%20dir/run.py#L1-L2" in rows[3]["citation_url"]


def test_verification_failure_keeps_previous_version_and_repairs_duplicates(source, db, store):
    code_sync.sync_code(REPO, store, db)
    source["example.yaml"] = b"kind: Service"
    store.client.bad_read = True
    with pytest.raises(RuntimeError, match="verification"):
        code_sync.sync_code(REPO, store, db)
    assert store.client.rows[2]["resource_kind"] == "Pod"
    store.client.bad_read = False
    report = code_sync.sync_code(REPO, store, db)
    assert report["retired_chunks"] == 2
    assert set(store.client.rows) == {1, 4}
    assert store.client.rows[4]["resource_kind"] == "Service"
    # Deleting a row externally invalidates the journal match.
    del store.client.rows[1]
    assert code_sync.sync_code(REPO, store, db)["changed"] == 1


def test_failed_archive_does_not_prune_deleted_files(source, db, store, monkeypatch):
    code_sync.sync_code(REPO, store, db)
    source.clear()
    source["new.go"] = b"package main"
    monkeypatch.setattr(requests, "get", lambda *a, **kw: archive({}))
    with pytest.raises(RuntimeError, match="omitted"):
        code_sync.sync_code(REPO, store, db)
    assert set(store.client.rows) == {1, 2}


def test_truncated_tree_fails_closed(source, db, store, monkeypatch):
    original = code_sync.github_get

    def get(*args, **kwargs):
        response = original(*args, **kwargs)
        if "tree" in response.json():
            response.json()["truncated"] = True
        return response

    monkeypatch.setattr(code_sync, "github_get", get)
    with pytest.raises(RuntimeError, match="Incomplete code inventory"):
        code_sync.sync_code(REPO, store, db)
    requests.get.assert_not_called()


def test_unknown_repository_never_contacts_source(monkeypatch, db, store):
    getter = Mock()
    monkeypatch.setattr(code_sync, "github_get", getter)
    with pytest.raises(ValueError, match="Unknown"):
        code_sync.sync_code("unknown/unknown", store, db)
    getter.assert_not_called()


def test_single_input_413_rechunks_with_coverage(source, db, store):
    source.clear()
    source["hello.go"] = b"x" * 1100

    def embed(texts):
        if any(len(s) > 200 for s in texts):
            error = requests.Response()
            error.status_code = 413
            raise requests.HTTPError(response=error)
        return [[0.0] * 768 for _ in texts]

    store.embed.side_effect = embed
    code_sync.sync_code(REPO, store, db)
    rows = list(store.client.rows.values())
    assert len(rows) > 5
    assert all(len(r["content_text"]) <= 200 for r in rows)
    assert sum(len(r["content_text"]) for r in rows) >= 1100


@pytest.mark.parametrize(
    "path",
    [
        "AGENTS.md",
        ".agents/skills/a/run.py",
        "OWNERS.yaml",
        "dist/bundle.js",
        "vendor/lib.go",
        "keys.pem",
        "bin/pic.png",
        ".github/ISSUE_TEMPLATE/a.yml",
    ],
)
def test_excluded_paths(path):
    assert not eligible(path)


def test_multibyte_and_structured_boundaries():
    source = "package code\nfunc Foo() {\n" + "🐍" * 1200 + "\n}\nfunc (x X) Bar() {}\n"
    chunks = list(records(REPO, "module.go", COMMIT, source, 600))
    assert all(len(r["content_text"].encode()) <= 2000 for r in chunks)
    assert chunks[-1]["resource_name"] == "Bar" and chunks[-1]["citation_url"].endswith("#L5-L5")
    assert chunks[1]["resource_name"] == "Foo"
    assert chunk_code_file("export class Pane {}", "pane.tsx")[0]["resource_name"] == "Pane"
    assert (
        chunk_code_file("kind: CustomResourceDefinition", "resource.yml")[0]["resource_kind"]
        == "CustomResourceDefinition"
    )


def test_notebook_indexes_only_code_sources():
    source = json.dumps({"cells": [{"cell_type": "code", "source": ["a = 1"], "outputs": ["hidden"]}]})
    (row,) = list(records(REPO, "abc.ipynb", COMMIT, source, 600))
    assert row["content_text"] == "a = 1" and row["citation_url"].endswith("abc.ipynb")


def test_secret_scan_handles_blank_lines_without_crossing_them():
    blank = "\n" * 100_000
    assert code_sync.SENSITIVE.search(blank) is None
    found = code_sync.SENSITIVE.search(blank + "  \tkind: 'Secret'\n")
    assert found and found.start() == len(blank)


def test_lfs_and_invalid_notebooks_do_not_block_other_files(source, db, store):
    source["example.ipynb"] = (
        b"version https://git-lfs.github.com/spec/v1\r\noid sha256:" + b"1" * 64 + b"\nsize 4123\n"
    )
    source["broken.ipynb"] = b"{"
    result = code_sync.sync_code(REPO, store, db)
    assert result["lfs_pointers"] == 1
    assert result["indexed_files"] == 2
    assert set(store.inventory(REPO)) == {"core/run.py", "example.yaml"}
    assert code_sync.sync_code(REPO, store, db)["changed"] == 0


@pytest.mark.parametrize(
    "text",
    ["null", "[]", "{}", '{"cells":null}', '{"cells":"oops"}', "{", "version https://git-lfs.github.com/spec/v1\n"],
)
def test_invalid_notebook_has_no_chunks(text):
    assert chunk_code_file(text, "demo.ipynb") == []


def test_notebook_skips_invalid_cells_and_preserves_valid_code():
    notebook = {
        "cells": [
            None,
            {"cell_type": "code"},
            {"cell_type": "code", "source": ["bad", 3]},
            {"cell_type": "markdown", "source": "skip"},
            {"cell_type": "code", "source": "x = 2", "outputs": ["hidden"]},
            {"cell_type": "code", "source": ["y = ", "3"]},
        ]
    }
    rows = chunk_code_file(json.dumps(notebook), "demo.ipynb")
    assert [r["content"] for r in rows] == ["x = 2", "y = 3"]
