"""Repo-scoped code sync. Pin Git once, journal verified rows, prune only after a complete inventory."""

from collections import Counter
import hashlib
import json
import os
import re
import tarfile
import tempfile
from urllib.parse import quote

import requests

from code_store import records
from code_utils import SENSITIVE, eligible
from github_budget import github_get
from repo_catalog import repositories


MAX_BYTES = 1_000_000


def inventory(repo, config, counts):
    url = f"https://api.github.com/repos/{repo}"
    with requests.Session() as session:
        session.headers["Authorization"] = f"Bearer {os.environ['Github_Pat']}"
        metadata = github_get(session, url).json()
        if metadata["private"] or metadata["id"] != config["id"] or metadata["full_name"] != repo:
            raise RuntimeError("Unexpected code repository identity")
        if not config["pin"] and metadata["default_branch"] != config["branch"]:
            raise RuntimeError("Default branch changed. Review the repository catalog.")
        head = github_get(session, f"{url}/branches/{quote(config['branch'], safe='')}").json()
        commit = head["commit"]["sha"]
        if head["name"] != config["branch"] or not re.fullmatch("[0-9a-f]{40}", commit):
            raise RuntimeError("Invalid GitHub branch response")
        tree = github_get(session, f"{url}/git/trees/{commit}", params={"recursive": "1"}).json()
    if tree["truncated"] or not tree["tree"]:
        raise RuntimeError("Incomplete code inventory")
    files = {}
    for item in tree["tree"]:
        if item["type"] == "tree":
            continue
        path = item["path"]
        counts["paths"] += 1
        if item["mode"] not in {"100644", "100755"} or not eligible(path):
            counts["excluded"] += 1
        elif item["size"] > MAX_BYTES:
            counts["oversized"] += 1
        elif path in files:
            raise RuntimeError("Duplicate Git path")
        else:
            files[path] = item["sha"]
    return commit, files


def read_changes(repo, commit, changed):
    """Finish the archive before embedding so slow model calls cannot stall a live socket."""
    if not changed:
        return
    with tempfile.TemporaryFile() as spool:
        entries = []
        for path, body in _stream_changes(repo, commit, changed):
            entries.append((path, len(body)))
            spool.write(body)
        spool.seek(0)
        for path, size in entries:
            yield path, spool.read(size)


def _stream_changes(repo, commit, changed):
    """One public archive, no credentials. Never extract filenames or follow symlinks."""
    pending = set(changed)
    url = f"https://codeload.github.com/{repo}/tar.gz/{commit}"
    with requests.get(url, timeout=(10, 120), stream=True, allow_redirects=False) as response:
        if response.status_code != 200:
            raise RuntimeError(f"Code archive returned {response.status_code}")
        with tarfile.open(fileobj=response.raw, mode="r|gz") as archive:
            for member in archive:
                path = member.name.partition("/")[2]
                if path not in pending:
                    continue
                if not member.isfile() or member.size > MAX_BYTES:
                    raise RuntimeError("Unexpected Git archive member")
                body = archive.extractfile(member).read()
                # Git's object identifier includes the blob type and length.
                sha = hashlib.sha1(f"blob {len(body)}\0".encode() + body, usedforsecurity=False).hexdigest()
                if sha != changed[path]:
                    raise RuntimeError("Archived code differs from the pinned tree")
                pending.remove(path)
                yield path, body
    if pending:
        raise RuntimeError(f"Code archive omitted {len(pending)} selected files")


def _source(body, counts):
    try:
        text = body.decode("utf-8")
    except UnicodeDecodeError:
        counts["binary"] += 1
        return ""
    if "\0" in text:
        counts["binary"] += 1
        return ""
    if text.partition("\n")[0].rstrip("\r") == "version https://git-lfs.github.com/spec/v1":
        counts["lfs_pointers"] += 1
        return ""
    if SENSITIVE.search(text):
        counts["sensitive"] += 1
        return ""
    if re.search(r"(?im)^// Code generated .*DO NOT EDIT\.", text[:2000]):
        counts["generated"] += 1
        return ""
    return text


def _write_file(repo, path, commit, text, store):
    if not text.strip():
        return set()
    size = 600
    while True:
        try:
            rows = list(records(repo, path, commit, text, size))
            return store.insert_verified(rows)
        except requests.HTTPError as exc:
            if exc.response is None or exc.response.status_code != 413 or size <= 64:
                raise
            # A single input can exceed the token limit even after reducing batch size.
            # Generate fresh spans so retrieval and the embedding cover identical text.
            size //= 2


def sync_code(repo, store, db):
    config = repositories("code").get(repo)
    if not config:
        raise ValueError("Unknown or disabled code repository")
    counts = Counter(changed=0)
    commit, files = inventory(repo, config, counts)
    if not files:
        raise RuntimeError("Refusing to prune from an empty code inventory")
    scope = f"{store.identity}:{config['id']}:{repo}"
    db.executescript("""
        CREATE TABLE IF NOT EXISTS files(scope TEXT, path TEXT, blob TEXT, ids TEXT, PRIMARY KEY(scope, path));
        CREATE TABLE IF NOT EXISTS heads(scope TEXT PRIMARY KEY, revision TEXT);
    """)
    previous = store.inventory(repo)
    expected = {}
    for path, blob, saved in db.execute("SELECT path, blob, ids FROM files WHERE scope=?", (scope,)):
        ids = set(json.loads(saved))
        if files.get(path) == blob and ids <= previous.get(path, set()):
            expected[path] = ids
    counts["unchanged"] = len(expected)
    changed = {path: sha for path, sha in files.items() if path not in expected}
    for path, body in read_changes(repo, commit, changed):
        ids = _write_file(repo, path, commit, _source(body, counts), store)
        counts["changed"] += 1
        expected[path] = ids
        with db:
            db.execute(
                "INSERT OR REPLACE INTO files VALUES (?,?,?,?)", (scope, path, files[path], json.dumps(sorted(ids)))
            )

    if expected.keys() != files.keys():
        raise RuntimeError("Not all code paths were processed")
    # Auto-generated IDs let us distinguish prior rows and interrupted writes from
    # the verified replacement, even after a crash between insert and journal save.
    expected = {path: ids for path, ids in expected.items() if ids}
    current = store.inventory(repo)
    if not expected or any(not ids <= current.get(path, set()) for path, ids in expected.items()):
        raise RuntimeError("Code inventory verification failed, prior rows retained")
    stale = {i for path, ids in current.items() for i in ids - expected.get(path, set())}
    store.remove(stale)
    if store.inventory(repo) != expected:
        raise RuntimeError("Code reconciliation failed")
    # Retire rows under catalog-confirmed old names only once the canonical copy is verified.
    for alias in config["aliases"]:
        store.remove({i for ids in store.inventory(alias).values() for i in ids})
        if store.inventory(alias):
            raise RuntimeError("Renamed code repository reconciliation failed")
    with db:
        missing = [
            (scope, path)
            for (path,) in db.execute("SELECT path FROM files WHERE scope=?", (scope,))
            if path not in files
        ]
        db.executemany("DELETE FROM files WHERE scope=? AND path=?", missing)
        db.execute("INSERT OR REPLACE INTO heads VALUES (?,?)", (scope, commit))
    return {"repo": repo, "commit": commit, "indexed_files": len(expected), "retired_chunks": len(stale), **counts}
