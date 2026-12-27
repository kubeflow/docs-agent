"""A checkpoint represents a verified source window, never a vector write time."""

from datetime import timedelta
import hashlib
import json
import sqlite3
from requests import HTTPError

from github_budget import BudgetDeferred
from issue_source import IncompleteThread, stamp, utc

MAX_COMMENT_RETRIES = 3
RETRIES_PER_RUN = 10


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def chunks(repo, issue, comments, width=440):
    number = int(issue["number"])
    base = f"https://github.com/{repo}/issues/{number}"
    title = issue["title"]
    common = dict(
        repo_name=repo,
        issue_number=number,
        issue_id=issue["id"],
        issue_state=issue["state"],
        issue_labels=sorted(label["name"] for label in issue["labels"]),
        issue_type=(issue.get("type") or {}).get("name") or "",
        title=title,
        updated_at=issue["updated_at"],
        file_unique_id=f"github:{issue['id']}",
        source_type="issue",
    )
    prefix = f"{repo} #{number} {title[: min(120, width // 2)]}\n"
    overlap = min(40, width // 4)
    for order, entry in enumerate([issue, *comments]):
        cid = int(entry["id"]) if order else 0
        body = entry.get("body") or ""
        url = base + (f"#issuecomment-{cid}" if cid else "")
        for index, start in enumerate(range(0, max(1, len(body) - overlap), width - overlap)):
            text = prefix + body[start : start + width]
            yield dict(
                common,
                comment_id=cid,
                comment_order=order,
                comment_updated_at=entry["updated_at"] if cid else "",
                citation_url=url,
                chunk_index=index,
                content_text=text,
                id=f"{issue['id']}:{cid}:{index}:{digest(text)}",
            )


class Journal:
    def __init__(self, path):
        self.db = sqlite3.connect(path, timeout=0)
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS checkpoints(scope TEXT PRIMARY KEY, through TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS revisions(scope TEXT, item INTEGER, fingerprint TEXT,
          PRIMARY KEY(scope,item));
        CREATE TABLE IF NOT EXISTS gaps(scope TEXT, item INTEGER, reason TEXT NOT NULL, attempted_at TEXT NOT NULL,
          PRIMARY KEY(scope,item));
        CREATE TABLE IF NOT EXISTS comment_mismatches(
          scope TEXT, item INTEGER, number INTEGER, expected INTEGER, received INTEGER,
          attempted_at TEXT, retries INTEGER, PRIMARY KEY(scope,item));
        CREATE TABLE IF NOT EXISTS missing_issues(
          scope TEXT, item INTEGER, first_missing TEXT NOT NULL, last_missing TEXT NOT NULL,
          PRIMARY KEY(scope,item));
        CREATE TABLE IF NOT EXISTS audit_progress(scope TEXT, item INTEGER, checked_at TEXT NOT NULL,
          PRIMARY KEY(scope,item));
        """)

    def checkpoint(self, scope):
        row = self.db.execute("SELECT through FROM checkpoints WHERE scope=?", (scope,)).fetchone()
        return row[0] if row else None

    def known_items(self, scope):
        return {row[0] for row in self.db.execute("SELECT item FROM revisions WHERE scope=?", (scope,))}

    def missing(self, scope):
        return {row[0] for row in self.db.execute("SELECT item FROM missing_issues WHERE scope=?", (scope,))}

    def pending(self, scope):
        return dict(self.db.execute("SELECT item, reason FROM gaps WHERE scope=?", (scope,)))

    def defer(self, scope, item, reason, attempted_at):
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO gaps VALUES (?,?,?,?)", (scope, item, reason, attempted_at))

    def audited_items(self, scope, until):
        # Resume an interrupted full pass without downloading already checked comments.
        # Expire stale partial work only. This cutoff never schedules a scan.
        cutoff = stamp(utc(until) - timedelta(days=7))
        rows = self.db.execute("SELECT item FROM audit_progress WHERE scope=? AND checked_at>?", (scope, cutoff))
        return {row[0] for row in rows}

    def matches(self, scope, item, signature, store):
        saved = self.db.execute("SELECT fingerprint FROM revisions WHERE scope=? AND item=?", (scope, item)).fetchone()
        if not saved:
            return False
        previous, _, manifest = saved[0].partition(":")
        # Old journals have no manifest hash. Recheck them before trusting a cache hit.
        return previous == signature and bool(manifest) and digest(store.inventory(item)) == manifest

    def comment_retries(self, scope):
        return dict(
            self.db.execute(
                """SELECT item, number FROM comment_mismatches AS m WHERE scope=? AND retries<?
            AND NOT EXISTS (SELECT 1 FROM missing_issues WHERE scope=m.scope AND item=m.item)
            ORDER BY attempted_at, item LIMIT ?""",
                (scope, MAX_COMMENT_RETRIES, RETRIES_PER_RUN),
            )
        )

    def mismatch_count(self, scope):
        return self.db.execute("SELECT count(*) FROM comment_mismatches WHERE scope=?", (scope,)).fetchone()[0]

    def remember(self, scope, row, signature, manifest, *, until, audit, received):
        item = row["id"]
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO revisions VALUES (?,?,?)", (scope, item, f"{signature}:{manifest}"))
            self.db.execute("DELETE FROM gaps WHERE scope=? AND item=?", (scope, item))
            if received < row["comments"]:
                self.db.execute(
                    """INSERT INTO comment_mismatches VALUES (?,?,?,?,?,?,0)
                    ON CONFLICT(scope,item) DO UPDATE SET number=excluded.number,
                    expected=excluded.expected, received=excluded.received, attempted_at=excluded.attempted_at""",
                    (scope, item, row["number"], row["comments"], received, until),
                )
            else:
                self.db.execute("DELETE FROM comment_mismatches WHERE scope=? AND item=?", (scope, item))
            if audit:
                self.db.execute("INSERT OR REPLACE INTO audit_progress VALUES (?,?,?)", (scope, item, until))

    def attempted_retry(self, scope, item, until):
        with self.db:
            self.db.execute(
                "UPDATE comment_mismatches SET retries=retries+1, attempted_at=? WHERE scope=? AND item=?",
                (until, scope, item),
            )

    def advance(self, scope, through, *, audited, missing, recovered):
        # Only publish absence and recovery after both source passes agree.
        with self.db:
            self.db.executemany(
                """INSERT INTO missing_issues VALUES (?,?,?,?)
                   ON CONFLICT(scope,item) DO UPDATE SET last_missing=excluded.last_missing""",
                ((scope, item, through, through) for item in missing),
            )
            self.db.executemany(
                "DELETE FROM missing_issues WHERE scope=? AND item=?", ((scope, item) for item in recovered)
            )
            self.db.executemany("DELETE FROM gaps WHERE scope=? AND item=?", ((scope, item) for item in missing))
            self.db.execute("INSERT OR REPLACE INTO checkpoints VALUES (?,?)", (scope, through))
            if audited:
                self.db.execute("DELETE FROM audit_progress WHERE scope=?", (scope,))


def revision(row):
    return digest(
        [
            row["number"],
            row["updated_at"],
            row["title"],
            row.get("body"),
            row["comments"],
            row["state"],
            sorted(label["name"] for label in row["labels"]),
            row.get("type"),
        ]
    )


def _replace(store, repo, row, comments):
    # embed_texts already halves batches. A remaining 413 means even one
    # record was too large. Regenerate text and IDs together, never truncate.
    for width in (440, 220, 110, 55):
        try:
            return store.replace(
                row["id"], list(chunks(repo, row, comments, width)), partial=len(comments) < row["comments"]
            )
        except HTTPError as exc:
            if exc.response is None or exc.response.status_code != 413:
                raise
    return None


def sync(source, store, journal, now, overlap_hours):
    scope = f"{store.name}:{source.repo_id}"
    last = journal.checkpoint(scope)
    until = stamp(now - timedelta(seconds=30))
    if last and until <= last:
        raise RuntimeError("Clock has not advanced")
    if overlap_hours < 0:
        raise ValueError("Negative overlap")
    pending = journal.pending(scope)
    # Only bootstrap or an explicit manual run may resume full-scan work.
    audit = not last or not overlap_hours
    audited = journal.audited_items(scope, until) if audit else set()
    prior_missing = journal.missing(scope)
    since = None if audit else stamp(utc(last) - timedelta(hours=overlap_hours))
    # Keep the previous membership until two source scans agree. Never silently
    # prune missing, transferred, private or newly inaccessible issues.
    known = journal.known_items(scope) | store.issue_ids(source.repo) | set(pending) | prior_missing if audit else set()
    # Retry known shortfalls independently, even outside GitHub's since window.
    retries = {} if audit else journal.comment_retries(scope)
    seen = {}
    blocked = {}
    changed = 0
    for row in source.issues(since, until):
        key = row["id"]
        if key in seen:
            raise RuntimeError("Pagination shifted")
        signature = revision(row)
        seen[key] = signature
        retry = retries.pop(key, None)
        if retry is not None:
            journal.attempted_retry(scope, key, until)
        elif (
            key not in prior_missing
            and key not in pending
            and (not audit or key in audited)
            and journal.matches(scope, key, signature, store)
        ):
            continue
        try:
            comments = source.comments(row)
        except IncompleteThread:
            blocked[key] = "incomplete_comments"
            journal.defer(scope, key, blocked[key], until)
            continue
        manifest = _replace(store, source.repo, row, comments)
        if manifest is None:
            blocked[key] = "embedding_too_large"
            journal.defer(scope, key, blocked[key], until)
            continue
        journal.remember(scope, row, signature, manifest, until=until, audit=audit, received=len(comments))
        changed += 1
    missing = known.difference(seen, getattr(source, "after_cutoff", ()))
    recovered = prior_missing.intersection(seen)
    total = len(seen)
    remaining = seen
    for row in source.issues(since, until):
        if remaining.pop(row["id"], None) != revision(row):
            raise RuntimeError("Inventory moved, retry this window")
    if remaining:
        raise RuntimeError("Source window incomplete")
    missing.difference_update(getattr(source, "after_cutoff", ()))
    # A failed manual scan may have left old gaps outside this incremental window.
    # Only failures encountered in the current window can hold its checkpoint.
    if blocked:
        raise RuntimeError(
            f"Checkpoint retained: {len(blocked)} unresolved issues "
            f"({sum(reason == 'incomplete_comments' for reason in blocked.values())} incomplete threads, "
            f"{sum(reason == 'embedding_too_large' for reason in blocked.values())} oversized inputs)"
        )
    for key, number in retries.items():
        journal.attempted_retry(scope, key, until)
        try:
            row = source.get(f"/issues/{number}")
            if row["id"] != key or row["number"] != number or "pull_request" in row or row["updated_at"] > until:
                continue
            comments = source.comments(row)
        except BudgetDeferred:
            break
        except RuntimeError:
            # An unavailable old thread must not block a verified incremental window.
            continue
        manifest = _replace(store, source.repo, row, comments)
        if manifest is not None:
            journal.remember(scope, row, revision(row), manifest, until=until, audit=False, received=len(comments))
            changed += 1
    journal.advance(scope, until, audited=audit, missing=missing, recovered=recovered)
    return {
        "issues": total,
        "missing_issues": len(journal.missing(scope)),
        "verified": changed,
        "through": until,
        "comment_mismatches": journal.mismatch_count(scope),
    }
