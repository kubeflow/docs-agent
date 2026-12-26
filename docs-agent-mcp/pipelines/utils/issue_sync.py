"""A checkpoint represents a verified source window, never a vector write time."""

from datetime import timedelta
import hashlib
import json
import sqlite3
from issue_source import stamp, utc


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def chunks(repo, issue, comments):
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
    prefix = f"{repo} #{number} {title[:120]}\n"
    for order, entry in enumerate([issue, *comments]):
        cid = int(entry["id"]) if order else 0
        body = entry.get("body") or ""
        url = base + (f"#issuecomment-{cid}" if cid else "")
        for index, start in enumerate(range(0, max(1, len(body) - 40), 400)):
            text = prefix + body[start : start + 440]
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
        CREATE TABLE IF NOT EXISTS audits(scope TEXT PRIMARY KEY, through TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS revisions(scope TEXT, item INTEGER, fingerprint TEXT,
          PRIMARY KEY(scope,item));
        """)

    def checkpoint(self, scope):
        row = self.db.execute("SELECT through FROM checkpoints WHERE scope=?", (scope,)).fetchone()
        return row[0] if row else None

    def needs_audit(self, scope, until):
        row = self.db.execute("SELECT through FROM audits WHERE scope=?", (scope,)).fetchone()
        return not row or utc(until) - utc(row[0]) >= timedelta(days=7)

    def known_items(self, scope):
        return {row[0] for row in self.db.execute("SELECT item FROM revisions WHERE scope=?", (scope,))}

    def matches(self, scope, item, signature, store):
        saved = self.db.execute("SELECT fingerprint FROM revisions WHERE scope=? AND item=?", (scope, item)).fetchone()
        if not saved:
            return False
        previous, _, manifest = saved[0].partition(":")
        # Old journals have no manifest hash. Recheck them before trusting a cache hit.
        return previous == signature and bool(manifest) and digest(store.inventory(item)) == manifest

    def remember(self, scope, item, signature, manifest):
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO revisions VALUES (?,?,?)", (scope, item, f"{signature}:{manifest}"))

    def advance(self, scope, through, *, audited):
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO checkpoints VALUES (?,?)", (scope, through))
            if audited:
                self.db.execute("INSERT OR REPLACE INTO audits VALUES (?,?)", (scope, through))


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


def sync(source, store, journal, now, overlap_hours):
    scope = f"{store.name}:{source.repo_id}"
    last = journal.checkpoint(scope)
    until = stamp(now - timedelta(seconds=30))
    if last and until <= last:
        raise RuntimeError("Clock has not advanced")
    if overlap_hours < 0:
        raise ValueError("Negative overlap")
    audit = not last or not overlap_hours or journal.needs_audit(scope, until)
    since = None if audit else stamp(utc(last) - timedelta(hours=overlap_hours))
    # Keep the previous membership until two source scans agree. Never silently
    # prune missing, transferred, private or newly inaccessible issues.
    known = journal.known_items(scope) | store.issue_ids(source.repo) if audit else set()
    seen = {}
    changed = 0
    for row in source.issues(since, until):
        key = row["id"]
        if key in seen:
            raise RuntimeError("Pagination shifted")
        signature = revision(row)
        seen[key] = signature
        if overlap_hours and journal.matches(scope, key, signature, store):
            continue
        records = list(chunks(source.repo, row, source.comments(row)))
        manifest = store.replace(key, records)
        journal.remember(scope, key, signature, manifest)
        changed += 1
    if known.difference(seen):
        raise RuntimeError(
            "Existing issue missing from repository inventory. Review transfers or removals before cutover."
        )
    total = len(seen)
    remaining = seen
    for row in source.issues(since, until):
        if remaining.pop(row["id"], None) != revision(row):
            raise RuntimeError("Inventory moved, retry this window")
    if remaining:
        raise RuntimeError("Source window incomplete")
    journal.advance(scope, until, audited=audit)
    return {"issues": total, "verified": changed, "through": until}
