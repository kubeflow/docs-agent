"""Public repository allowlist and repeatable GitHub issue inventories."""

from datetime import datetime, timedelta, timezone
import requests

from github_budget import github_get
from repo_catalog import repositories, resolve_repo


class IncompleteThread(RuntimeError):
    """The retrieved comments cannot yet be reconciled with the issue."""


def utc(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc)


def stamp(value):
    return value.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# Restart well before GitHub rejects deep offsets. Retain timestamp ties.
WINDOW_PAGES = 40


class GitHub:
    def __init__(self, repo, token):
        self.repo = resolve_repo(repo, "issues")
        self.repo_id = repositories("issues")[self.repo]["id"]
        self.session = requests.Session()
        self.session.headers.update({"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"})
        try:
            info = self.get("")
            if (
                info["id"] != self.repo_id
                or info["private"]
                or info["full_name"] != self.repo
                or not info["has_issues"]
            ):
                raise RuntimeError("Review repository identity or issue availability before ingestion")
        except Exception:
            self.session.close()
            raise

    def get(self, path, **params):
        return github_get(self.session, f"https://api.github.com/repos/{self.repo}{path}", params=params).json()

    def pages(self, path, **params):
        page = 1
        while True:
            rows = self.get(path, page=page, per_page=100, **params)
            if not isinstance(rows, list):
                raise ValueError("Expected GitHub page")
            yield from rows
            if len(rows) < 100:
                return
            page += 1

    def issues(self, since, until):
        self.after_cutoff = set()
        page = 1
        seen = {}
        replay = set()
        while True:
            rows = self.get(
                "/issues", page=page, per_page=100, state="all", sort="updated", direction="asc", since=since
            )
            if not isinstance(rows, list):
                raise ValueError("Expected GitHub page")
            for row in rows:
                # GitHub interleaves PRs and issues. A single newer row cannot
                # establish that the remaining page lies outside this window.
                updated = row["updated_at"]
                if "pull_request" in row:
                    continue
                if updated > until:
                    self.after_cutoff.add(row["id"])
                    continue
                key = row["id"]
                if key in seen:
                    if key in replay and seen[key] == updated:
                        replay.remove(key)
                        continue
                    raise RuntimeError("Pagination shifted")
                seen[key] = updated
                yield row
            if len(rows) < 100:
                return
            page += 1
            if page > WINDOW_PAGES:
                # Replay the entire boundary page even if its timestamps are
                # slightly out of order. The journal verifies a second inventory.
                boundary = min(row["updated_at"] for row in rows)
                cursor = stamp(utc(boundary) - timedelta(seconds=1))
                if since and cursor <= since:
                    raise RuntimeError("Cannot advance timestamp window")
                replay = set(seen)
                since, page = cursor, 1

    def comments(self, row):
        count = row["comments"]
        if not count:
            return []
        path = f"/issues/{int(row['number'])}"
        previous = None
        for _ in range(2):
            comments = list(self.pages(path + "/comments"))
            ids = [comment["id"] for comment in comments]
            if len(ids) == len(set(ids)) == count:
                break
            if len(ids) < count and len(set(ids)) == len(ids) and ids == previous:
                # Stable shortfall: GitHub can count comments hidden from this reader.
                break
            previous = ids
        else:
            raise IncompleteThread("Incomplete thread: inconsistent comment pages")
        current = self.get(path)
        if not isinstance(current, dict) or (current["id"], current["updated_at"], current["comments"]) != (
            row["id"],
            row["updated_at"],
            count,
        ):
            raise IncompleteThread("Incomplete thread: issue changed during retrieval")
        return comments
