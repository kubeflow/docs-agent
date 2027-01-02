"""Tests for the /eval queue (.github/scripts/pr_eval_queue.py) against an in-memory GitHub."""

import importlib.util
import urllib.error
import urllib.parse
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "pr-eval.yaml"
spec = importlib.util.spec_from_file_location("pr_eval_queue", ROOT / ".github" / "scripts" / "pr_eval_queue.py")
q = importlib.util.module_from_spec(spec)
spec.loader.exec_module(q)

MARKER = "<!-- flo-pr-eval -->"


def sha(char):
    return char * 40


class GitHub:
    def __init__(self):
        self.now = datetime.now(timezone.utc) - timedelta(minutes=30)
        self.pulls, self.labels, self.events, self.comments = {}, {}, {}, {}

    def stamp(self):
        self.now += timedelta(seconds=1)
        return self.now.strftime("%Y-%m-%dT%H:%M:%SZ")

    def open(self, number, head, state="open"):
        self.pulls[number] = {"state": state, "sha": head, "labels": []}
        self.events[number], self.comments[number] = [], []

    def add(self, number, *names):
        for name in names:
            self.labels.setdefault(name, "")
            if name not in self.pulls[number]["labels"]:
                self.pulls[number]["labels"].append(name)
                self.events[number].append({"event": "labeled", "label": {"name": name}, "created_at": self.stamp()})

    def start(self, number, head):
        """What the workflow's hand-over step does."""
        self.add(number, f"eval-sha:{head}", "eval-run:1", "eval")
        q.delete_label(q.NEXT + head)

    def say(self, number, body, user="flo-eval-bot"):
        comment = {"body": body, "created_at": self.stamp()}
        if user is not None:
            comment["user"] = {"login": user}
        self.comments[number].append(comment)

    def said(self, number):
        return [c["body"] for c in self.comments[number]]

    def view(self, number):
        pull = self.pulls[number]
        labels = [{"name": n, "description": self.labels[n]} for n in pull["labels"]]
        return {"number": number, "state": pull["state"], "head": {"sha": pull["sha"]}, "labels": labels}

    def api(self, method, path, body=None):
        path = path.split("?")[0]
        parts = [urllib.parse.unquote(p) for p in path.strip("/").split("/")]
        if method == "GET" and parts == ["pulls"]:
            return [self.view(n) for n, p in self.pulls.items() if p["state"] == "open"]
        if method == "GET" and parts[0] == "pulls":
            return self.view(int(parts[1]))
        if method == "GET":
            return {"events": self.events, "comments": self.comments}[parts[2]][int(parts[1])]
        if method == "POST" and parts == ["labels"]:
            assert len(body["name"]) <= 50 and len(body["description"]) <= 100  # GitHub's limits
            assert body["name"] not in self.labels
            self.labels[body["name"]] = body["description"]
        elif method == "POST" and parts[2] == "labels":
            self.add(int(parts[1]), *body["labels"])
        elif method == "POST" and parts[2] == "comments":
            self.say(int(parts[1]), body["body"])
        elif method == "DELETE" and parts[0] == "labels":
            if parts[1] not in self.labels:
                raise urllib.error.HTTPError(path, 404, "Not Found", None, None)
            del self.labels[parts[1]]
            for pull in self.pulls.values():
                pull["labels"] = [n for n in pull["labels"] if n != parts[1]]
        elif method == "DELETE":
            self.pulls[int(parts[1])]["labels"].remove(parts[3])


@pytest.fixture
def github(monkeypatch):
    fake = GitHub()
    monkeypatch.setattr(q, "api", fake.api)
    monkeypatch.setenv("REPORT_MARKER", MARKER)
    monkeypatch.setenv("STALE_HOURS", "3")
    for number, char in ((1, "a"), (2, "b"), (3, "c")):
        fake.open(number, sha(char))
    return fake


def test_request_on_a_free_preview_starts_without_a_queue_comment(github):
    q.request_eval(1, "tarek")
    assert github.said(1) == []
    assert q.next_eval() == (1, sha("a"), "tarek")


def test_requests_made_while_busy_start_by_themselves_in_order(github):
    q.request_eval(1, "tarek")
    github.start(1, sha("a"))
    q.request_eval(3, "kmr-rohit")
    q.request_eval(2, "tarek")
    assert "after #1." in github.said(3)[0]
    assert "after #1, #3." in github.said(2)[0]
    assert q.next_eval() is None  # one at a time

    github.say(1, f"{MARKER}\n### Flo eval: #1 at `{sha('a')[:8]}` vs main")
    assert q.next_eval() == (3, sha("c"), "kmr-rohit")
    assert github.pulls[1]["labels"] == []
    github.start(3, sha("c"))
    assert q.next_eval() is None

    github.say(3, f"{MARKER}\n### Flo eval for `{sha('c')[:8]}` could not run")
    assert q.next_eval() == (2, sha("b"), "tarek")


def test_waiting_request_keeps_the_commit_it_was_made_for(github):
    github.start(1, sha("a"))
    q.request_eval(2, "tarek")
    github.pulls[2]["sha"] = sha("d")  # pushed after /eval, not reviewed
    q.release(github.view(1))
    assert q.next_eval() == (2, sha("b"), "tarek")


def test_new_request_replaces_the_older_one_of_the_same_pr(github):
    github.start(1, sha("a"))
    q.request_eval(2, "tarek")
    github.pulls[2]["sha"] = sha("d")
    q.request_eval(2, "kmr-rohit")
    assert github.pulls[2]["labels"] == [q.NEXT + sha("d")]


def test_repeated_request_keeps_its_place(github):
    github.start(1, sha("a"))
    q.request_eval(2, "tarek")
    q.request_eval(3, "tarek")
    q.request_eval(2, "tarek")
    q.release(github.view(1))
    assert q.next_eval()[0] == 2


def test_request_for_the_commit_being_evaluated_is_not_queued(github):
    github.start(1, sha("a"))
    q.request_eval(1, "tarek")
    assert "already running" in github.said(1)[0]
    assert not any(n.startswith(q.NEXT) for n in github.pulls[1]["labels"])


def test_same_commit_can_be_evaluated_again_after_its_report(github):
    github.start(1, sha("a"))
    github.say(1, f"{MARKER} `{sha('a')[:8]}`")
    q.request_eval(1, "tarek")
    assert q.next_eval() == (1, sha("a"), "tarek")
    assert github.pulls[1]["labels"] == [q.NEXT + sha("a")]


def test_report_for_another_commit_does_not_free_the_preview(github):
    github.start(1, sha("a"))
    github.say(1, f"{MARKER} `{sha('d')[:8]}`")
    q.request_eval(2, "tarek")
    assert q.next_eval() is None


def test_dead_eval_is_abandoned_and_the_queue_moves_on(github):
    github.now -= timedelta(hours=4)
    github.start(1, sha("a"))
    q.request_eval(2, "tarek")
    assert q.next_eval() == (2, sha("b"), "tarek")
    assert "abandoned" in github.said(1)[0]
    assert github.pulls[1]["labels"] == []


def test_closed_prs_are_skipped(github):
    q.request_eval(1, "tarek")
    q.request_eval(2, "tarek")
    github.pulls[1]["state"] = "closed"
    assert q.next_eval()[0] == 2
    q.request_eval(1, "tarek")
    assert "open pull requests" in github.said(1)[-1]


def test_nothing_waiting(github):
    assert q.next_eval() is None


def test_request_label_fits_githubs_limit():
    assert len(q.NEXT + sha("a")) <= 50


def test_report_from_unexpected_author_is_ignored_when_reporter_is_set(github, monkeypatch):
    monkeypatch.setenv("REPORTER", "flo-eval-bot")
    github.start(1, sha("a"))
    q.request_eval(2, "tarek")
    github.say(1, f"{MARKER}\n### Flo eval: #1 at `{sha('a')[:8]}` vs main", user="someone-else")
    assert q.next_eval() is None
    assert "eval" in github.pulls[1]["labels"]
    q.request_eval(1, "tarek")
    assert "already running" in github.said(1)[-1]


def test_report_missing_user_is_ignored_when_reporter_is_set(github, monkeypatch):
    monkeypatch.setenv("REPORTER", "flo-eval-bot")
    github.start(1, sha("a"))
    q.request_eval(2, "tarek")
    github.say(1, f"{MARKER}\n### Flo eval: #1 at `{sha('a')[:8]}` vs main", user=None)
    assert q.next_eval() is None
    assert "eval" in github.pulls[1]["labels"]


def test_report_author_match_is_case_insensitive(github, monkeypatch):
    monkeypatch.setenv("REPORTER", "flo-eval-bot")
    github.start(1, sha("a"))
    q.request_eval(2, "tarek")
    github.say(1, f"{MARKER}\n### Flo eval: #1 at `{sha('a')[:8]}` vs main", user="FLO-EVAL-BOT")
    assert q.next_eval() == (2, sha("b"), "tarek")
    assert github.pulls[1]["labels"] == []


def test_report_from_any_author_releases_when_reporter_is_unset(github, monkeypatch):
    monkeypatch.delenv("REPORTER", raising=False)
    github.start(1, sha("a"))
    q.request_eval(2, "tarek")
    github.say(1, f"{MARKER}\n### Flo eval: #1 at `{sha('a')[:8]}` vs main", user="someone-else")
    assert q.next_eval() == (2, sha("b"), "tarek")
    assert github.pulls[1]["labels"] == []


def test_start_runs_after_a_request_a_release_and_on_the_schedule():
    workflow = yaml.safe_load(WORKFLOW.read_text())
    jobs = workflow["jobs"]
    assert jobs["start"]["needs"] == ["request", "release"]
    assert jobs["start"]["concurrency"] == {"group": "pr-eval", "cancel-in-progress": False}
    assert "concurrency" not in jobs["request"]  # GitHub would cancel waiting requests
    assert workflow[True]["schedule"]  # yaml reads the key `on` as True
    assert workflow["env"]["REPORT_MARKER"] == MARKER
    assert workflow["env"]["REPORTER"] == "${{ vars.PR_EVAL_REPORTER }}"
    assert jobs["release"]["outputs"]["released"] == "${{ steps.release.outputs.released }}"
    assert "needs.release.outputs.released == 'true'" in jobs["start"]["if"]
