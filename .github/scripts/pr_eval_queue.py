"""Queue for /eval, used by .github/workflows/pr-eval.yaml.

One PR holds the preview at a time (label `eval`). Every accepted /eval is first stored
on its PR as the label `eval-next:<sha>`, so a request made while the preview is busy is
not lost. The label pins the commit that was the PR's head when /eval was asked: commits
pushed while it waits were not reviewed and are not run.

    request   store a /eval for PR by ACTOR, and say so on the PR if it has to wait
    next      free the preview if its eval is over, then output the oldest request
    done      drop the request label of PR and SHA
"""

import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone

LABEL = "eval"
NEXT = "eval-next:"  # plus a 40-character sha: exactly GitHub's 50-character limit
RUNNING = ("eval-sha:", "eval-run:")
SHA_RE = re.compile(r"[0-9a-f]{40}")
BY_RE = re.compile(r"requested by ([A-Za-z0-9-]+)$")


def api(method, path, body=None):
    request = urllib.request.Request(
        f"https://api.github.com/repos/{os.environ['GITHUB_REPOSITORY']}{path}",
        data=json.dumps(body).encode() if body is not None else None,
        method=method,
        headers={"Accept": "application/vnd.github+json", "Authorization": f"Bearer {os.environ['GH_TOKEN']}"},
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        raw = response.read()
    return json.loads(raw) if raw else None


def pages(path):
    items, page = [], 1
    while True:
        batch = api("GET", f"{path}{'&' if '?' in path else '?'}per_page=100&page={page}")
        items += batch
        if len(batch) < 100:
            return items
        page += 1


def comment(pr, body):
    api("POST", f"/issues/{pr}/comments", {"body": body})


def names(pull):
    return [label["name"] for label in pull["labels"]]


def labelled_at(pr, name):
    """When the label was last added to the PR (ISO 8601, so it sorts as text)."""
    times = [
        event["created_at"]
        for event in pages(f"/issues/{pr}/events")
        if event["event"] == "labeled" and event["label"]["name"] == name
    ]
    return max(times, default="")


def delete_label(name):
    """Delete the label from the repository, and so from its PR."""
    try:
        api("DELETE", f"/labels/{urllib.parse.quote(name, safe='')}")
    except urllib.error.HTTPError as error:
        if error.code != 404:
            raise


def eval_state(pull):
    """State of the eval a PR holds the preview for: running, reported or stale."""
    number = pull["number"]
    since = labelled_at(number, LABEL)
    sha8 = next((name[len("eval-sha:") :][:8] for name in names(pull) if name.startswith("eval-sha:")), "")
    reporter = os.environ.get("REPORTER", "").strip().lower()
    if since and sha8:
        for item in pages(f"/issues/{number}/comments?since={since}"):
            body = item["body"] or ""
            author = ((item.get("user") or {}).get("login") or "").lower()
            if reporter and author != reporter:
                continue
            if item["created_at"] >= since and body.startswith(os.environ["REPORT_MARKER"]) and f"`{sha8}`" in body:
                return "reported"
    if since:
        started = datetime.fromisoformat(since.replace("Z", "+00:00"))
        if datetime.now(timezone.utc) - started > timedelta(hours=float(os.environ["STALE_HOURS"])):
            return "stale"
    return "running"


def release(pull):
    for name in names(pull):
        if name == LABEL or name.startswith(RUNNING):
            try:
                api("DELETE", f"/issues/{pull['number']}/labels/{urllib.parse.quote(name, safe='')}")
            except urllib.error.HTTPError as error:
                if error.code != 404:  # the eval Job may have removed it meanwhile
                    raise


def queue(pulls):
    """Waiting requests, oldest first: (time, PR number, sha, requester)."""
    waiting = []
    for pull in pulls:
        for label in pull["labels"]:
            sha = label["name"][len(NEXT) :]
            if label["name"].startswith(NEXT) and SHA_RE.fullmatch(sha):
                by = BY_RE.search(label.get("description") or "")
                since = labelled_at(pull["number"], label["name"])
                waiting.append((since, pull["number"], sha, by.group(1) if by else ""))
    return sorted(waiting)


def request_eval(pr, actor):
    pull = api("GET", f"/pulls/{pr}")
    if pull["state"] != "open":
        comment(pr, "`/eval` only runs on open pull requests.")
        return
    sha = pull["head"]["sha"]
    if LABEL in names(pull) and f"eval-sha:{sha}" in names(pull) and eval_state(pull) == "running":
        comment(pr, f"An eval of `{sha[:8]}` is already running; its report will be posted here.")
        return

    name = NEXT + sha
    # A newer request replaces an older one for the same PR.
    for old in names(pull):
        if old.startswith(NEXT) and old != name:
            delete_label(old)
    if name not in names(pull):
        delete_label(name)  # left over from a closed PR; its description may name someone else
        api(
            "POST",
            "/labels",
            {"name": name, "color": "ededed", "description": f"/eval waiting on #{pr}, requested by {actor}"},
        )
        api("POST", f"/issues/{pr}/labels", {"labels": [name]})

    pulls = pages("/pulls?state=open")
    ahead = [p["number"] for p in pulls if LABEL in names(p) and eval_state(p) == "running"]
    for _, number, _, _ in queue(pulls):
        if number == pr:
            break
        if number not in ahead:
            ahead.append(number)
    if ahead:
        comment(
            pr,
            f"Queued: `{sha[:8]}` will be evaluated after {', '.join(f'#{n}' for n in ahead)}. It starts by itself "
            "when the preview is free, so there is no need to comment again. Commits pushed from now on are not included.",
        )


def next_eval():
    """The request to start now, or None while the preview is busy or nothing waits."""
    pulls = pages("/pulls?state=open")
    for pull in pulls:
        if LABEL not in names(pull):
            continue
        state = eval_state(pull)
        if state == "running":
            print(f"The preview is busy with #{pull['number']}")
            return None
        release(pull)
        if state == "stale":
            comment(
                pull["number"],
                f"The eval of this PR did not finish within {os.environ['STALE_HOURS']} hours and was abandoned; "
                "a maintainer can run `/eval` again.",
            )
    waiting = queue(pulls)
    if not waiting:
        print("No /eval is waiting")
        return None
    _, number, sha, actor = waiting[0]
    print(f"Starting the eval of #{number} at {sha}; {len(waiting) - 1} more waiting")
    return number, sha, actor


def main(command):
    if command == "request":
        request_eval(int(os.environ["PR"]), os.environ["ACTOR"])
    elif command == "done":
        delete_label(NEXT + os.environ["SHA"])
    elif command == "next":
        found = next_eval()
        with open(os.environ["GITHUB_OUTPUT"], "a") as output:
            output.write(f"ok={'true' if found else 'false'}\n")
            if found:
                output.write("pr={}\nsha={}\nactor={}\n".format(*found))
    else:
        raise SystemExit(f"unknown command: {command}")


if __name__ == "__main__":
    main(sys.argv[1])
