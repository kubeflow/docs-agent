"""Exact issue lists use GitHub filters, independent of semantic search and Web."""

import re
from urllib.parse import urlencode
import requests

REPOS = frozenset(
    "pipelines trainer notebooks katib sdk hub spark-operator community-distribution dashboard website".split()
)


def issue_page(repo, label, state, page):
    name = repo.strip().lower().removeprefix("kubeflow/")
    if name not in REPOS or state not in {"open", "closed", "all"} or not 1 <= page <= 10000:
        raise ValueError("Use a configured Kubeflow repository, a valid state and a positive page.")
    label = label.strip()
    if not re.fullmatch(r"[\w /.+:-]{1,50}", label):
        raise ValueError("Provide one exact label, such as good first issue.")
    base = f"https://github.com/kubeflow/{name}/issues"
    query = f'is:issue label:"{label}"'
    if state != "all":
        query += " is:" + state
    link = base + "?" + urlencode({"q": query})
    response = requests.get(
        f"https://api.github.com/repos/kubeflow/{name}/issues",
        params={"labels": label, "state": state, "page": page, "per_page": 25, "sort": "created", "direction": "asc"},
        timeout=(3, 8),
        allow_redirects=False,
    )
    if response.status_code != 200:
        raise RuntimeError("GitHub is unavailable or rate limited. No complete list is available.")
    rows = response.json()
    if not isinstance(rows, list):
        raise RuntimeError("Invalid GitHub response.")
    items = {}
    for row in rows:
        if "pull_request" in row:
            continue
        if state != "all" and row["state"] != state:
            raise RuntimeError("Issue state changed. Refresh the list.")
        if label.casefold() not in {v["name"].casefold() for v in row["labels"]}:
            raise RuntimeError("Issue labels changed. Refresh the list.")
        num = int(row["number"])
        items[row["id"]] = {
            "number": num,
            "title": " ".join(row["title"].split())[:160],
            "url": f"{base}/{num}",
            "state": row["state"],
        }
    return list(items.values()), page + 1 if "next" in response.links else None, link
