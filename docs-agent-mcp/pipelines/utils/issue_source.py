"""Public repository allowlist and repeatable GitHub issue inventories."""

from datetime import datetime, timezone
import requests

REPOSITORIES = {
    "kubeflow/pipelines": 133100880,
    "kubeflow/trainer": 95700338,
    "kubeflow/notebooks": 795145086,
    "kubeflow/katib": 127941481,
    "kubeflow/sdk": 971528096,
    "kubeflow/hub": 742622357,
    "kubeflow/spark-operator": 116165188,
    "kubeflow/community-distribution": 172819949,
    "kubeflow/dashboard": 827045825,
    "kubeflow/website": 128353922,
}


def utc(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(timezone.utc)


def stamp(value):
    return value.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class GitHub:
    def __init__(self, repo, token):
        self.repo_id = REPOSITORIES[repo]
        self.repo = repo
        self.session = requests.Session()
        self.session.headers.update({"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"})
        info = self.get("")
        if info["id"] != self.repo_id or info["private"] or info["full_name"] != repo:
            raise RuntimeError("Review repository identity before ingestion")

    def get(self, path, **params):
        response = self.session.get(
            f"https://api.github.com/repos/{self.repo}{path}", params=params, timeout=45, allow_redirects=False
        )
        if response.status_code != 200:
            raise RuntimeError(f"GitHub returned {response.status_code}, checkpoint retained")
        return response.json()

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
        for row in self.pages("/issues", state="all", sort="updated", direction="asc", since=since):
            if row["updated_at"] > until:
                return
            if "pull_request" not in row:
                yield row

    def comments(self, row):
        count = row["comments"]
        if not count:
            return []
        path = f"/issues/{int(row['number'])}"
        comments = list(self.pages(path + "/comments"))
        if len(comments) != count or len({c["id"] for c in comments}) != count:
            raise RuntimeError("Incomplete comment thread")
        current = self.get(path)
        if (current["id"], current["updated_at"], current["comments"]) != (row["id"], row["updated_at"], count):
            raise RuntimeError("Thread changed during retrieval")
        return comments
