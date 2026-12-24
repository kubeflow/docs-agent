"""Tests for the docs citation URLs built by the canonical ingest path."""

import sys
from pathlib import Path

import pytest

UTILS_DIR = Path(__file__).resolve().parents[1] / "docs-agent-mcp" / "pipelines" / "utils"
if str(UTILS_DIR) not in sys.path:
    sys.path.insert(0, str(UTILS_DIR))

from canonical_rag_ingest import build_citation_url, build_milvus_records  # noqa: E402

BASE_URL = "https://www.kubeflow.org/docs"


@pytest.mark.unit
@pytest.mark.parametrize("base_url", [BASE_URL, f"{BASE_URL}/"])
@pytest.mark.parametrize(
    ("file_path", "expected"),
    [
        ("content/en/docs/_index.md", BASE_URL),
        ("content/en/docs/components/katib/_index.md", f"{BASE_URL}/components/katib"),
        ("content/en/docs/started/installing-kubeflow/index.md", f"{BASE_URL}/started/installing-kubeflow"),
        ("content/en/docs/started/introduction.md", f"{BASE_URL}/started/introduction"),
        # Only the exact Hugo index names are special.
        ("content/en/docs/reference/api-index.md", f"{BASE_URL}/reference/api-index"),
    ],
)
def test_docs_citation_url_is_the_published_page(file_path, base_url, expected):
    assert build_citation_url(file_path, base_url) == expected


@pytest.mark.unit
@pytest.mark.parametrize(
    ("manual_link", "expected"),
    [
        ("/events/", "https://www.kubeflow.org/events/"),
        ("https://trainer.kubeflow.org/en/latest/", "https://trainer.kubeflow.org/en/latest/"),
    ],
)
def test_redirect_page_citation_url_is_absolute(manual_link, expected):
    records = build_milvus_records(
        {
            "path": "content/en/docs/about/events.md",
            "content": f"---\ntitle: Events\nmanualLink: {manual_link}\n---\n",
        },
        repo_name="kubeflow/website",
        base_url=BASE_URL,
    )

    assert [(r["doc_type"], r["citation_url"]) for r in records] == [("redirect", expected)]
