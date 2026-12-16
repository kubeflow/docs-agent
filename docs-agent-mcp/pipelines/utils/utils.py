"""Shared utility functions for pipeline components."""

from __future__ import annotations

import os
import re
from typing import Sequence

import requests

# Milvus collection names (underscores only — hyphens are invalid in Milvus).
DOCS_COLLECTION = "kubeflow_docs"
ISSUES_COLLECTION = "issues_rag"
CODE_COLLECTION = "code_rag"

DEFAULT_EMBEDDINGS_URL = (
    "http://embeddings-service-predictor.ml-infra.svc.cluster.local/embed"
)
DEFAULT_MILVUS_HOST = "milvus-milvus.ml-infra.svc.cluster.local"
# all-mpnet-base-v2 output size (768-dim; BAAI/bge-base-en-v1.5 is also 768-dim).
DEFAULT_EMBEDDING_DIM = 768
# Docs defaults: YAML-heavy pages tokenize denser than prose, so keep TEI inputs
# well under the 384-token mpnet ceiling (set to 1400 when switching to BAAI/bge-base-en-v1.5).
DEFAULT_DOCS_CHUNK_SIZE = 600
DEFAULT_DOCS_CHUNK_OVERLAP = 60
DEFAULT_DOCS_MAX_TEI_CHARS = int(os.getenv("DEFAULT_DOCS_MAX_TEI_CHARS", "600"))
# Generic TEI ceiling used by non-docs pipelines / helpers (1000 for mpnet; 1400 for bge-base-en-v1.5).
MAX_TEI_INPUT_CHARS = int(os.getenv("MAX_TEI_INPUT_CHARS", "1000"))
# Batch count only; per-input size is limited by max_tei_chars / MAX_TEI_INPUT_CHARS.
DEFAULT_EMBEDDING_BATCH_SIZE = 8


def truncate_for_tei(text: str, max_chars: int | None = None) -> str:
    """Truncate text so TEI accepts it (413 if any input exceeds token limit)."""
    if not text:
        return ""
    limit = MAX_TEI_INPUT_CHARS if max_chars is None else max(1, int(max_chars))
    return text[:limit]


def resolve_github_token(github_token: str = "") -> str:
    """Resolve a GitHub PAT from the pipeline parameter or environment.

    Checks ``github_token`` first, then ``Github_Pat`` (repo/OKE secret name),
    then ``GITHUB_TOKEN`` for compatibility with other tooling.
    """
    for candidate in (
        github_token,
        os.environ.get("Github_Pat", ""),
        os.environ.get("GITHUB_TOKEN", ""),
    ):
        if candidate and candidate.strip():
            return candidate.strip()
    return ""


def clean_content(content: str) -> str:
    """Clean raw document content for better embeddings.

    Removes Hugo frontmatter, template syntax, HTML tags, navigation
    artifacts, URLs, and normalizes whitespace.

    Args:
        content: Raw document content (markdown/HTML).

    Returns:
        Cleaned text suitable for embedding.
    """
    # Remove Hugo frontmatter (both --- and +++ styles)
    # \A anchors to absolute start of string; backreference ensures matching delimiters
    content = re.sub(
        r'\A\s*(?P<delim>-{3,}|\+{3,}).*?(?P=delim)\s*', '', content,
        flags=re.DOTALL
    )

    # Remove Hugo template syntax
    content = re.sub(r'\{\{.*?\}\}', '', content, flags=re.DOTALL)

    # Remove HTML comments and tags
    content = re.sub(r'<!--.*?-->', '', content, flags=re.DOTALL)
    content = re.sub(r'<[^>]+>', ' ', content)

    # Remove navigation/menu artifacts
    content = re.sub(
        r'\b(Get Started|Contribute|GenAI|Home|Menu|Navigation)\b', '',
        content, flags=re.IGNORECASE
    )

    # Clean up URLs and links
    content = re.sub(r'https?://[^\s]+', '', content)
    content = re.sub(r'\[([^\]]+)\]\([^\)]+\)', r'\1', content)

    # Remove excessive whitespace and normalize
    content = re.sub(r'\s+', ' ', content)
    content = re.sub(r'\n\s*\n\s*\n+', '\n\n', content)
    content = content.strip()

    return content


def embed_texts(
    texts: Sequence[str],
    embeddings_service_url: str,
    batch_size: int = DEFAULT_EMBEDDING_BATCH_SIZE,
    timeout: int = 120,
    max_chars: int | None = None,
) -> list[list[float]]:
    """Call the in-cluster TEI embeddings service for a list of texts."""
    if not texts:
        return []
    if not embeddings_service_url.strip():
        raise ValueError("embeddings_service_url is required")

    batch_size = max(1, int(batch_size))
    vectors: list[list[float]] = []

    for start in range(0, len(texts), batch_size):
        batch = [truncate_for_tei(t, max_chars=max_chars) for t in texts[start : start + batch_size]]
        response = requests.post(
            embeddings_service_url.strip(),
            json={"inputs": batch},
            headers={"Content-Type": "application/json"},
            timeout=timeout,
        )
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, list) or len(payload) != len(batch):
            raise RuntimeError(
                f"Embeddings service returned unexpected payload for batch size {len(batch)}"
            )
        vectors.extend(payload)

    return vectors
