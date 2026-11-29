"""HTTP client for the in-cluster TEI embeddings service."""

from __future__ import annotations

import os
from typing import Sequence

import requests

import flo_tracing

DEFAULT_TIMEOUT_SEC = int(os.getenv("EMBEDDINGS_TIMEOUT_SEC", "60"))
# TEI all-mpnet-base-v2: each input must be <384 tokens (~1000 chars safely).
# Set MAX_TEI_INPUT_CHARS=1400 via chart values when switching TEI to BAAI/bge-base-en-v1.5 (512 tokens).
MAX_TEI_INPUT_CHARS = int(os.getenv("MAX_TEI_INPUT_CHARS", "1000"))
# Instruction prefix for asymmetric retrieval (e.g. BAAI/bge-base-en-v1.5 recommends
# "Represent this sentence for searching relevant passages: "). Default to empty so
# queries are not modified while the cluster serves all-mpnet-base-v2; set via chart values
# when transitioning to BGE.
BGE_QUERY_PREFIX = os.getenv("BGE_QUERY_PREFIX", "")


def embed_texts(
    texts: Sequence[str],
    *,
    url: str | None = None,
    batch_size: int = 8,
    timeout: int = DEFAULT_TIMEOUT_SEC,
) -> list[list[float]]:
    """Return embedding vectors for each input string (768-dim for mpnet / bge-base-en-v1.5)."""
    if not texts:
        return []

    service_url = (url or os.getenv("EMBEDDINGS_URL") or "").strip()
    if not service_url:
        raise ValueError("EMBEDDINGS_URL is not configured")

    batch_size = max(1, int(batch_size))
    vectors: list[list[float]] = []

    for start in range(0, len(texts), batch_size):
        batch = [t[:MAX_TEI_INPUT_CHARS] for t in texts[start : start + batch_size]]
        response = requests.post(
            service_url,
            json={"inputs": batch},
            headers={"Content-Type": "application/json"},
            timeout=timeout,
        )
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, list) or len(payload) != len(batch):
            raise RuntimeError(
                f"Embeddings service returned {len(payload) if isinstance(payload, list) else type(payload)} "
                f"vectors for batch of {len(batch)}"
            )
        vectors.extend(payload)

    return vectors


@flo_tracing.traced(
    "embedding",
    inputs=("query",),
    output=lambda v: {"dimension": len(v)},
    model=os.getenv("EMBEDDINGS_MODEL", "tei"),
)
def embed_query(query: str, **kwargs) -> list[float]:
    """Embed a single search query, prepending the BGE retrieval instruction prefix if configured."""
    prefixed_query = f"{BGE_QUERY_PREFIX}{query}" if BGE_QUERY_PREFIX else query
    return embed_texts([prefixed_query], **kwargs)[0]
