"""HTTP client for the in-cluster TEI reranker service."""

from __future__ import annotations

import os

import requests

DEFAULT_TIMEOUT_SEC = int(os.getenv("RERANKER_TIMEOUT_SEC", "30"))


def enabled() -> bool:
    """True when a reranker is configured; callers then fetch extra candidates for it."""
    return bool((os.getenv("RERANKER_URL") or "").strip())


def rerank_hits(query: str, hits: list[dict], timeout: int = DEFAULT_TIMEOUT_SEC) -> list[dict]:
    """Score Milvus hits using the cross-encoder and reorder them."""
    reranked, _ = rerank_hits_with_status(query, hits, timeout)
    return reranked


def rerank_hits_with_status(
    query: str, hits: list[dict], timeout: int = DEFAULT_TIMEOUT_SEC
) -> tuple[list[dict], str | None]:
    """Rerank hits, also reporting degradation instead of failing silently.

    Returns (hits, degradation): degradation is "reranker_failed" or
    "reranker_unexpected_format" when the reranker was configured but could
    not be used, and None when reranking worked or no reranker is configured
    (a deliberate configuration, not a degradation).
    """
    if not hits:
        return [], None

    service_url = (os.getenv("RERANKER_URL") or "").strip()
    if not service_url:
        # If no reranker is configured, just return hits as-is.
        return hits, None

    # Extract text to rerank
    texts = [str(hit.get("entity", {}).get("content_text", "")) for hit in hits]

    try:
        response = requests.post(
            service_url,
            json={"query": query, "texts": texts},
            headers={"Content-Type": "application/json"},
            timeout=timeout,
        )
        response.raise_for_status()
        payload = response.json()
    except Exception as exc:
        print(f"Reranker failed: {exc}")
        return hits, "reranker_failed"

    if not isinstance(payload, list) or not payload:
        print(f"Reranker returned unexpected format: {type(payload)}")
        return hits, "reranker_unexpected_format"

    if any(
        not isinstance(item, dict)
        or not isinstance(item.get("index"), int)
        or not isinstance(item.get("score"), (int, float))
        for item in payload
    ):
        print("Reranker returned malformed items")
        return hits, "reranker_unexpected_format"
    # TEI /rerank returns a list of {"index": int, "score": float}
    # It returns them sorted by score.
    reranked = []
    for item in payload:
        idx = item.get("index")
        score = item.get("score", 0.0)
        if isinstance(idx, int) and 0 <= idx < len(hits):
            hit = hits[idx].copy()
            # Replace distance with cross-encoder score so downstream can see it
            hit["distance"] = score
            hit["reranked"] = True
            reranked.append(hit)

    # Fallback for hits that weren't returned
    seen_indices = {item.get("index") for item in payload if isinstance(item.get("index"), int)}
    for i, hit in enumerate(hits):
        if i not in seen_indices:
            reranked.append(hit)

    # Sort strictly by the new cross-encoder score descending
    reranked.sort(key=lambda x: x.get("distance", -float("inf")), reverse=True)
    print(f"Reranker: scored and reordered {len(reranked)} hits via cross-encoder")
    return reranked, None
