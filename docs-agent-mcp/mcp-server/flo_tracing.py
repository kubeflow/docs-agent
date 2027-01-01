"""Langfuse tracing for the MCP tools. No-op unless LANGFUSE_PUBLIC_KEY is set.

Each tool call, retrieval and query embedding becomes a Langfuse observation
(TOOL, RETRIEVER, EMBEDDING) with only aggregate metrics, catalog repositories
and bounded status categories. Tracing errors never break a search.
"""

from __future__ import annotations

import functools
import inspect
import os
import math
from contextlib import contextmanager
from typing import Any, Callable, Iterator

_DEFAULT_BASE_URL = "http://langfuse-web.langfuse.svc.cluster.local:3000"


def enabled() -> bool:
    return bool((os.getenv("LANGFUSE_PUBLIC_KEY") or "").strip())


_CATEGORIES = {
    "mode": {"dense", "hybrid", "bm25"},
    "intent": {"comparison", "release_date", "temporal", "exact", "conceptual", "general", "explicit"},
    "status": {
        "ok",
        "no_match",
        "invalid_scope",
        "ambiguous_scope",
        "missing_coverage",
        "untrusted_source",
        "backend_error",
        "context_limit",
        "error",
    },
}


def _safe_input(values):
    result = {k: v for k, v in values.items() if k in {"top_k", "page"} and type(v) is int and 1 <= v <= 10000}
    if isinstance(values.get("repo"), str) and values["repo"]:
        from repo_catalog import resolve_repo

        for corpus in ("issues", "code"):
            try:
                result["repo"] = resolve_repo(values["repo"], corpus)
                break
            except ValueError:
                continue
    return result


def _safe_output(values):
    counts = {"dimension", "hit_count", "citation_count", "source_count", "thread_count", "gap_count"}
    result = {k: v for k, v in values.items() if k in counts and type(v) is int and v >= 0}
    for key, allowed in _CATEGORIES.items():
        if values.get(key) in allowed:
            result[key] = values[key]
    if "top_scores" in values:
        result["top_scores"] = [s for s in values["top_scores"][:5] if type(s) in (float, int) and math.isfinite(s)]
    return result


def _tool_output(result):
    data = getattr(result, "structured_content", None) or {}
    citations = data.get("citations", [])
    meta = data.get("retrieval", {})
    return {
        "citation_count": len(citations),
        "source_count": len({row["url"] for row in citations if row.get("url")}),
        "thread_count": meta.get("thread_count"),
        "gap_count": len(data.get("gaps", [])) or int(not citations or meta.get("context_degraded", False)),
        "status": meta.get("status", "ok" if citations else "error"),
    }


def _client():
    os.environ.setdefault("LANGFUSE_BASE_URL", _DEFAULT_BASE_URL)
    from langfuse import get_client

    return get_client()


def top_scores(hits: list[dict], limit: int = 5) -> list[float]:
    scores: list[float] = []
    for hit in hits[:limit]:
        # Milvus puts distance/score on the hit; some callers nest it in entity.
        entity = hit.get("entity") if isinstance(hit.get("entity"), dict) else {}
        for row in (hit, entity):
            value = next((row[k] for k in ("distance", "score") if row.get(k) is not None), None)
            if value is not None:
                try:
                    scores.append(round(float(value), 4))
                except (TypeError, ValueError):
                    pass
                break
    return scores


def rerank_output(hits: list[dict]) -> dict[str, Any]:
    reranked = sum(1 for hit in hits if hit.get("reranked"))
    # fell_back: no hit carries a cross-encoder score, so the reranker failed
    # (or is off) and the retrieval order was kept.
    return {"hit_count": len(hits), "reranked_count": reranked, "fell_back": bool(hits) and reranked == 0}


def compress_output(hits: list[dict]) -> dict[str, Any]:
    chars = sum(len(str((hit.get("entity") or {}).get("content_text") or "")) for hit in hits)
    return {"hit_count": len(hits), "chars_out": chars}


def retriever_output(
    hits: list[dict],
    *,
    mode: str | None = None,
    intent: str | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {"hit_count": len(hits), "top_scores": top_scores(hits)}
    if mode is not None:
        out["mode"] = mode
    if intent is not None:
        out["intent"] = intent
    return out


def _set_output(obs: Any, output: dict[str, Any]) -> None:
    if obs is None:
        return
    try:
        if hasattr(obs, "update"):
            obs.update(output=_safe_output(output))
    except Exception:
        pass


@contextmanager
def _observe(as_type: str, name: str, input: dict[str, Any], **extra: Any) -> Iterator[Any]:
    if not enabled():
        yield None
        return
    cm = None
    try:
        langfuse = _client()
        cm = langfuse.start_as_current_observation(
            as_type=as_type,
            name=name,
            input=_safe_input(input),
        )
        obs = cm.__enter__()
    except Exception:
        yield None
        return
    try:
        yield obs
    except BaseException:
        _set_output(obs, {"status": "error"})
        raise
    finally:
        if cm is not None:
            try:
                # Never hand the SDK exception messages or stack frames.
                cm.__exit__(None, None, None)
            except Exception:
                pass


@contextmanager
def observe_tool(name: str, input: dict[str, Any]) -> Iterator[Any]:
    with _observe("tool", name, input) as obs:
        yield obs


@contextmanager
def observe_retriever(name: str, input: dict[str, Any]) -> Iterator[Any]:
    with _observe("retriever", name, input) as obs:
        yield obs


@contextmanager
def observe_embedding(name: str, input: dict[str, Any], *, model: str) -> Iterator[Any]:
    with _observe("embedding", name, input, model=model) as obs:
        yield obs


def traced(
    as_type: str,
    *,
    inputs: tuple[str, ...],
    output: Callable[[Any], dict[str, Any]] | None = None,
    **extra: Any,
) -> Callable:
    """Decorator: record a call as a Langfuse observation named after the function.

    `inputs` names the arguments to record; `output` maps the return value to a
    summary. functools.wraps keeps the signature, so FastMCP still builds the
    tool schema from the original function.
    """

    def decorate(fn: Callable) -> Callable:
        sig = inspect.signature(fn)

        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            if not enabled():
                return fn(*args, **kwargs)
            try:
                bound = sig.bind_partial(*args, **kwargs).arguments
                record = {k: bound[k] for k in inputs if k in bound}
            except TypeError:
                record = {}
            with _observe(as_type, fn.__name__, record, **extra) as obs:
                result = fn(*args, **kwargs)
                if obs is not None:
                    try:
                        if output is not None:
                            _set_output(obs, output(result))
                        elif as_type == "tool":
                            _set_output(obs, _tool_output(result))
                    except Exception:
                        pass
                return result

        return wrapper

    return decorate
