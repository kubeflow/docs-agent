"""Minimal scoped web MCP for Flo (SearXNG-backed).

Scope: public hosts whose result names the project (trust roots). Every result carries generic
provenance (source/publisher) and every search reports a trace (engines, raw/kept, drops by rule).
Which source to trust or prefer is the Web scout's job (system message); results keep engine order.
"""

from __future__ import annotations

import json
import os
import re
from urllib.parse import urlsplit
from concurrent.futures import ThreadPoolExecutor

import httpx
from fastmcp import FastMCP

from flo_decision.provenance import TRUST_ORGS, drop_rule, private_host, provenance

SEARX = os.getenv("SEARXNG_URL", "").rstrip("/")
mcp = FastMCP("Flo Web MCP")


def _row(title: str, url: str, span: str, engines: list | None = None) -> dict:
    row = {"title": title or url, "url": url, "span": span, **provenance(url)}
    if engines is not None:
        row["engines"] = engines
    return row


def _searx(query: str, engines: str | None = None) -> dict:
    params = {"q": query, "format": "json"}
    if engines:
        params["engines"] = engines
    r = httpx.get(f"{SEARX}/search", params=params, timeout=30.0)
    r.raise_for_status()
    return r.json()


@mcp.tool()
def web_search(query: str, max_results: int = 5) -> str:
    """Search the public web via SearXNG for pages about the project. Each result has source/publisher."""
    q = (query or "").strip()
    if not q:
        return json.dumps({"results": [], "error": "empty query"})

    # No site: operators — those empty the index when engines are banned. Name the project only if absent.
    scoped = q if any(t in q.lower() for t in TRUST_ORGS) else f"{q} {TRUST_ORGS[0]}"
    attempts = [(None, scoped), ("github", f"{q} {' OR '.join(TRUST_ORGS)}")]
    with ThreadPoolExecutor(max_workers=len(attempts)) as ex:
        futures = [(eng, qq, ex.submit(_searx, qq, eng)) for eng, qq in attempts]

    rows: list[dict] = []
    errors: list[str] = []
    seen: set[str] = set()
    trace: list[dict] = []
    for engines, qq, fut in futures:
        name = engines or "default"
        try:
            data = fut.result()
        except Exception as e:
            errors.append(f"{name}:{type(e).__name__}")
            trace.append({"engines": name, "query": qq, "error": type(e).__name__})
            continue
        results = data.get("results") or []
        dropped: dict[str, int] = {}
        kept = 0
        for item in results:
            url = item.get("url") or ""
            if not url or url in seen:
                continue
            title = item.get("title") or ""
            span = (item.get("content") or "")[:400]
            rule = drop_rule(url, f"{title} {span}")
            if rule:
                dropped[rule] = dropped.get(rule, 0) + 1
                continue
            seen.add(url)
            kept += 1
            rows.append(_row(title, url, span, item.get("engines") or []))
        trace.append(
            {
                "engines": name,
                "query": qq,
                "engines_hit": sorted({e for r in results for e in (r.get("engines") or [])}),
                "unresponsive": [u[0] for u in (data.get("unresponsive_engines") or []) if u],
                "raw": len(results),
                "kept": kept,
                "dropped": dropped,
            }
        )

    limit = max(1, min(int(max_results or 5), 8))
    payload = {"results": rows[:limit], "query_used": scoped, "trace": trace}
    if errors and not rows:
        payload["error"] = "; ".join(errors)
    if not rows:
        payload["note"] = "no in-scope hits; engines may be rate-limited"
    return json.dumps(payload)


def fetch_allowed(url: str) -> bool:
    """Search can return third-party links. Direct fetch is limited to trusted HTTPS origins."""
    try:
        parts = urlsplit(url)
        return (
            parts.scheme == "https"
            and parts.port in (None, 443)
            and parts.username is None
            and not private_host(url)
            and provenance(url)["source"] == "official"
            and "\\" not in url
            and not any(c.isspace() for c in url)
        )
    except ValueError:
        return False


@mcp.tool()
def web_fetch(url: str, max_chars: int = 4000) -> str:
    """Fetch an official project page. Check every redirect and cap decoded bytes."""
    target = (url or "").strip()
    try:
        for _ in range(4):
            if not fetch_allowed(target):
                return json.dumps({"error": "URL outside project scope"})
            with httpx.stream(
                "GET", target, timeout=8.0, follow_redirects=False, headers={"User-Agent": "flo-web-mcp/1.0"}
            ) as response:
                if response.is_redirect:
                    target = str(response.url.join(response.headers.get("location", "")))
                    continue
                response.raise_for_status()
                content = bytearray()
                for chunk in response.iter_bytes(16384):
                    content.extend(chunk)
                    if len(content) > 1048576:
                        return json.dumps({"error": "page too large"})
                text = content.decode("utf-8", "replace")
                break
        else:
            return json.dumps({"error": "too many redirects"})
    except (httpx.HTTPError, ValueError) as exc:
        return json.dumps({"error": type(exc).__name__})
    # crude HTML strip
    text = re.sub(r"(?is)<script.*?>.*?</script>", " ", text)
    text = re.sub(r"(?is)<style.*?>.*?</style>", " ", text)
    text = re.sub(r"(?is)<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return json.dumps(_row(target, target, text[: max(500, min(int(max_chars or 4000), 8000))]))


if __name__ == "__main__":
    if not SEARX:
        raise SystemExit("SEARXNG_URL is required")
    # Streamable HTTP for kagent RemoteMCPServer
    mcp.run(transport="http", host="0.0.0.0", port=8000)
