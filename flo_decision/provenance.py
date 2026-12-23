"""Generic provenance: who publishes a URL, judged only against the project's trust roots (stdlib).

Labels only; it never ranks. Which result to prefer is the scouts' policy (system messages).
"""

from __future__ import annotations

import ipaddress
import os
from urllib.parse import urlparse


def _csv(name: str, default: str) -> tuple[str, ...]:
    return tuple(x.strip().lower() for x in os.environ.get(name, default).split(",") if x.strip())


TRUST_DOMAINS = _csv("FLO_TRUST_DOMAINS", "kubeflow.org,kserve.org")
TRUST_ORGS = _csv("FLO_TRUST_ORGS", "kubeflow,kserve")
INCUBATOR_ORGS = _csv("FLO_INCUBATOR_ORGS", "kubeflow-incubator")
# Hosts whose first path segment is the owner (code hosts, container registries).
OWNER_PATH_HOSTS = _csv("FLO_OWNER_PATH_HOSTS", "github.com,raw.githubusercontent.com,gitlab.com,ghcr.io,quay.io")
_PRIVATE_SUFFIXES = (".local", ".svc", ".internal", ".localhost", ".cluster.local")


def _org_source(org: str) -> str:
    org = org.lower()
    if org in TRUST_ORGS:
        return "official"
    return "incubator" if org in INCUBATOR_ORGS else "third-party"


def provenance(url: str, publisher: str | None = None) -> dict[str, str]:
    """{"source": official|incubator|third-party|unverified, "publisher": ...}. A stated publisher never
    upgrades a URL whose host already shows its owner."""
    u = urlparse(url or "")
    host = (u.hostname or "").lower()
    parts = [p for p in (u.path or "").split("/") if p]
    if any(host == d or host.endswith("." + d) for d in TRUST_DOMAINS):
        return {"source": "official", "publisher": host}
    if host.endswith(".github.io"):
        return {"source": _org_source(host[: -len(".github.io")]), "publisher": host}
    if host in OWNER_PATH_HOSTS and parts:
        return {"source": _org_source(parts[0]), "publisher": f"{host}/{parts[0].lower()}"}
    if publisher and publisher.strip():
        return {"source": _org_source(publisher.strip()), "publisher": publisher.strip()}
    return {"source": "unverified", "publisher": host or "unknown"}


def private_host(url: str) -> bool:
    u = urlparse(url or "")
    host = (u.hostname or "").lower()
    if u.scheme not in ("http", "https") or not host or host == "localhost" or host.endswith(_PRIVATE_SUFFIXES):
        return True
    if "." not in host:
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    return not ip.is_global


def drop_rule(url: str, text: str = "") -> str | None:
    """Scope rule that rejects a web result, or None. Scope = public host and the result names a trust root."""
    if private_host(url):
        return "host_private"
    u = urlparse(url or "")
    # Search-engine SERPs echo the query, so they would pass the trust-root check.
    if (u.path or "").rstrip("/") == "/search" and "q=" in (u.query or ""):
        return "search_engine"
    if provenance(url)["source"] in ("official", "incubator"):
        return None
    hay = f"{url} {text}".lower()
    if not any(t in hay for t in TRUST_ORGS + TRUST_DOMAINS):
        return "off_topic"
    return None
