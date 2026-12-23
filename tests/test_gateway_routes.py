"""Verify the complete public path set from the rendered Istio gateway."""

import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

CHART = Path(__file__).resolve().parents[1] / "docs-agent-mcp" / "charts" / "gateway-guardrails"
PUBLIC_AGENTS = {"kubeflow-docs-agent", "kubeflow-docs-agent-think", "kubeflow-debug-agent", "flo-research"}


@pytest.mark.skipif(not shutil.which("helm"), reason="Helm is required to render gateway routes")
@pytest.mark.parametrize("namespace", ["docs-agent", "custom-agent-namespace"])
def test_public_paths_are_exact_and_namespace_scoped(namespace):
    manifest = subprocess.check_output(
        [
            "helm",
            "template",
            "gateway-guardrails",
            str(CHART),
            "--set",
            f"namespaces.docsAgent={namespace},domain=agent.example.org,gateway.tls.acme.createIssuer=false",
            "--set",
            "feedback.enabled=true",
        ]
    )
    resources = [doc for doc in yaml.safe_load_all(manifest) if doc]
    service = next(doc for doc in resources if doc["kind"] == "VirtualService")
    routes = {route["name"]: route for route in service["spec"]["http"]}
    expected = {
        f"{prefix}/{namespace}/{agent}{suffix}"
        for prefix in ("/api/a2a", "/a2a")
        for agent in PUBLIC_AGENTS
        for suffix in ("", "/", "/.well-known/agent.json", "/.well-known/agent-card.json")
    }
    # Reject any new catch-all, worker, admin endpoint or cross-namespace route.
    assert set(routes) == {"session-issuer", "feedback", "agent-stream"}
    paths = {}
    for name, route in routes.items():
        paths[name] = set()
        for match in route["match"]:
            assert match["port"] == 443
            assert set(match["uri"]) == {"exact"}
            paths[name].add(match["uri"]["exact"])
    assert paths["agent-stream"] == expected
    assert paths["session-issuer"] == {"/api/session", "/.well-known/jwks.json"}
    assert paths["feedback"] == {"/api/feedback"}
