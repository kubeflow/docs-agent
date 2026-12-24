"""Render the actual release with independent Research, web and decision switches."""

import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

CHART = Path(__file__).resolve().parents[2] / "docs-agent-mcp/charts/docs-agent"
pytestmark = pytest.mark.skipif(not shutil.which("helm"), reason="requires Helm")


def render(*settings, strings=()):
    cmd = ["helm", "template", "flo", str(CHART), "--namespace", "docs-agent-preview"]
    for setting in settings:
        cmd.extend(["--set", setting])
    for setting in strings:
        cmd.extend(["--set-string", setting])
    result = subprocess.run(cmd, capture_output=True, encoding="utf8", check=True)
    return {
        (r["kind"], r["metadata"]["name"]): r["spec"] for r in yaml.safe_load_all(result.stdout) if r and "spec" in r
    }


def test_baseline():
    baseline = render()
    assert ("Deployment", "flo-proxy") not in baseline
    assert ("Agent", "flo-research") not in baseline
    assert ("Agent", "kubeflow-docs-agent") in baseline


@pytest.mark.parametrize("enabled", ["true", "false"])
@pytest.mark.parametrize("web", ["true", "false"])
def test_release(enabled, web):
    objects = render(
        "research.enabled=true",
        "research.image=flo:test",
        "research.webImage=flo-web:test",
        "research.searchUrl=http://search.example:8080",
        f"research.enableDecisions={enabled}",
        f"kagent.webMcp.enabled={web}",
    )
    assert (("Deployment", "flo-decision") in objects) == (enabled == "true")
    assert (("Deployment", "flo-web-mcp") in objects) == (web == "true")
    env = objects["Deployment", "flo-proxy"]["template"]["spec"]["containers"][0]["env"]
    assert next(v["value"] for v in env if v["name"] == "ENABLE_DECISIONS") == enabled
    orch = objects["Agent", "flo-research"]["declarative"]
    assert objects["ModelConfig", orch["modelConfig"]]["openAI"]["baseUrl"] == "http://flo-proxy:8080/v1"
    assert len(orch["tools"]) == 3 + int(web == "true")
    for tool in orch["tools"]:
        agent = tool["agent"]
        assert agent["namespace"] == "docs-agent-preview"
        worker = objects["Agent", agent["name"]]["declarative"]
        assert worker["modelConfig"] == "flo-worker" and worker["systemMessage"].strip()
        assert ("RemoteMCPServer", worker["tools"][0]["mcpServer"]["name"]) in objects


@pytest.mark.parametrize(
    "bad",
    [
        "kagent.agents.docsWorker.systemMessageFile=files/absent.txt",
        "kagent.agents.docsWorker.enabled=false",
        "kagent.agents.docsWorker.modelConfig=flo-research-model",
        "research.enableDecisions=unexpected",
        "research.enableDecisions=true,research.decisionTimeoutSeconds=0",
        "research.enableDecisions=true,research.decisionTimeoutSeconds=31",
        "kagent.agents.research.modelConfig=flo-worker",
        "research.upstream=",
        "research.upstream=   ",
        "research.upstream=http://generator/v1",
        "research.upstream=http://flo-proxy.docs-agent.svc:8080",
        "kagent.webMcp.enabled=true,research.webImage=flo-web:test,research.searchUrl=   ",
        "kagent.webMcp.enabled=true,research.webImage=flo-web:test",
    ],
)
def test_bad_config_rejected(bad):
    with pytest.raises(subprocess.CalledProcessError):
        render("research.enabled=true", "research.image=flo:test", bad)


@pytest.mark.parametrize(
    "key",
    [
        "research.enabled",
        "research.enableDecisions",
        "kagent.enabled",
        "kagent.webMcp.enabled",
        "kagent.agents.docsWorker.enabled",
        "kagent.agents.research.enabled",
    ],
)
def test_quoted_false_is_never_an_opt_in(key):
    with pytest.raises(subprocess.CalledProcessError) as exc:
        render(
            "research.enabled=true",
            "research.image=flo:test",
            "research.webImage=flo-web:test",
            "research.searchUrl=http://search.example:8080",
            strings=[f"{key}=false"],
        )
    assert f"{key} must be boolean" in exc.value.stderr


@pytest.mark.parametrize(
    "settings, message",
    [
        (
            "kagent.models[0].name=flo-worker,kagent.models[0].baseUrl=http://flo-proxy:8080/v1",
            "flo-worker must connect directly to the generator",
        ),
        ("kagent.models[0].name=flo-research-model", "duplicate model configuration flo-research-model"),
    ],
)
def test_invalid_research_model_paths(settings, message):
    with pytest.raises(subprocess.CalledProcessError) as exc:
        render("research.enabled=true", "research.image=flo:test", settings)
    assert message in exc.value.stderr


def test_direct_indexed_search_preserves_web_gate():
    objects = render("research.enabled=true", "research.image=flo:test", "research.directIndexedSearch=true")
    tools = objects["Agent", "flo-research"]["declarative"]["tools"]
    assert len(tools) == 1
    assert set(tools[0]["mcpServer"]["toolNames"]) == {"flo_docs_worker", "flo_code_worker", "flo_issues_worker"}
    assert ("Agent", "flo-web-worker") not in objects


def test_direct_search_cannot_restore_removed_worker_permission():
    with pytest.raises(subprocess.CalledProcessError) as err:
        render(
            "research.enabled=true",
            "research.image=flo:test",
            "research.directIndexedSearch=true",
            "kagent.agents.docsWorker.toolNames[0]=unrelated",
        )
    assert "direct indexed search requires" in err.value.stderr
