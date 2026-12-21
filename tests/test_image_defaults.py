"""Default images must name a tag CI publishes: a short commit SHA, never `latest`."""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
# CI (oke-cicd.yaml) pushes these images only as <repo>:<short sha>.
SHA_TAGGED = re.compile(r"ghcr\.io/kubeflow/(?:mcp-kubeflow-docs|kubeflow-session-issuer|docs-rag-ingest):([^\s\"'@]+)")
FILES = [
    "docs-agent-mcp/charts/gateway-guardrails/values.yaml",
    "docs-agent-mcp/terraform/gateway_guardrails.tf",
    "docs-agent-mcp/manifests/mcp-server/mcp-server.yaml",
    "docs-agent-mcp/pipelines/kubeflow-pipeline.py",
]

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("path", FILES)
def test_default_image_tags_are_short_shas(path):
    tags = SHA_TAGGED.findall((ROOT / path).read_text())
    assert tags, f"no CI image reference found in {path}"
    for tag in tags:
        assert re.fullmatch(r"[0-9a-f]{7}", tag), f"{path}: tag {tag!r} is not a short commit SHA"


def test_docs_agent_chart_default_tag_is_short_sha():
    values = (ROOT / "docs-agent-mcp/charts/docs-agent/values.yaml").read_text()
    tag = re.search(r"repository: ghcr\.io/kubeflow/mcp-kubeflow-docs\n(?:\s*#.*\n)*\s*tag: (\S+)", values)
    assert tag and re.fullmatch(r"[0-9a-f]{7}", tag.group(1)), "mcp.image.tag default is not a short commit SHA"
