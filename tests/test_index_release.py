"""Check the Helm -> KFP -> Terraform contract without applying any resources."""

import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1] / "docs-agent-mcp"
CHART = ROOT / "charts/docs-agent"
sys.path.insert(0, str(ROOT / "pipelines"))

import ingest_schedule  # noqa: E402
from repo_catalog import repositories  # noqa: E402


def test_no_credentials_in_run_parameters(tmp_path):
    path = tmp_path / "config.json"
    job = dict(name="code", pipeline="code", cron="0 0 3 * * *", arguments={"github_token": "fake"})
    config = {"schedules": [job]}
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="secret references"):
        ingest_schedule.load_config(path)
    with pytest.raises(ValueError, match="secret references"):
        ingest_schedule.run_once(None, config, "code", {"Github_Pat": "fake"})


@pytest.mark.skipif(not shutil.which("helm"), reason="helm required for rendering")
def test_rendered_index_contract(tmp_path, monkeypatch):
    cmd = ["helm", "template", "test", str(CHART), "--set", "ingest.enabled=true,mcp.image.tag=abc1234"]
    objects = list(yaml.safe_load_all(subprocess.check_output(cmd)))
    configs = {o["metadata"]["name"]: o["data"] for o in objects if o and o["kind"] == "ConfigMap"}
    config = configs["mcp-server-config"]
    assert config["ISSUES_COLLECTION_NAME"] == "issues_rag"
    assert config["ISSUES_SEARCH_MODE"] == "dense"
    assert config["CODE_COLLECTION_NAME"] == "code_rag"
    assert config["ISSUE_CONTEXT_TOKENS"] == "2500"
    path = tmp_path / "schedules.json"
    path.write_text(configs["test-ingest-schedules"]["schedules.json"])
    schedules = ingest_schedule.load_config(path)
    assert schedules["preserveExisting"] is False
    assert {j["name"] for j in schedules["schedules"]} == {"code", "issues", "docs-website", "docs-distribution"}
    assert subprocess.run(cmd + ["--set", "mcp.config.issueMaxThreads=0"], capture_output=True).returncode != 0


def test_compiled_schedule_inputs_and_pvc(tmp_path, monkeypatch):
    pytest.importorskip("kfp")
    pytest.importorskip("kfp.kubernetes")
    tf = (ROOT / "terraform/kubeflow_pipelines.tf").read_text()
    claim = re.search(r'name\s*=\s*"(flo-ingest-state)"', tf).group(1)
    image = "localhost/ingest:abc1234"
    monkeypatch.setenv("DOCS_INGEST_IMAGE", image)
    schedules = yaml.safe_load((CHART / "values.yaml").read_text())["ingest"]["schedules"]
    for key in ("code", "issues", "docs"):
        raw = Path(ingest_schedule.compile_pipeline(key, str(tmp_path))).read_text()
        spec = next(yaml.safe_load_all(raw))
        params = spec["root"]["inputDefinitions"]["parameters"]
        for job in schedules:
            if job["pipeline"] == key:
                assert job["arguments"].keys() <= params.keys()
        assert image in raw and "github-pat" in raw and "github_token" not in params
        if key != "docs":
            assert claim in raw and "/state" in raw and "milvus-auth" in raw
            assert all(name in raw for name in repositories(key))
            assert "repo" in params
