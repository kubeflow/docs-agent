"""Tests for code and manifest chunking utilities."""

import base64
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import re
import types


PIPELINES_DIR = Path(__file__).parent.parent / "docs-agent-mcp" / "pipelines"
sys.path.insert(0, str(PIPELINES_DIR))
# Shared helpers moved to pipelines/utils/ (the pipelines add it to sys.path the same way).
sys.path.insert(0, str(PIPELINES_DIR / "utils"))

from code_utils import chunk_code_file, parse_json_file, parse_python_ast, parse_yaml_documents


def load_code_pipeline_module():
    """Load the hyphenated pipeline module so component python funcs are testable."""
    pytest.importorskip("kfp", reason="pipeline component tests require the KFP SDK")
    pipeline_path = PIPELINES_DIR / "code-pipeline.py"
    spec = importlib.util.spec_from_file_location("code_pipeline", pipeline_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload
        self.status_code = 200
        self.headers = {}

    def json(self):
        return self.payload

    def raise_for_status(self):
        return None


def test_code_pipeline_preserves_github_canonical_citation_url(monkeypatch, tmp_path):
    """Katib's master branch URL must survive download and chunking unchanged."""
    module = load_code_pipeline_module()
    source_url = "https://github.com/kubeflow/katib/blob/master/examples/v1beta1/hp-tuning/random.yaml"
    contents_url = "https://api.github.com/repos/kubeflow/katib/contents/examples/v1beta1/hp-tuning"
    file_api_url = "https://api.github.com/repos/kubeflow/katib/contents/random.yaml"
    yaml_text = "apiVersion: kubeflow.org/v1beta1\nkind: Experiment\nmetadata:\n  name: random\n"

    def fake_get(url, params=None, headers=None):
        if url == contents_url:
            return FakeResponse(
                [
                    {
                        "type": "file",
                        "name": "random.yaml",
                        "path": "examples/v1beta1/hp-tuning/random.yaml",
                        "url": file_api_url,
                        "html_url": source_url,
                    }
                ]
            )
        if url == file_api_url:
            return FakeResponse(
                {
                    "content": base64.b64encode(yaml_text.encode()).decode(),
                    "html_url": source_url,
                }
            )
        raise AssertionError(f"Unexpected GitHub URL: {url}")

    monkeypatch.setattr("requests.get", fake_get)
    downloaded_path = tmp_path / "downloaded.jsonl"
    module.download_github_code.python_func(
        repos="kubeflow/katib",
        directory_paths="examples/v1beta1/hp-tuning",
        file_extensions="yaml,yml",
        github_token="test-token",
        code_data=SimpleNamespace(path=str(downloaded_path)),
    )

    downloaded = json.loads(downloaded_path.read_text())
    assert downloaded["citation_url"] == source_url

    monkeypatch.setattr("requests.post", lambda *args, **kwargs: FakeResponse([[0.1, 0.2]]))
    embedded_path = tmp_path / "embedded.jsonl"
    module.chunk_and_embed_code.python_func(
        code_data=SimpleNamespace(path=str(downloaded_path)),
        chunk_size=1000,
        chunk_overlap=100,
        exclude_resource_kinds="CustomResourceDefinition",
        embeddings_service_url="http://embeddings.test/embed",
        embedding_batch_size=8,
        embedded_data=SimpleNamespace(path=str(embedded_path)),
    )

    embedded = json.loads(embedded_path.read_text())
    assert embedded["citation_url"] == source_url


def test_compiled_code_pipeline_injects_required_secrets(tmp_path):
    """Compilation must fail closed rather than silently omit Milvus auth."""
    module = load_code_pipeline_module()
    compiled_path = tmp_path / "code_rag_pipeline.yaml"

    module.kfp.compiler.Compiler().compile(
        pipeline_func=module.code_rag_pipeline,
        package_path=str(compiled_path),
    )

    compiled = compiled_path.read_text()
    assert "milvus-auth" in compiled
    assert "MILVUS_PASSWORD" in compiled
    assert "github-pat" in compiled


class TestParseYamlDocuments:
    """Tests for Kubernetes YAML-aware chunking."""

    def test_extracts_metadata_from_multi_document_yaml(self):
        content = """apiVersion: apps/v1
kind: Deployment
metadata:
  name: ml-pipeline
  namespace: kubeflow
---
apiVersion: v1
kind: Service
metadata:
  name: ml-pipeline
"""

        chunks = parse_yaml_documents(content, "apps/pipeline/deployment.yaml")

        assert len(chunks) == 2
        assert chunks[0]["resource_kind"] == "Deployment"
        assert chunks[0]["resource_name"] == "ml-pipeline"
        assert chunks[0]["resource_namespace"] == "kubeflow"
        assert chunks[0]["file_type"] == "yaml"
        assert chunks[1]["resource_kind"] == "Service"

    def test_marks_kustomization_files(self):
        content = """apiVersion: kustomize.config.k8s.io/v1beta1
kind: Kustomization
resources:
  - deployment.yaml
"""

        chunks = parse_yaml_documents(content, "apps/pipeline/kustomization.yaml")

        assert len(chunks) == 1
        assert chunks[0]["file_type"] == "kustomize"
        assert chunks[0]["resource_kind"] == "Kustomization"

    def test_invalid_yaml_falls_back_to_text_chunk(self):
        content = """apiVersion: v1
kind: ConfigMap
metadata:
  name: {{ .Values.name }}
data:
  value: [unterminated
"""

        chunks = parse_yaml_documents(content, "templates/configmap.yaml")

        assert len(chunks) == 1
        assert chunks[0]["content"] == content.strip()
        assert chunks[0]["resource_kind"] == ""
        assert chunks[0]["file_type"] == "yaml"


class TestParsePythonAst:
    """Tests for Python AST-aware chunking."""

    def test_extracts_header_classes_functions_and_async_functions(self):
        content = '''"""Module docs."""
import os

CONSTANT = "value"

@decorator
def build_pipeline(name):
    return name

class PipelineCompiler:
    def compile(self):
        return True

async def run_pipeline():
    return "done"
'''

        chunks = parse_python_ast(content, "sdk/compiler.py")

        kinds_and_names = [(chunk["resource_kind"], chunk["resource_name"]) for chunk in chunks]
        assert kinds_and_names == [
            ("module_header", "compiler.py"),
            ("function", "build_pipeline"),
            ("class", "PipelineCompiler"),
            ("async_function", "run_pipeline"),
        ]
        assert chunks[1]["content"].startswith("@decorator")
        assert chunks[1]["file_type"] == "python"

    def test_returns_module_chunk_when_no_top_level_defs(self):
        content = "PIPELINE_ROOT = '/tmp/pipeline'\nDEFAULT_TIMEOUT = 30\n"

        chunks = parse_python_ast(content, "settings.py")

        assert len(chunks) == 1
        assert chunks[0]["resource_kind"] == "module"
        assert chunks[0]["resource_name"] == "settings.py"

    def test_syntax_error_returns_whole_file(self):
        content = "def broken(:\n    pass\n"

        chunks = parse_python_ast(content, "broken.py")

        assert len(chunks) == 1
        assert chunks[0]["content"] == content
        assert chunks[0]["resource_kind"] == ""
        assert chunks[0]["file_type"] == "python"


class TestChunkCodeFile:
    """Tests for file type routing and oversized chunk behavior."""

    def test_json_file_is_indexed_as_single_chunk(self):
        content = '{"name": "docs-agent", "private": true}'

        chunks = parse_json_file(content, "package.json")

        assert chunks == [
            {
                "content": content,
                "resource_kind": "",
                "resource_name": "package.json",
                "resource_namespace": "",
                "file_type": "json",
            }
        ]

    def test_generic_file_uses_text_fallback(self):
        content = "FROM python:3.11-slim\nRUN echo hello\n"

        chunks = chunk_code_file(content, "Dockerfile")

        assert len(chunks) == 1
        assert chunks[0]["resource_name"] == "Dockerfile"
        assert chunks[0]["file_type"] == "text"

    def test_oversized_yaml_subchunks_preserve_metadata(self):
        content = (
            "apiVersion: v1\n"
            "kind: ConfigMap\n"
            "metadata:\n"
            "  name: large-config\n"
            "  namespace: kubeflow\n"
            "data:\n"
            f"  body: {'value ' * 120}\n"
        )

        chunks = chunk_code_file(content, "manifests/configmap.yaml", chunk_size=120, chunk_overlap=10)

        assert len(chunks) > 1
        for chunk in chunks:
            assert chunk["resource_kind"] == "ConfigMap"
            assert chunk["resource_name"] == "large-config"
            assert chunk["resource_namespace"] == "kubeflow"
            assert chunk["file_type"] == "yaml"


class FailingResponse:
    status_code = 500
    headers = {}

    def json(self):
        return {"message": "boom"}


def test_code_download_fails_rather_than_writing_a_partial_dataset(monkeypatch, tmp_path):
    """A failed file download must abort the crawl: pruning stale chunks is
    only safe on a complete crawl."""
    module = load_code_pipeline_module()
    contents_url = "https://api.github.com/repos/kubeflow/test/contents/applications"
    file_api_url = "https://api.github.com/repos/kubeflow/test/contents/applications/a.yaml"

    def fake_get(url, params=None, headers=None):
        if url == contents_url:
            return FakeResponse(
                [
                    {
                        "type": "file",
                        "name": "a.yaml",
                        "path": "applications/a.yaml",
                        "url": file_api_url,
                        "html_url": "https://github.com/kubeflow/test/blob/main/applications/a.yaml",
                    }
                ]
            )
        if url == file_api_url:
            return FailingResponse()
        raise AssertionError(f"Unexpected GitHub URL: {url}")

    monkeypatch.setattr("requests.get", fake_get)
    downloaded_path = tmp_path / "downloaded.jsonl"

    with pytest.raises(RuntimeError, match="Code download incomplete"):
        module.download_github_code.python_func(
            repos="kubeflow/test",
            directory_paths="applications",
            file_extensions="yaml,yml",
            github_token="test-token",
            code_data=SimpleNamespace(path=str(downloaded_path)),
        )
    assert not downloaded_path.exists()


def make_fake_pymilvus(indexed_ids):
    """A minimal in-memory stand-in for the pymilvus ORM API the store step uses."""
    state = {"ids": set(indexed_ids), "deleted_exprs": [], "inserted": []}

    class FakeCollection:
        description = "RAG collection (v=1)"
        indexes = [object()]

        def __init__(self, name, schema=None):
            pass

        def load(self):
            pass

        def flush(self):
            pass

        def has_index(self):
            return True

        def create_index(self, *args, **kwargs):
            pass

        @property
        def num_entities(self):
            return len(state["inserted"])

        def query(self, expr=None, output_fields=None, limit=None, offset=0, **kwargs):
            if " like " in expr:
                prefix = expr.split('"')[1].rstrip("%")
                matched = sorted(uid for uid in state["ids"] if uid.startswith(prefix))
                rows = [{"file_unique_id": uid} for uid in matched]
            else:
                wanted = set(re.findall(r'"([^"]+)"', expr))
                rows = [{"id": index} for index, uid in enumerate(sorted(state["ids"] & wanted))]
            start = offset or 0
            return rows[start : start + limit] if limit else rows[start:]

        def delete(self, expr):
            state["deleted_exprs"].append(expr)
            for uid in re.findall(r'"([^"]+)"', expr):
                state["ids"].discard(uid)

        def insert(self, batch):
            state["inserted"].extend(batch)

    module = types.ModuleType("pymilvus")
    module.connections = SimpleNamespace(connect=lambda *args, **kwargs: None)
    module.utility = SimpleNamespace(has_collection=lambda name: True)
    module.FieldSchema = lambda **kwargs: kwargs
    module.CollectionSchema = lambda fields, description: description
    module.DataType = SimpleNamespace(INT64=1, VARCHAR=2, FLOAT_VECTOR=3)
    module.Collection = FakeCollection
    return module, state


def write_embedded(path, repo, file_paths):
    lines = []
    for file_path in file_paths:
        lines.append(
            json.dumps(
                {
                    "file_unique_id": f"{repo}:{file_path}",
                    "repo_name": repo,
                    "file_path": file_path,
                    "file_name": file_path.rsplit("/", 1)[-1],
                    "citation_url": "https://example.com/file",
                    "chunk_index": 0,
                    "content_text": "content",
                    "embedding": [0.1, 0.2],
                }
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_store_code_milvus_prunes_removed_files(monkeypatch, tmp_path):
    module = load_code_pipeline_module()
    repo = "kubeflow/community-distribution"
    current = [f"applications/{name}.yaml" for name in ("a", "b", "c", "d", "e")]
    indexed = {f"{repo}:{path}" for path in current}
    indexed.add(f"{repo}:applications/removed.yaml")
    indexed.add("kubeflow/other:applications/kept.yaml")
    fake_pymilvus, state = make_fake_pymilvus(indexed)
    monkeypatch.setitem(sys.modules, "pymilvus", fake_pymilvus)
    monkeypatch.setenv("MILVUS_PASSWORD", "test-password")

    embedded_path = tmp_path / "embedded.jsonl"
    write_embedded(embedded_path, repo, current)
    module.store_code_milvus.python_func(
        embedded_data=SimpleNamespace(path=str(embedded_path)),
        milvus_host="milvus.test",
        milvus_port="19530",
        collection_name="code_rag",
        repos=repo,
        directory_paths="applications",
        prune_removed=True,
    )

    deleted_exprs = " ".join(state["deleted_exprs"])
    assert f"{repo}:applications/removed.yaml" in deleted_exprs
    assert "kubeflow/other:applications/kept.yaml" not in deleted_exprs
    assert f"{repo}:applications/removed.yaml" not in state["ids"]
    assert "kubeflow/other:applications/kept.yaml" in state["ids"]
    assert len(state["inserted"]) == len(current)


def test_store_code_milvus_refuses_to_prune_when_most_files_are_missing(monkeypatch, tmp_path):
    module = load_code_pipeline_module()
    repo = "kubeflow/community-distribution"
    indexed = {f"{repo}:applications/a.yaml", f"{repo}:applications/removed.yaml"}
    fake_pymilvus, state = make_fake_pymilvus(indexed)
    monkeypatch.setitem(sys.modules, "pymilvus", fake_pymilvus)
    monkeypatch.setenv("MILVUS_PASSWORD", "test-password")

    embedded_path = tmp_path / "embedded.jsonl"
    write_embedded(embedded_path, repo, ["applications/a.yaml"])

    with pytest.raises(RuntimeError, match="Refusing to prune 1 of 2"):
        module.store_code_milvus.python_func(
            embedded_data=SimpleNamespace(path=str(embedded_path)),
            milvus_host="milvus.test",
            milvus_port="19530",
            collection_name="code_rag",
            repos=repo,
            directory_paths="applications",
            prune_removed=True,
        )
    assert state["deleted_exprs"] == []
    assert state["inserted"] == []
