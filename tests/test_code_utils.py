"""Tests for code and manifest chunking utilities."""

import base64
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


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


@pytest.mark.parametrize(
    ("source", "expected_header", "decorator_start"),
    [
        (
            "import os\nimport sys\n\n@dsl.component\ndef my_comp(a):\n    return a + 1\n",
            "import os\nimport sys",
            "@dsl.component",
        ),
        # A single import is shorter than ten characters and must not be dropped.
        ("import os\n\n@dsl.component\ndef my_comp(a):\n    return a + 1\n", "import os", "@dsl.component"),
        # A lone CR line ending must not break the inline parser's line lookup.
        ("import os\r\r@dsl.component\rdef my_comp(a):\r    return a + 1\r", "import os", "@dsl.component"),
        # A parenthesized multiline decorator keeps its "@" line in the function chunk.
        (
            "import os\nimport sys\n\n@(\n    dsl.component\n)\ndef my_comp(a):\n    return a + 1\n",
            "import os\nimport sys",
            "@(",
        ),
    ],
)
def test_inline_code_pipeline_does_not_duplicate_first_decorator(
    monkeypatch, tmp_path, source, expected_header, decorator_start
):
    """The KFP component's inline parser must keep decorators out of the header."""
    module = load_code_pipeline_module()
    input_path = tmp_path / "code.jsonl"
    input_path.write_text(
        json.dumps(
            {
                "content": source,
                "path": "pipeline.py",
                "repo": "kubeflow/pipelines",
                "file_name": "pipeline.py",
            }
        )
        + "\n"
    )
    monkeypatch.setattr(
        "requests.post",
        lambda *args, **kwargs: FakeResponse([[0.1], [0.2]]),
    )
    output_path = tmp_path / "embedded.jsonl"

    module.chunk_and_embed_code.python_func(
        code_data=SimpleNamespace(path=str(input_path)),
        chunk_size=1000,
        chunk_overlap=100,
        exclude_resource_kinds="CustomResourceDefinition",
        embeddings_service_url="http://embeddings.test/embed",
        embedding_batch_size=8,
        embedded_data=SimpleNamespace(path=str(output_path)),
    )

    chunks = [json.loads(line) for line in output_path.read_text().splitlines()]
    header = next(chunk for chunk in chunks if chunk["resource_kind"] == "module_header")
    function = next(chunk for chunk in chunks if chunk["resource_name"] == "my_comp")
    assert header["content_text"] == expected_header
    assert "@" not in header["content_text"]
    assert function["content_text"].startswith(decorator_start)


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

    def test_decorated_first_node_not_duplicated_in_header(self):
        # Regression: the first node's decorator must belong to the function
        # chunk only. Previously the module header (which stops at the def line,
        # not the decorator line) also captured the decorator, duplicating it --
        # common for Kubeflow code using @dsl.component / @dsl.pipeline.
        content = "import os\nimport sys\n\n@dsl.component\ndef my_comp(a):\n    return a + 1\n"

        chunks = parse_python_ast(content, "pipeline.py")

        header = next(c for c in chunks if c["resource_kind"] == "module_header")
        func = next(c for c in chunks if c["resource_name"] == "my_comp")
        assert "@dsl.component" not in header["content"]
        assert header["content"] == "import os\nimport sys"
        assert func["content"].startswith("@dsl.component")

    def test_single_import_header_kept_with_decorated_first_node(self):
        # With the header boundary at the decorator line, a single import is
        # shorter than ten characters; it must still land in a chunk.
        content = "import os\n\n@deco\ndef foo():\n    pass\n"

        chunks = parse_python_ast(content, "single.py")

        header = next(c for c in chunks if c["resource_kind"] == "module_header")
        func = next(c for c in chunks if c["resource_name"] == "foo")
        assert header["content"] == "import os"
        assert func["content"].startswith("@deco")

    def test_multiline_decorator_stays_with_its_node(self):
        # decorator_list[0].lineno points at the expression, not the "@" line,
        # for a parenthesized decorator; both boundaries must use the "@" line.
        content = (
            "import os\n"
            "import sys\n"
            "\n"
            "def first(a):\n"
            "    return a\n"
            "\n"
            "@(\n"
            "    dsl.component\n"
            ")\n"
            "def second(b):\n"
            "    return b\n"
        )

        chunks = parse_python_ast(content, "multiline.py")

        first = next(c for c in chunks if c["resource_name"] == "first")
        second = next(c for c in chunks if c["resource_name"] == "second")
        assert "@(" not in first["content"]
        assert second["content"].startswith("@(")

    def test_multiline_first_decorator_not_split_into_header(self):
        content = "import os\nimport sys\n\n@(\n    dsl.component\n)\ndef my_comp(a):\n    return a + 1\n"

        chunks = parse_python_ast(content, "pipeline.py")

        header = next(c for c in chunks if c["resource_kind"] == "module_header")
        func = next(c for c in chunks if c["resource_name"] == "my_comp")
        assert header["content"] == "import os\nimport sys"
        assert func["content"].startswith("@(")

    @pytest.mark.parametrize("newline", ["\r", "\r\n"])
    def test_cr_and_crlf_line_endings(self, newline):
        # ast treats a lone CR as a line break, so line numbers must index
        # the normalized lines (a lone CR used to raise IndexError).
        content = newline.join(["import os", "", "@deco", "def foo():", "    pass", ""])

        chunks = parse_python_ast(content, "cr.py")

        header = next(c for c in chunks if c["resource_kind"] == "module_header")
        func = next(c for c in chunks if c["resource_name"] == "foo")
        assert header["content"] == "import os"
        assert func["content"] == "@deco\ndef foo():\n    pass"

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
