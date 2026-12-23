"""Embedding response validation in the issues and code KFP components.

The chunk_and_embed_* steps are self-contained KFP components, so they are
loaded from the pipeline files with a minimal kfp stub and exercised against
fake TEI HTTP responses.
"""

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import requests

PIPELINES_DIR = Path(__file__).resolve().parents[1] / "docs-agent-mcp" / "pipelines"


class _Subscriptable:
    def __class_getitem__(cls, item):
        return cls


def _fake_kfp_modules():
    def component(*args, **kwargs):
        return lambda func: SimpleNamespace(python_func=func)

    def pipeline(*args, **kwargs):
        return lambda func: func

    dsl = ModuleType("kfp.dsl")
    dsl.component = component
    dsl.pipeline = pipeline
    dsl.Input = dsl.Output = _Subscriptable
    dsl.Dataset = object
    dsl.__all__ = []
    kfp = ModuleType("kfp")
    kfp.dsl = dsl
    kfp.kubernetes = ModuleType("kfp.kubernetes")
    kfp.compiler = ModuleType("kfp.compiler")
    return {"kfp": kfp, "kfp.dsl": dsl, "kfp.kubernetes": kfp.kubernetes, "kfp.compiler": kfp.compiler}


def _load_pipeline(file_name, monkeypatch):
    for name, module in _fake_kfp_modules().items():
        monkeypatch.setitem(sys.modules, name, module)
    for path in (PIPELINES_DIR, PIPELINES_DIR / "utils"):
        monkeypatch.syspath_prepend(str(path))
    spec = importlib.util.spec_from_file_location(
        f"embed_val_{file_name.replace('-', '_')[:-3]}", PIPELINES_DIR / file_name
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _make_issue_lines():
    return [
        {
            "repo_name": "kubeflow/sdk",
            "issue_number": i,
            "title": f"Issue {i}",
            "url": f"https://github.com/kubeflow/sdk/issues/{i}",
            "issue_state": "open",
            "issue_labels": "kind/bug",
            "body": f"Body text for issue {i}.",
            "comments": [],
        }
        for i in (1, 2)
    ]


def _make_code_lines():
    return [
        {
            "repo": "kubeflow/sdk",
            "path": f"examples/example_{i}.yaml",
            "file_name": f"example_{i}.yaml",
            "citation_url": f"https://github.com/kubeflow/sdk/blob/main/examples/example_{i}.yaml",
            "content": f"apiVersion: v1\nkind: ConfigMap\nmetadata:\n  name: cm-{i}\n",
        }
        for i in (1, 2)
    ]


def _run_component(kind, monkeypatch, tmp_path, payload):
    in_path = tmp_path / "input.jsonl"
    out_path = tmp_path / "embedded.jsonl"

    class FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return payload

    monkeypatch.setattr(requests, "post", lambda *args, **kwargs: FakeResponse())

    if kind == "issues":
        in_path.write_text("\n".join(json.dumps(row) for row in _make_issue_lines()) + "\n", encoding="utf-8")
        fn = _load_pipeline("issues-pipeline.py", monkeypatch).chunk_and_embed_issues.python_func
        fn(
            issues_data=SimpleNamespace(path=str(in_path)),
            chunk_size=1000,
            chunk_overlap=100,
            embeddings_service_url="http://embeddings.test/embed",
            embedding_batch_size=2,
            embedded_data=SimpleNamespace(path=str(out_path)),
        )
    else:
        in_path.write_text("\n".join(json.dumps(row) for row in _make_code_lines()) + "\n", encoding="utf-8")
        fn = _load_pipeline("code-pipeline.py", monkeypatch).chunk_and_embed_code.python_func
        fn(
            code_data=SimpleNamespace(path=str(in_path)),
            chunk_size=1000,
            chunk_overlap=100,
            exclude_resource_kinds="",
            embeddings_service_url="http://embeddings.test/embed",
            embedding_batch_size=2,
            embedded_data=SimpleNamespace(path=str(out_path)),
        )

    return out_path


EXPECTED_DIM = 768
VEC_A = [0.1] * EXPECTED_DIM
VEC_B = [0.2] * EXPECTED_DIM


@pytest.mark.parametrize("kind", ["issues", "code"])
def test_matching_vectors_write_embedded_jsonl(kind, monkeypatch, tmp_path):
    out_path = _run_component(kind, monkeypatch, tmp_path, [VEC_A, VEC_B])

    rows = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines()]
    assert [row["embedding"] for row in rows] == [VEC_A, VEC_B]


@pytest.mark.parametrize("kind", ["issues", "code"])
@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        ([VEC_A], "batch size 2: got 1"),
        ([VEC_A, VEC_B, [0.3] * EXPECTED_DIM], "batch size 2: got 3"),
        ({"error": "overloaded"}, "batch size 2: got dict"),
    ],
)
def test_unexpected_payload_raises_without_writing_output(kind, payload, expected, monkeypatch, tmp_path):
    out_path = tmp_path / "embedded.jsonl"
    with pytest.raises(RuntimeError, match=expected):
        _run_component(kind, monkeypatch, tmp_path, payload)

    assert not out_path.exists()


@pytest.mark.parametrize("kind", ["issues", "code"])
@pytest.mark.parametrize(
    "payload",
    [
        [VEC_A, []],
        [VEC_A, None],
        [0.1, 0.2],
    ],
)
def test_invalid_vector_element_raises_without_writing_output(kind, payload, monkeypatch, tmp_path):
    out_path = tmp_path / "embedded.jsonl"
    with pytest.raises(RuntimeError, match="invalid vector"):
        _run_component(kind, monkeypatch, tmp_path, payload)

    assert not out_path.exists()


@pytest.mark.parametrize("kind", ["issues", "code"])
@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        ([[0.1] * 384, [0.2] * 384], "384-dim vector at index 0; expected 768"),
        ([VEC_A, [0.2] * 384], "384-dim vector at index 1; expected 768"),
    ],
)
def test_wrong_embedding_dim_raises_without_writing_output(kind, payload, expected, monkeypatch, tmp_path):
    out_path = tmp_path / "embedded.jsonl"
    with pytest.raises(RuntimeError, match=expected):
        _run_component(kind, monkeypatch, tmp_path, payload)

    assert not out_path.exists()
