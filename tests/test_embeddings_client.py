"""Unit tests for docs-agent-mcp/mcp-server/embeddings_client.py."""

import sys
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "docs-agent-mcp" / "mcp-server"))

import embeddings_client  # noqa: E402
import flo_tracing  # noqa: E402


def _mock_response(payload, *, status_error=None):
    resp = MagicMock()
    resp.json.return_value = payload
    if status_error is not None:
        resp.raise_for_status.side_effect = status_error
    else:
        resp.raise_for_status.return_value = None
    return resp


def test_embed_texts_empty_input_skips_http(monkeypatch):
    monkeypatch.delenv("EMBEDDINGS_URL", raising=False)
    post = MagicMock()
    monkeypatch.setattr(embeddings_client.requests, "post", post)

    assert embeddings_client.embed_texts([]) == []
    post.assert_not_called()


@pytest.mark.parametrize("env_value", [None, "", "   "])
def test_embed_texts_requires_embeddings_url(monkeypatch, env_value):
    if env_value is None:
        monkeypatch.delenv("EMBEDDINGS_URL", raising=False)
    else:
        monkeypatch.setenv("EMBEDDINGS_URL", env_value)

    with pytest.raises(ValueError, match="EMBEDDINGS_URL is not configured"):
        embeddings_client.embed_texts(["kubeflow"])


def test_embed_texts_batches_truncates_and_uses_url_override(monkeypatch):
    monkeypatch.setenv("EMBEDDINGS_URL", "http://env-tei:8080/embed")
    monkeypatch.setattr(embeddings_client, "MAX_TEI_INPUT_CHARS", 5)

    recorded = []

    def fake_post(url, *, json, headers, timeout):
        recorded.append((url, json, headers, timeout))
        return _mock_response([[float(len(t))] for t in json["inputs"]])

    monkeypatch.setattr(embeddings_client.requests, "post", fake_post)

    vectors = embeddings_client.embed_texts(
        ["abcdefgh", "xy", "123456"],
        url="  http://override-tei:8080/embed  ",
        batch_size=2,
        timeout=15,
    )

    assert vectors == [[5.0], [2.0], [5.0]]
    assert len(recorded) == 2
    assert recorded[0] == (
        "http://override-tei:8080/embed",
        {"inputs": ["abcde", "xy"]},
        {"Content-Type": "application/json"},
        15,
    )
    assert recorded[1] == (
        "http://override-tei:8080/embed",
        {"inputs": ["12345"]},
        {"Content-Type": "application/json"},
        15,
    )


def test_embed_texts_clamps_non_positive_batch_size(monkeypatch):
    monkeypatch.setenv("EMBEDDINGS_URL", "http://tei:8080/embed")
    calls = []

    def fake_post(url, *, json, headers, timeout):
        calls.append((url, json["inputs"]))
        return _mock_response([[0.1] for _ in json["inputs"]])

    monkeypatch.setattr(embeddings_client.requests, "post", fake_post)

    vectors = embeddings_client.embed_texts(["a", "b"], batch_size=0)

    assert len(vectors) == 2
    assert calls == [
        ("http://tei:8080/embed", ["a"]),
        ("http://tei:8080/embed", ["b"]),
    ]


def test_embed_texts_propagates_http_errors(monkeypatch):
    monkeypatch.setenv("EMBEDDINGS_URL", "http://tei:8080/embed")
    http_err = requests.HTTPError("503 Service Unavailable")
    monkeypatch.setattr(
        embeddings_client.requests,
        "post",
        MagicMock(return_value=_mock_response([], status_error=http_err)),
    )

    with pytest.raises(requests.HTTPError, match="503"):
        embeddings_client.embed_texts(["kubeflow"])


@pytest.mark.parametrize(
    "network_err",
    [
        requests.Timeout("request timed out"),
        requests.ConnectionError("connection refused"),
    ],
)
def test_embed_texts_propagates_network_errors(monkeypatch, network_err):
    monkeypatch.setenv("EMBEDDINGS_URL", "http://tei:8080/embed")
    monkeypatch.setattr(
        embeddings_client.requests,
        "post",
        MagicMock(side_effect=network_err),
    )

    with pytest.raises(type(network_err)):
        embeddings_client.embed_texts(["kubeflow"])


@pytest.mark.parametrize("bad_payload", [{"error": "bad"}, [[0.1, 0.2]]])
def test_embed_texts_rejects_malformed_or_mismatched_payload(monkeypatch, bad_payload):
    monkeypatch.setenv("EMBEDDINGS_URL", "http://tei:8080/embed")
    monkeypatch.setattr(
        embeddings_client.requests,
        "post",
        MagicMock(return_value=_mock_response(bad_payload)),
    )

    with pytest.raises(RuntimeError, match="vectors for batch of 2"):
        embeddings_client.embed_texts(["first", "second"])


def test_embed_query_returns_single_vector_and_traces_dimension(monkeypatch):
    monkeypatch.setenv("EMBEDDINGS_URL", "http://tei:8080/embed")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-test")

    traced = []

    class Obs:
        def update(self, output):
            traced[-1]["output"] = output

    @contextmanager
    def fake_observe(as_type, name, input, **extra):
        traced.append({"type": as_type, "name": name, "input": input, "extra": extra})
        yield Obs()

    monkeypatch.setattr(flo_tracing, "_observe", fake_observe)
    monkeypatch.setattr(
        embeddings_client.requests,
        "post",
        MagicMock(return_value=_mock_response([[0.1, 0.2, 0.3]])),
    )

    vec = embeddings_client.embed_query("what is kserve?", timeout=10)

    assert vec == [0.1, 0.2, 0.3]
    assert len(traced) == 1
    assert traced[0]["type"] == "embedding"
    assert traced[0]["name"] == "embed_query"
    assert traced[0]["input"] == {"query": "what is kserve?"}
    assert traced[0]["output"] == {"dimension": 3}
