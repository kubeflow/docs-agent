import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "docs-agent-mcp" / "mcp-server"))

import embeddings_client  # noqa: E402


@pytest.mark.parametrize("payload", [[None], [[]], [["a"]]])
def test_embed_texts_rejects_invalid_vectors(monkeypatch, payload):
    response = MagicMock()
    response.json.return_value = payload
    monkeypatch.setattr(embeddings_client.requests, "post", lambda *args, **kwargs: response)

    with pytest.raises(RuntimeError, match="invalid vector"):
        embeddings_client.embed_texts(["q"], url="http://fake/embed")
