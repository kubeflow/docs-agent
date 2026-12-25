"""Tests for reranker_client and compressor."""

from unittest.mock import patch, MagicMock
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "docs-agent-mcp" / "mcp-server"))

import reranker_client
import compressor


def test_reranker_client_reranks_hits():
    hits = [
        {"entity": {"content_text": "doc1"}},
        {"entity": {"content_text": "doc2"}},
    ]
    with patch("reranker_client.requests.post") as mock_post:
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = [
            {"index": 1, "score": 0.9},
            {"index": 0, "score": 0.1},
        ]
        mock_post.return_value = mock_response

        with patch.dict("os.environ", {"RERANKER_URL": "http://mock"}):
            reranked = reranker_client.rerank_hits("query", hits)

        assert len(reranked) == 2
        assert reranked[0]["entity"]["content_text"] == "doc2"
        assert reranked[1]["entity"]["content_text"] == "doc1"
        assert reranked[0]["distance"] == 0.9
        assert reranked[1]["distance"] == 0.1
        assert reranked[0]["reranked"] is True


def test_reranker_client_bypasses_if_no_url():
    hits = [{"entity": {"content_text": "doc1"}}]
    with patch.dict("os.environ", {"RERANKER_URL": ""}):
        reranked = reranker_client.rerank_hits("query", hits)
        assert reranked == hits


def test_compressor_compresses_hits_lexically():
    hits = [
        {
            "entity": {
                "content_text": (
                    "KServe is a standard Model Inference Platform on Kubernetes. "
                    "Unrelated boilerplate sentence that should be discarded when budget is tight. "
                    "An InferenceService defines Predictor, Transformer, and Explainer components."
                )
            }
        },
    ]
    # Query mentions InferenceService components
    query = "What is an InferenceService and its Predictor?"
    max_chars = 180  # Enough for intro + target sentence, but not boilerplate

    compressed = compressor.compress_hits(query, hits, max_chars)

    assert len(compressed) == 1
    content = compressed[0]["entity"]["content_text"]
    assert "KServe is a standard Model Inference Platform" in content  # Lead anchor
    assert "InferenceService defines Predictor" in content
    assert "Unrelated boilerplate sentence" not in content


def test_compressor_preserves_atomic_code_blocks():
    yaml_code = "```yaml\napiVersion: serving.kserve.io/v1beta1\nkind: InferenceService\nspec:\n  predictor:\n    model:\n      modelFormat:\n        name: sklearn\n```"
    hits = [
        {
            "entity": {
                "content_text": (
                    "Here is the manifest for serving an sklearn model with KServe.\n\n"
                    f"{yaml_code}\n\n"
                    "Some trailing notes that can be dropped if context budget is exceeded."
                )
            }
        }
    ]
    query = "InferenceService sklearn YAML manifest"
    max_chars = len(yaml_code) + 80

    compressed = compressor.compress_hits(query, hits, max_chars)

    assert len(compressed) == 1
    content = compressed[0]["entity"]["content_text"]
    # The entire code block must remain intact without broken lines or regex mutilation
    assert yaml_code in content


def test_compressor_budget_prevents_document_starvation():
    hits = [
        {
            "entity": {
                "content_text": ("Doc 1 has a very long explanation about Kubeflow Pipelines architecture. " * 10)
            }
        },
        {
            "entity": {
                "content_text": (
                    "Doc 2 explains external MySQL configuration. "
                    "Set external mysql secret credentials in the ml-pipeline config."
                )
            }
        },
    ]
    query = "How to configure external MySQL in Pipelines?"
    max_chars = 400

    compressed = compressor.compress_hits(query, hits, max_chars)

    # Both documents must be represented in compressed output (no starvation)
    assert len(compressed) == 2
    assert "Doc 1" in compressed[0]["entity"]["content_text"]
    assert "external MySQL" in compressed[1]["entity"]["content_text"]


def test_compressor_passes_through_when_under_budget():
    hits = [
        {"entity": {"content_text": "Short hit 1."}},
        {"entity": {"content_text": "Short hit 2."}},
    ]
    # Total chars is ~26, budget is 500
    compressed = compressor.compress_hits("query", hits, 500)
    assert compressed == hits


def test_compressor_bypasses_if_no_hits():
    compressed = compressor.compress_hits("query", [], 100)
    assert compressed == []


def test_compressor_bypasses_if_max_chars_zero():
    hits = [{"entity": {"content_text": "doc1"}}]
    compressed = compressor.compress_hits("query", hits, 0)
    assert compressed == hits


def test_wrapped_list_item_stays_one_block():
    text = (
        "- **parallelTrialCount**: The maximum number of HP sets that Katib\n"
        "  should train in parallel. The default value is 3.\n"
    )
    blocks = compressor._split_into_blocks(text)
    assert any("Katib should train in parallel. The default value is 3." in b for b in blocks)


def test_wrapped_sentence_is_not_cut():
    text = (
        "Katib searches the latest reported\n`accuracy` metrics for each Trial. Check the\nmetrics strategies example."
    )
    assert compressor._split_into_blocks(text) == [
        "Katib searches the latest reported `accuracy` metrics for each Trial.",
        "Check the metrics strategies example.",
    ]


def test_allocate_budgets_never_negative_or_over_cap():
    # Regression: the per-hit floor must not push any budget negative or the
    # total above max_chars, even when many hits compete for a modest budget
    # (i.e. top_k * floor > max_chars).
    for n, max_chars in [(12, 1000), (20, 1500), (8, 500), (20, 4000), (3, 50)]:
        budgets = compressor._allocate_budgets([{}] * n, max_chars)
        assert len(budgets) == n
        assert all(b >= 0 for b in budgets), (n, max_chars, budgets)
        assert sum(budgets) <= max_chars, (n, max_chars, budgets)


def test_compressor_respects_budget_with_many_hits():
    # Regression: with many hits and a modest cap the assembled output must stay
    # within max_chars. Previously the top-ranked hit received a negative budget
    # and the joined output overshot the cap it exists to enforce.
    hits = [
        {
            "entity": {
                "content_text": (
                    f"Section {i}. Kubeflow Pipelines orchestrates ML workflows on "
                    f"Kubernetes. Paragraph {i} covers deployment, scaling and serving. "
                )
                * 2
            }
        }
        for i in range(12)
    ]
    max_chars = 1000
    compressed = compressor.compress_hits("kubeflow pipelines serving", hits, max_chars)
    total = sum(len(h["entity"]["content_text"]) for h in compressed)
    assert total <= max_chars, total


def test_compressor_skips_oversized_atomic_code_block():
    oversized_code = "```python\n" + ("print('oversized')\n" * 80) + "```"
    hits = [{"entity": {"content_text": f"Intro sentence about the requested example.\n\n{oversized_code}"}}]
    max_chars = 120

    compressed = compressor.compress_hits("python example", hits, max_chars)

    assert sum(len(hit["entity"]["content_text"]) for hit in compressed) <= max_chars
    assert all(oversized_code not in hit["entity"]["content_text"] for hit in compressed)


def test_compressor_skips_oversized_atomic_table():
    oversized_table = "| col | value |\n| --- | --- |\n" + "| item | " + ("x" * 40) + " |\n" * 20
    hits = [{"entity": {"content_text": f"Intro sentence about a table.\n\n{oversized_table}"}}]
    max_chars = 100

    compressed = compressor.compress_hits("table values", hits, max_chars)

    assert sum(len(hit["entity"]["content_text"]) for hit in compressed) <= max_chars
    assert all(oversized_table not in hit["entity"]["content_text"] for hit in compressed)


def test_compressor_truncates_top_hit_code_block_at_line_boundary():
    oversized_code = "```yaml\n" + ("key: value\n" * 80) + "```"
    hits = [{"entity": {"content_text": oversized_code}}]
    max_chars = 120

    compressed = compressor.compress_hits("yaml example", hits, max_chars)

    text = compressed[0]["entity"]["content_text"]
    assert len(text) <= max_chars
    assert text.startswith("```yaml\n") and text.endswith("\n```")
    assert all(line == "key: value" for line in text.split("\n")[1:-1])


def test_compressor_drops_lower_ranked_hit_when_every_block_is_oversized():
    oversized_code = "```python\n" + ("print('oversized')\n" * 80) + "```"
    small = "Short answer about the requested example."
    hits = [{"entity": {"content_text": small}}, {"entity": {"content_text": oversized_code}}]

    compressed = compressor.compress_hits("python example", hits, 120)

    assert [hit["entity"]["content_text"] for hit in compressed] == [small]


def test_compressor_passes_budget_of_dropped_hit_to_next_hit():
    oversized_code = "```python\n" + ("print('oversized')\n" * 80) + "```"
    small = "Short answer about the requested example."
    hits = [
        {"entity": {"content_text": small}},
        {"entity": {"content_text": oversized_code}},
        {"entity": {"content_text": small}},
    ]

    compressed = compressor.compress_hits("python example", hits, 200)

    assert [hit["entity"]["content_text"] for hit in compressed] == [small, small]
