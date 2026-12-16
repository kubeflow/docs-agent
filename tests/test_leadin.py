"""Tests for attaching code chunks to retrieved lead-in sentences."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "docs-agent-mcp" / "mcp-server"))

import leadin  # noqa: E402


def hit(doc, idx, text):
    return {"id": f"{doc}-{idx}", "entity": {"document_id": doc, "chunk_index": idx, "content_text": text}}


CODE = "```python\nfrom kfp import compiler\n\ncompiler.Compiler().compile(p, 'p.yaml')\n```"


def test_attaches_next_code_chunk_to_lead_in():
    hits = [hit("compile.md", 3, "Compile > Basics\n\nCompile the pipeline with the Compiler:")]
    calls = []

    def fetch(keys):
        calls.append(keys)
        return {("compile.md", 4): CODE}

    out = leadin.attach_lead_in_code(hits, fetch)
    assert calls == [[("compile.md", 4)]]
    assert out[0]["entity"]["content_text"].endswith(CODE)
    assert hits[0]["entity"]["content_text"].endswith("Compiler:")  # input not mutated


def test_skips_when_next_chunk_is_not_code():
    hits = [hit("a.md", 0, "Steps:")]
    out = leadin.attach_lead_in_code(hits, lambda keys: {("a.md", 1): "1. Do this. 2. Do that."})
    assert out[0]["entity"]["content_text"] == "Steps:"


def test_skips_when_code_chunk_already_in_hits():
    hits = [hit("a.md", 0, "Run:"), hit("a.md", 1, "```bash\nls\n```")]
    calls = []
    out = leadin.attach_lead_in_code(hits, lambda keys: calls.append(keys) or {})
    assert calls == []
    assert out == hits


def test_no_fetch_when_no_lead_ins():
    hits = [hit("a.md", 0, "Plain prose."), {"entity": {"content_text": "no ids:"}}]
    calls = []
    out = leadin.attach_lead_in_code(hits, lambda keys: calls.append(keys) or {})
    assert calls == [] and out == hits


def test_one_fetch_for_several_lead_ins():
    hits = [hit("a.md", 0, "Run:"), hit("b.md", 5, "Then:")]
    calls = []

    def fetch(keys):
        calls.append(keys)
        return {("a.md", 1): "```bash\nls\n```", ("b.md", 6): "```bash\npwd\n```"}

    out = leadin.attach_lead_in_code(hits, fetch)
    assert len(calls) == 1
    assert "ls" in out[0]["entity"]["content_text"] and "pwd" in out[1]["entity"]["content_text"]


def test_code_chunk_with_breadcrumb_line_is_detected():
    assert leadin.looks_like_code("Install > Set up\n\n```bash\napt-get update\n```")
    assert not leadin.looks_like_code("Install > Set up\n\nSome prose here.")


def test_milvus_filter_escapes_quotes():
    f = leadin.milvus_filter([('we"ird.md', 2), ("a.md", 1)])
    assert f == '(document_id == "we\\"ird.md" and chunk_index == 2) or (document_id == "a.md" and chunk_index == 1)'


def test_fetch_chunks_queries_milvus_once(monkeypatch):
    from unittest.mock import MagicMock

    sys.modules.setdefault("pymilvus", MagicMock())
    import milvus_search

    fake = MagicMock()
    fake.query.return_value = [{"document_id": "a.md", "chunk_index": 1, "content_text": "```bash\nls\n```"}]
    monkeypatch.setattr(milvus_search, "client", fake)
    monkeypatch.setattr(milvus_search, "connect", lambda: None)

    out = milvus_search.fetch_chunks("docs", [("a.md", 1)])
    assert out == {("a.md", 1): "```bash\nls\n```"}
    assert fake.query.call_count == 1
    assert fake.query.call_args.kwargs["filter"] == '(document_id == "a.md" and chunk_index == 1)'


def test_lead_in_detection_ignores_markdown_wrapping():
    assert leadin.is_lead_in("Run the following command:")
    assert leadin.is_lead_in("**Example Configuration:**")
    assert leadin.is_lead_in("Install the stable release: `v0.19.0`")
    assert leadin.is_lead_in("**Install the release: `v0.19.0`**")
    assert not leadin.is_lead_in("This is a normal sentence.")
    assert not leadin.is_lead_in("Use the `kfp` package.")


def test_server_keeps_hits_and_reports_attach_failure(monkeypatch):
    from unittest.mock import MagicMock

    sys.modules.setdefault("pymilvus", MagicMock())
    import milvus_search
    import server

    def boom(collection, keys):
        raise RuntimeError("milvus down")

    monkeypatch.setattr(milvus_search, "fetch_chunks", boom)
    hits = [hit("a.md", 0, "Run:")]
    out, error = server._attach_lead_in_code(hits)
    assert out == hits
    assert error == "failed: RuntimeError"
