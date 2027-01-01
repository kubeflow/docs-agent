"""Tests for pipeline utility functions and component logic."""

import sys
from pathlib import Path

# Add pipelines directory to path
PIPELINES_DIR = Path(__file__).parent.parent / "docs-agent-mcp" / "pipelines"
sys.path.insert(0, str(PIPELINES_DIR))
# Shared helpers moved to pipelines/utils/ (the pipelines add it to sys.path the same way).
sys.path.insert(0, str(PIPELINES_DIR / "utils"))

from utils import clean_content, embed_texts, resolve_github_token, truncate_for_tei


class TestResolveGithubToken:
    """Tests for resolve_github_token."""

    def test_prefers_explicit_parameter(self, monkeypatch):
        monkeypatch.setenv("Github_Pat", "env-pat")
        monkeypatch.setenv("GITHUB_TOKEN", "fallback")
        assert resolve_github_token("param-pat") == "param-pat"

    def test_falls_back_to_github_pat_env(self, monkeypatch):
        monkeypatch.setenv("Github_Pat", "env-pat")
        monkeypatch.setenv("GITHUB_TOKEN", "fallback")
        assert resolve_github_token("") == "env-pat"

    def test_falls_back_to_github_token_env(self, monkeypatch):
        monkeypatch.delenv("Github_Pat", raising=False)
        monkeypatch.setenv("GITHUB_TOKEN", "fallback")
        assert resolve_github_token("") == "fallback"

    def test_returns_empty_when_unset(self, monkeypatch):
        monkeypatch.delenv("Github_Pat", raising=False)
        monkeypatch.delenv("GITHUB_TOKEN", raising=False)
        assert resolve_github_token("") == ""
        assert resolve_github_token("   ") == ""


class TestCleanContent:
    """Tests for the clean_content utility function."""

    def test_removes_yaml_frontmatter(self):
        """Should remove --- delimited YAML frontmatter."""
        content = "---\ntitle: Test\ndate: 2026-01-01\n---\n\nActual content here."
        result = clean_content(content)
        assert "title:" not in result
        assert "Actual content here." in result

    def test_removes_toml_frontmatter(self):
        """Should remove +++ delimited TOML frontmatter."""
        content = "+++\ntitle = 'Test'\n+++\n\nActual content here."
        result = clean_content(content)
        assert "title =" not in result
        assert "Actual content here." in result

    def test_removes_hugo_template_syntax(self):
        """Should remove {{ ... }} Hugo template expressions."""
        content = 'Install with {{ .Get "name" }} command. Then run it.'
        result = clean_content(content)
        assert "{{" not in result
        assert "Install with" in result
        assert "command" in result

    def test_removes_html_comments(self):
        """Should remove <!-- ... --> HTML comments."""
        content = "Before <!-- this is a comment --> After"
        result = clean_content(content)
        assert "this is a comment" not in result
        assert "Before" in result
        assert "After" in result

    def test_removes_html_tags(self):
        """Should remove HTML tags but keep their text content."""
        content = "<div class='main'><p>Hello <strong>world</strong></p></div>"
        result = clean_content(content)
        assert "<div" not in result
        assert "<p>" not in result
        assert "Hello" in result
        assert "world" in result

    def test_removes_navigation_artifacts(self):
        """Should remove navigation/menu text artifacts."""
        content = "Get Started with Kubeflow. Home Menu Navigation overview."
        result = clean_content(content)
        assert "Get Started" not in result
        assert "Menu" not in result
        assert "Navigation" not in result
        assert "Kubeflow" in result

    def test_removes_urls(self):
        """Should remove HTTP/HTTPS URLs."""
        content = "Visit https://kubeflow.org/docs for more info."
        result = clean_content(content)
        assert "https://kubeflow.org" not in result
        assert "Visit" in result
        assert "for more info." in result

    def test_converts_markdown_links_to_text(self):
        """Should convert [text](url) markdown links to just text."""
        content = "See [the documentation](https://kubeflow.org/docs) for details."
        result = clean_content(content)
        assert "the documentation" in result
        assert "(https://kubeflow.org/docs)" not in result

    def test_normalizes_whitespace(self):
        """Should collapse multiple spaces into single space."""
        content = "Hello    world     test"
        result = clean_content(content)
        assert "  " not in result
        assert "Hello world test" in result

    def test_strips_leading_trailing_whitespace(self):
        """Should strip leading and trailing whitespace."""
        content = "   Hello world   "
        result = clean_content(content)
        assert result == "Hello world"

    def test_returns_empty_for_frontmatter_only(self):
        """Content that is only frontmatter should return empty string."""
        content = "---\ntitle: Nothing\ndate: 2026-01-01\n---"
        result = clean_content(content)
        assert result == ""

    def test_preserves_meaningful_content(self):
        """Should not remove meaningful documentation content."""
        content = (
            "Kubeflow Pipelines is a platform for building and deploying "
            "portable, scalable ML workflows based on Docker containers."
        )
        result = clean_content(content)
        assert "Kubeflow Pipelines" in result
        assert "ML workflows" in result
        assert "Docker containers" in result

    def test_handles_multiline_html_comment(self):
        """Should remove HTML comments that span multiple lines."""
        content = "Before\n<!--\nThis is a\nmulti-line comment\n-->\nAfter"
        result = clean_content(content)
        assert "multi-line comment" not in result
        assert "Before" in result
        assert "After" in result

    def test_handles_multiline_hugo_template(self):
        """Should remove Hugo templates that span multiple lines."""
        content = "Before {{ if .IsHome }}\nstuff\n{{ end }} After"
        result = clean_content(content)
        assert "{{ if" not in result
        assert "{{ end }}" not in result

    def test_real_world_kubeflow_doc_snippet(self):
        """Test with a realistic Kubeflow documentation snippet."""
        content = """---
title: KServe Overview
description: Overview of KServe
weight: 1
---

<!-- This is auto-generated -->

<div class="section-index">

## What is KServe?

[KServe](https://kserve.github.io/website/) enables serverless inference
on Kubernetes. Visit https://kubeflow.org/docs/external-add-ons/kserve/
for more details.

{{ partial "section-index.html" . }}

</div>
"""
        result = clean_content(content)
        assert "title:" not in result
        assert "auto-generated" not in result
        assert "section-index" not in result
        assert "KServe" in result
        assert "serverless inference" in result
        assert "Kubernetes" in result


class TestCleanContentEdgeCases:
    """Edge cases for content cleaning."""

    def test_empty_string(self):
        """Should handle empty string input."""
        assert clean_content("") == ""

    def test_whitespace_only(self):
        """Should handle whitespace-only input."""
        assert clean_content("   \n\n  \t  ") == ""

    def test_no_cleaning_needed(self):
        """Plain text should pass through with minimal changes."""
        content = "Simple plain text with no special formatting."
        result = clean_content(content)
        assert result == content

    def test_nested_html_tags(self):
        """Should handle deeply nested HTML tags."""
        content = "<div><div><div><span>Deep content</span></div></div></div>"
        result = clean_content(content)
        assert "Deep content" in result
        assert "<" not in result


class TestTruncateForTei:
    def test_truncates_long_text(self):
        long = "word " * 500
        assert len(truncate_for_tei(long)) == 1000


class TestEmbedTexts:
    def test_batches_requests(self, monkeypatch):
        calls = []

        class FakeResponse:
            status_code = 200

            def raise_for_status(self):
                return None

            def json(self):
                return [[0.1, 0.2], [0.3, 0.4]]

        def fake_post(url, json, headers, timeout):
            calls.append((url, len(json["inputs"]), [len(t) for t in json["inputs"]]))
            return FakeResponse()

        monkeypatch.setattr("utils.requests.post", fake_post)

        vectors = embed_texts(["a", "b"], "http://embeddings/embed", batch_size=2)
        assert len(vectors) == 2
        assert calls[0][1] == 2

    def test_truncates_inputs_for_tei(self, monkeypatch):
        sent = []

        class FakeResponse:
            status_code = 200

            def raise_for_status(self):
                return None

            def json(self):
                return [[0.1]]

        def fake_post(url, json, headers, timeout):
            sent.extend(json["inputs"])
            return FakeResponse()

        monkeypatch.setattr("utils.requests.post", fake_post)
        long = "x" * 5000
        embed_texts([long], "http://embeddings/embed", batch_size=1)
        assert len(sent[0]) == 1000


class TestSplitCodeFence323:
    def _section(self):
        from canonical_rag_ingest import CanonicalSection

        return CanonicalSection(heading="", heading_level=0, section_path="")

    def test_long_yaml_fence_keeps_all_lines(self):
        from canonical_rag_ingest import CanonicalBlock, _chunk_block

        content = "```yaml\n" + "key: value\n" * 400 + "```"
        block = CanonicalBlock(block_type="code_fence", content=content, language="yaml")
        chunks = _chunk_block(block, self._section(), target_tokens=350, overlap_tokens=50)
        assert len(chunks) == 3
        assert all(len(text) <= 2000 for _, text, _ in chunks)
        assert all(chunk_type == "code" for chunk_type, _, _ in chunks)
        assert sum(text.count("key: value") for _, text, _ in chunks) == 400

    def test_split_preserves_nested_indentation(self):
        from canonical_rag_ingest import CanonicalBlock, _chunk_block

        content = "```yaml\n" + "a:\n  b: 1\n  c:\n    d: 2\n" * 100 + "```"
        block = CanonicalBlock(block_type="code_fence", content=content, language="yaml")
        chunks = _chunk_block(block, self._section(), target_tokens=350, overlap_tokens=50)
        joined = "\n".join(text for _, text, _ in chunks)
        assert "  b: 1" in joined
        assert "    d: 2" in joined

    def test_short_fence_unchanged(self):
        from canonical_rag_ingest import CanonicalBlock, _chunk_block

        content = "```yaml\nkey: value\n```"
        block = CanonicalBlock(block_type="code_fence", content=content, language="yaml")
        chunks = _chunk_block(block, self._section(), target_tokens=350, overlap_tokens=50)
        assert chunks == [("code", content, [])]

    def test_single_overlong_line_never_exceeds_limit(self):
        from canonical_rag_ingest import CanonicalBlock, _chunk_block

        content = "```yaml\n" + "x" * 3000 + "\n```"
        block = CanonicalBlock(block_type="code_fence", content=content, language="yaml")
        chunks = _chunk_block(block, self._section(), target_tokens=350, overlap_tokens=50)
        assert len(chunks) == 2
        assert all(len(text) <= 2000 for _, text, _ in chunks)
        assert max(len(text) for _, text, _ in chunks) == 2000
        assert sum(text.count("x") for _, text, _ in chunks) == 3000

    def test_huge_delimiters_do_not_crash(self):
        from canonical_rag_ingest import CanonicalBlock, _chunk_block

        content = "`" * 999 + "\n" + "x" * 30 + "\n" + "`" * 999
        block = CanonicalBlock(block_type="code_fence", content=content, language="")
        chunks = _chunk_block(block, self._section(), target_tokens=350, overlap_tokens=50)
        assert len(chunks) == 1
        assert all(len(text) <= 2000 for _, text, _ in chunks)

    def test_four_backtick_fence_keeps_full_closer(self):
        from canonical_rag_ingest import CanonicalBlock, _chunk_block

        content = "````\n```\n" + "a" * 1990 + "\n" + "b" * 100 + "\n```"
        block = CanonicalBlock(block_type="code_fence", content=content, language="")
        chunks = _chunk_block(block, self._section(), target_tokens=350, overlap_tokens=50)
        assert len(chunks) > 1
        assert all(text.startswith("````\n") and text.endswith("\n````") for _, text, _ in chunks)
        assert all(len(text) <= 2000 for _, text, _ in chunks)
        assert any("\n```\n" in text for _, text, _ in chunks)
        assert sum(text.count("a") for _, text, _ in chunks) == 1990
        assert sum(text.count("b") for _, text, _ in chunks) == 100

    def test_non_ascii_fence_splits_within_byte_limit(self):
        from canonical_rag_ingest import CanonicalBlock, _chunk_block

        content = "```\n" + "# 中文注释\n" * 400 + "```"
        block = CanonicalBlock(block_type="code_fence", content=content, language="")
        chunks = _chunk_block(block, self._section(), target_tokens=350, overlap_tokens=50)
        assert len(chunks) > 1
        assert all(len(text.encode("utf-8")) <= 2000 for _, text, _ in chunks)
        assert sum(text.count("# 中文注释") for _, text, _ in chunks) == 400

    def test_short_char_fence_over_byte_limit_is_split(self):
        from canonical_rag_ingest import CanonicalBlock, _chunk_block

        content = "```\n" + "# 中文注释\n" * 200 + "```"
        block = CanonicalBlock(block_type="code_fence", content=content, language="")
        chunks = _chunk_block(block, self._section(), target_tokens=350, overlap_tokens=50)
        assert len(chunks) > 1
        assert all(len(text.encode("utf-8")) <= 2000 for _, text, _ in chunks)
        assert sum(text.count("# 中文注释") for _, text, _ in chunks) == 200


class TestCodeChunkBadgeFilter323:
    def test_short_split_code_piece_is_kept(self):
        from canonical_rag_ingest import build_milvus_records

        md = "---\ntitle: Test\n---\n\n# Heading\n\n```yaml\na: 1\n" + "x" * 1990 + "\n```\n"
        records = build_milvus_records(
            {"content": md, "path": "content/en/docs/test.md", "file_name": "test.md"},
            repo_name="kubeflow/website",
            base_url="https://www.kubeflow.org",
        )
        assert any("a: 1" in r["content_text"] for r in records)
        assert all(len(r["content_text"]) <= 2000 for r in records)
