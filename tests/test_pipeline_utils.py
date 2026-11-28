"""Tests for pipeline utility functions and component logic."""

import sys
from pathlib import Path

# Add pipelines directory to path
PIPELINES_DIR = Path(__file__).parent.parent / "docs-agent-mcp" / "pipelines"
sys.path.insert(0, str(PIPELINES_DIR))
# Shared helpers moved to pipelines/utils/ (the pipelines add it to sys.path the same way).
sys.path.insert(0, str(PIPELINES_DIR / "utils"))

from utils import (
    DEFAULT_DOCS_MAX_TEI_CHARS,
    MAX_TEI_INPUT_CHARS,
    clean_content,
    embed_texts,
    resolve_github_token,
    truncate_for_tei,
)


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
    def test_defaults_keep_mpnet_safe_limits(self):
        assert DEFAULT_DOCS_MAX_TEI_CHARS == 600
        assert MAX_TEI_INPUT_CHARS == 1000

    def test_truncates_long_text_to_default_and_custom_limit(self):
        long = "word " * 500
        assert len(truncate_for_tei(long)) == 1000
        assert len(truncate_for_tei(long, max_chars=1400)) == 1400


class TestEmbedTexts:
    def test_batches_requests(self, monkeypatch):
        calls = []

        class FakeResponse:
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

        sent.clear()
        embed_texts([long], "http://embeddings/embed", batch_size=1, max_chars=1400)
        assert len(sent[0]) == 1400


class TestEmbedQuery:
    def test_embed_query_default_no_prefix_and_mpnet_limit(self, monkeypatch):
        mcp_dir = Path(__file__).parent.parent / "docs-agent-mcp" / "mcp-server"
        sys.path.insert(0, str(mcp_dir))
        import embeddings_client

        sent = []

        class FakeResponse:
            def raise_for_status(self):
                pass

            def json(self):
                return [[0.1] * 768]

        def fake_post(url, json, headers, timeout):
            sent.extend(json["inputs"])
            return FakeResponse()

        assert embeddings_client.MAX_TEI_INPUT_CHARS == 1000
        monkeypatch.setenv("EMBEDDINGS_URL", "http://fake-tei/embed")
        monkeypatch.setattr(embeddings_client, "BGE_QUERY_PREFIX", "")
        monkeypatch.setattr(embeddings_client.requests, "post", fake_post)

        embeddings_client.embed_query("how to tune katib")
        assert sent[0] == "how to tune katib"

        sent.clear()
        embeddings_client.embed_query("x" * 2000)
        assert len(sent[0]) == 1000

    def test_embed_query_prepends_bge_prefix_and_respects_configured_limit(self, monkeypatch):
        mcp_dir = Path(__file__).parent.parent / "docs-agent-mcp" / "mcp-server"
        sys.path.insert(0, str(mcp_dir))
        import embeddings_client

        sent = []

        class FakeResponse:
            def raise_for_status(self):
                pass

            def json(self):
                return [[0.1] * 768]

        def fake_post(url, json, headers, timeout):
            sent.extend(json["inputs"])
            return FakeResponse()

        monkeypatch.setenv("EMBEDDINGS_URL", "http://fake-tei/embed")
        monkeypatch.setattr(embeddings_client, "MAX_TEI_INPUT_CHARS", 1400)
        monkeypatch.setattr(
            embeddings_client,
            "BGE_QUERY_PREFIX",
            "Represent this sentence for searching relevant passages: ",
        )
        monkeypatch.setattr(embeddings_client.requests, "post", fake_post)

        embeddings_client.embed_query("how to tune katib")
        assert sent[0] == ("Represent this sentence for searching relevant passages: how to tune katib")

        sent.clear()
        embeddings_client.embed_query("x" * 2000)
        assert len(sent[0]) == 1400
