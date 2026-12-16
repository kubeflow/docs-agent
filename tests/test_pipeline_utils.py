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


class TestContextualRetrievalChunks:
    """Tests for contextual chunk prefixing and breadcrumbs."""

    def test_build_document_breadcrumb_from_docs_path(self):
        from canonical_rag_ingest import build_document_breadcrumb

        path = "content/en/docs/components/katib/early-stopping.md"
        breadcrumb = build_document_breadcrumb(path, title="Early Stopping")
        assert breadcrumb == "Kubeflow Documentation > Components > Katib > Early Stopping"

    def test_build_document_breadcrumb_index_page(self):
        from canonical_rag_ingest import build_document_breadcrumb

        path = "content/en/docs/components/pipelines/_index.md"
        breadcrumb = build_document_breadcrumb(path, title="Pipelines")
        assert breadcrumb == "Kubeflow Documentation > Components > Pipelines"

        overview_path = "content/en/docs/components/katib/_index.md"
        overview_crumb = build_document_breadcrumb(overview_path, title="Overview")
        assert overview_crumb == "Kubeflow Documentation > Components > Katib > Overview"

    def test_build_document_breadcrumb_fallback_title(self):
        from canonical_rag_ingest import build_document_breadcrumb

        breadcrumb = build_document_breadcrumb("custom/path.md", title="Custom Guide")
        assert breadcrumb == "Kubeflow Documentation > Custom Guide"

    def test_format_contextual_text_combines_breadcrumbs_and_content(self):
        from canonical_rag_ingest import format_contextual_text

        content = "spec.replicas specifies the number of instances."
        doc_crumb = "Kubeflow Documentation > Katib > Early Stopping"
        heading = "Configuring the Median Stopping Rule"

        contextual = format_contextual_text(
            content,
            document_breadcrumb=doc_crumb,
            section_heading=heading,
        )

        expected = (
            "Document: Kubeflow Documentation > Katib > Early Stopping\n"
            "Section: Configuring the Median Stopping Rule\n"
            "<!--kubeflow:context:end-->\n"
            "spec.replicas specifies the number of instances."
        )
        assert contextual == expected

    def test_format_contextual_text_omits_redundant_heading(self):
        from canonical_rag_ingest import format_contextual_text

        content = "Introductory text."
        doc_crumb = "Kubeflow Documentation > Overview"

        contextual = format_contextual_text(
            content,
            document_breadcrumb=doc_crumb,
            section_heading=doc_crumb,
        )
        assert "Section:" not in contextual
        assert (
            "Document: Kubeflow Documentation > Overview\n<!--kubeflow:context:end-->\nIntroductory text." == contextual
        )

    def test_format_contextual_text_respects_max_chars(self):
        from canonical_rag_ingest import MAX_CONTENT_TEXT_CHARS, format_contextual_text

        long_content = "a" * (MAX_CONTENT_TEXT_CHARS + 500)
        contextual = format_contextual_text(
            long_content,
            document_breadcrumb="Kubeflow Documentation > Long Doc",
            section_heading="Heading",
        )
        assert len(contextual) <= MAX_CONTENT_TEXT_CHARS
        assert contextual.startswith("Document:")
        assert "<!--kubeflow:context:end-->\n" in contextual

    def test_chunk_block_reserves_budget_for_breadcrumb(self):
        from canonical_rag_ingest import (
            MAX_CHUNK_BODY_CHARS,
            CanonicalBlock,
            CanonicalSection,
            _chunk_block,
        )

        yaml_lines = ["apiVersion: v1", "kind: Config", "spec:"]
        yaml_lines.extend([f"  item_{i}: value_{i}_with_padding_for_split_test" for i in range(60)])
        yaml_lines.append("  nested:")
        yaml_lines.append("    replicas: 2")
        long_code = "\n".join(yaml_lines)
        assert len(long_code) > MAX_CHUNK_BODY_CHARS

        block = CanonicalBlock(block_type="code_fence", content=long_code)
        section = CanonicalSection(
            heading="Code Header",
            heading_level=2,
            section_path="Docs > Code Header",
        )
        chunks = _chunk_block(block, section, target_tokens=350, overlap_tokens=50)

        assert len(chunks) > 1
        assert all(len(c[1]) <= MAX_CHUNK_BODY_CHARS for c in chunks)
        reconstructed = "\n".join(c[1] for c in chunks)
        assert reconstructed == long_code
        assert any("\n    replicas: 2" in c[1] or c[1].startswith("    replicas: 2") for c in chunks)

    def test_extract_clean_content_recovers_original_content(self):
        mcp_dir = Path(__file__).parent.parent / "docs-agent-mcp" / "mcp-server"
        if str(mcp_dir) not in sys.path:
            sys.path.insert(0, str(mcp_dir))
        from canonical_rag_ingest import format_contextual_text
        from citations import extract_clean_content

        original = "- Set median_stop_rule: true in the experiment spec."
        contextual = format_contextual_text(
            original,
            document_breadcrumb="Kubeflow Documentation > Katib",
            section_heading="Median Stop",
        )
        clean = extract_clean_content(contextual)
        assert clean == original

    def test_extract_clean_content_passes_through_legacy_content(self):
        mcp_dir = Path(__file__).parent.parent / "docs-agent-mcp" / "mcp-server"
        if str(mcp_dir) not in sys.path:
            sys.path.insert(0, str(mcp_dir))
        from citations import extract_clean_content

        legacy = "Some legacy content without prefix."
        assert extract_clean_content(legacy) == legacy
        assert extract_clean_content("") == ""

    def test_build_milvus_records_applies_contextual_enrichment(self):
        mcp_dir = Path(__file__).parent.parent / "docs-agent-mcp" / "mcp-server"
        if str(mcp_dir) not in sys.path:
            sys.path.insert(0, str(mcp_dir))
        from canonical_rag_ingest import build_milvus_records
        from citations import extract_clean_content

        file_data = {
            "path": "content/en/docs/components/katib/early-stopping.md",
            "file_name": "early-stopping.md",
            "content": (
                "---\n"
                "title: Early Stopping\n"
                "---\n\n"
                "## Configuring Rules\n\n"
                "Set median_stop_rule: true to stop trials early.\n"
            ),
        }
        records = build_milvus_records(
            file_data,
            repo_name="website",
            base_url="https://www.kubeflow.org/docs",
        )
        assert len(records) > 0
        first_record = records[0]
        assert "content_text" in first_record
        assert "clean_content" not in first_record
        assert first_record["content_text"].startswith(
            "Document: Kubeflow Documentation > Components > Katib > Early Stopping"
        )
        assert "Section: Configuring Rules" in first_record["content_text"]
        assert "<!--kubeflow:context:end-->" in first_record["content_text"]
        assert extract_clean_content(first_record["content_text"]) == "Set median_stop_rule: true to stop trials early."

    def test_extract_clean_content_preserves_document_and_content_text_without_sentinel(self):
        mcp_dir = Path(__file__).parent.parent / "docs-agent-mcp" / "mcp-server"
        if str(mcp_dir) not in sys.path:
            sys.path.insert(0, str(mcp_dir))
        from citations import extract_clean_content

        prose = "Document: My CRD Schema\n\nContent:\nSet replicas: 3."
        assert extract_clean_content(prose) == prose

    def test_format_contextual_text_caps_header_and_preserves_max_body(self):
        from canonical_rag_ingest import (
            CONTEXT_DELIMITER,
            MAX_BREADCRUMB_HEADER_CHARS,
            MAX_CHUNK_BODY_CHARS,
            MAX_CONTENT_TEXT_CHARS,
            format_contextual_text,
        )

        long_breadcrumb = "Kubeflow Documentation > " + ("Very Long Component Name > " * 12)
        long_heading = "Very Detailed Section Title " * 10
        body = "b" * MAX_CHUNK_BODY_CHARS

        contextual = format_contextual_text(
            body,
            document_breadcrumb=long_breadcrumb,
            section_heading=long_heading,
        )

        assert len(contextual) <= MAX_CONTENT_TEXT_CHARS
        assert CONTEXT_DELIMITER in contextual
        header, extracted_body = contextual.split(CONTEXT_DELIMITER, 1)
        assert len(header) + len(CONTEXT_DELIMITER) <= MAX_BREADCRUMB_HEADER_CHARS
        assert extracted_body == body

    def test_strip_context_delimiter_removes_sentinel_only(self):
        from canonical_rag_ingest import format_contextual_text, strip_context_delimiter

        contextual = format_contextual_text(
            "spec.replicas sets instances.",
            document_breadcrumb="Kubeflow Documentation > Katib",
            section_heading="Replicas",
        )
        stripped = strip_context_delimiter(contextual)
        assert "<!--kubeflow:context:end-->" not in stripped
        assert "Document: Kubeflow Documentation > Katib" in stripped
        assert "Section: Replicas" in stripped
        assert "spec.replicas sets instances." in stripped
        assert strip_context_delimiter("Plain text without sentinel") == "Plain text without sentinel"

    def test_embed_chunk_records_strips_sentinel_before_embed_texts(self, monkeypatch):
        from unittest.mock import MagicMock

        monkeypatch.setitem(sys.modules, "pymilvus", MagicMock())
        sys.modules.pop("milvus_store", None)
        import milvus_store

        captured = []

        def fake_embed_texts(texts, url, batch_size=8):
            captured.extend(texts)
            return [[0.1] * 768 for _ in texts]

        monkeypatch.setattr(milvus_store, "embed_texts", fake_embed_texts)

        records = [
            {
                "content_text": (
                    "Document: Kubeflow Documentation > Katib\n"
                    "Section: Early Stopping\n"
                    "<!--kubeflow:context:end-->\n"
                    "Set median_stop_rule: true."
                )
            }
        ]
        result = milvus_store.embed_chunk_records(
            records,
            embeddings_service_url="http://embeddings/embed",
        )

        assert len(captured) == 1
        assert "<!--kubeflow:context:end-->" not in captured[0]
        assert "Document: Kubeflow Documentation > Katib" in captured[0]
        assert "Set median_stop_rule: true." in captured[0]
        assert "<!--kubeflow:context:end-->" in result[0]["content_text"]

    def test_chunk_canonical_document_rewraps_split_code_fences(self):
        mcp_dir = Path(__file__).parent.parent / "docs-agent-mcp" / "mcp-server"
        if str(mcp_dir) not in sys.path:
            sys.path.insert(0, str(mcp_dir))
        import compressor
        from canonical_rag_ingest import (
            MAX_CHUNK_BODY_CHARS,
            chunk_canonical_document,
            parse_canonical_document,
        )

        yaml_lines = ["apiVersion: apps/v1", "kind: Deployment", "spec:"]
        yaml_lines.extend([f"  item_{i}: value_{i}_with_padding_for_fence_split_test" for i in range(60)])
        yaml_lines.append("  template:")
        yaml_lines.append("    replicas: 2")
        inner_yaml = "\n".join(yaml_lines)
        markdown = f"---\ntitle: Manifest Guide\n---\n\n## Example\n\n```yaml\n{inner_yaml}\n```\n"

        parsed = parse_canonical_document(markdown)
        chunks = chunk_canonical_document(parsed)

        assert len(chunks) > 1
        unwrapped_parts = []
        for chunk in chunks:
            body = chunk["content_text"]
            assert chunk["chunk_type"] == "code"
            assert len(body) <= MAX_CHUNK_BODY_CHARS
            assert body.startswith("```yaml\n")
            assert body.endswith("\n```")
            assert compressor.CODE_BLOCK_RE.fullmatch(body) is not None
            unwrapped_parts.append(body[len("```yaml\n") : -len("\n```")])

        assert "\n".join(unwrapped_parts) == inner_yaml

    def test_split_code_fence_handles_tilde_unclosed_and_compressor(self):
        mcp_dir = Path(__file__).parent.parent / "docs-agent-mcp" / "mcp-server"
        if str(mcp_dir) not in sys.path:
            sys.path.insert(0, str(mcp_dir))
        import compressor
        from canonical_rag_ingest import (
            MAX_CHUNK_BODY_CHARS,
            MAX_CONTENT_TEXT_CHARS,
            _split_code_fence,
            build_milvus_records,
        )

        short_fence = "```yaml\nkey: val\n```"
        assert _split_code_fence(short_fence, MAX_CHUNK_BODY_CHARS) == [short_fence]

        tilde_inner = "\n".join([f"  line_{i}: value_{i}_padding_text" for i in range(70)])
        tilde_fence = f"~~~yaml\n{tilde_inner}\n~~~"
        tilde_pieces = _split_code_fence(tilde_fence, MAX_CHUNK_BODY_CHARS)
        assert len(tilde_pieces) > 1
        assert all(
            len(p) <= MAX_CHUNK_BODY_CHARS
            and p.startswith("~~~yaml\n")
            and p.endswith("\n~~~")
            and compressor.CODE_BLOCK_RE.fullmatch(p) is not None
            for p in tilde_pieces
        )
        assert "\n".join(p[len("~~~yaml\n") : -len("\n~~~")] for p in tilde_pieces) == tilde_inner

        unclosed_inner = "\n".join(
            [f"  field_{i}: value_{i}_padding_text" for i in range(70)] + ["  final_line: preserved"]
        )
        unclosed_fence = f"```yaml\n{unclosed_inner}"
        unclosed_pieces = _split_code_fence(unclosed_fence, MAX_CHUNK_BODY_CHARS)
        assert len(unclosed_pieces) > 1
        assert all(p.startswith("```yaml\n") and p.endswith("\n```") for p in unclosed_pieces)
        assert "\n".join(p[len("```yaml\n") : -len("\n```")] for p in unclosed_pieces) == unclosed_inner

        file_data = {
            "path": "content/en/docs/components/katib/manifest.md",
            "file_name": "manifest.md",
            "content": f"---\ntitle: Manifest\n---\n\n## YAML\n\n```yaml\n{tilde_inner}\n```\n",
        }
        records = build_milvus_records(
            file_data,
            repo_name="website",
            base_url="https://www.kubeflow.org/docs",
        )
        assert len(records) > 1
        assert all(len(r["content_text"]) <= MAX_CONTENT_TEXT_CHARS for r in records)

        hits = [{"entity": {"content_text": r["content_text"]}} for r in records]
        compressed = compressor.compress_hits("line_0 yaml", hits, max_chars=2000)
        assert len(compressed) > 0
        assert "  line_0: value_0_padding_text" in compressed[0]["entity"]["content_text"]

    def test_build_milvus_records_preserves_short_split_continuations_and_prose(self):
        mcp_dir = Path(__file__).parent.parent / "docs-agent-mcp" / "mcp-server"
        if str(mcp_dir) not in sys.path:
            sys.path.insert(0, str(mcp_dir))
        from canonical_rag_ingest import (
            MAX_CHUNK_BODY_CHARS,
            build_milvus_records,
            is_badge_only_chunk,
        )
        from citations import extract_clean_content

        # Construct a >1700-char code fence whose split continuation has only 9 alnum chars.
        prefix_line = "  item: value_padding_0123456789\n"  # 33 chars
        inner_code = (prefix_line * 51) + "  replicas: 2"  # 1683 + 13 = 1696 chars (> 1692 inner_max)
        assert len(f"```\n{inner_code}\n```") > MAX_CHUNK_BODY_CHARS
        markdown = (
            "---\n"
            "title: Scaling Guide\n"
            "---\n\n"
            "[![Build](https://img.shields.io/badge/build-passing-green)](https://ci.example.com)\n\n"
            "## Set Replicas\n\n"
            "Set replicas: 2.\n\n"
            "## Manifest\n\n"
            f"```\n{inner_code}\n```\n"
        )
        records = build_milvus_records(
            {
                "path": "content/en/docs/components/katib/scaling.md",
                "file_name": "scaling.md",
                "content": markdown,
            },
            repo_name="website",
            base_url="https://www.kubeflow.org/docs",
        )

        bodies = [extract_clean_content(r["content_text"]) for r in records]
        assert "Set replicas: 2." in bodies
        code_bodies = [b for b, r in zip(bodies, records) if r["chunk_type"] == "code"]
        assert len(code_bodies) == 2
        assert code_bodies[1] == "```\n  replicas: 2\n```"
        assert not any("img.shields.io" in b or "Figure: Build" in b for b in bodies)
        assert is_badge_only_chunk("```\n  replicas: 2\n```") is False
        assert is_badge_only_chunk("Set replicas: 2.") is False
        assert is_badge_only_chunk("") is True
        assert is_badge_only_chunk("   \n\t  ") is True
        assert is_badge_only_chunk("[Figure: Build](https://ci.example.com)") is True

    def test_character_split_table_retains_column_headers(self):
        from canonical_rag_ingest import (
            MAX_CHUNK_BODY_CHARS,
            CanonicalBlock,
            CanonicalSection,
            _chunk_block,
        )

        header = "| Parameter | Description |"
        separator = "| --- | --- |"
        long_desc = " ".join(f"word{i}" for i in range(300))
        assert len(long_desc) > MAX_CHUNK_BODY_CHARS
        table_text = f"{header}\n{separator}\n| maxTrials | {long_desc} |"

        block = CanonicalBlock(block_type="table", content=table_text)
        section = CanonicalSection(heading="Params", heading_level=2, section_path="Docs > Params")
        chunks = _chunk_block(block, section, target_tokens=350, overlap_tokens=50)

        assert len(chunks) > 1
        desc_parts = []
        for chunk_type, body, _ in chunks:
            assert chunk_type == "table_row"
            assert len(body) <= MAX_CHUNK_BODY_CHARS
            assert body.startswith(f"{header}\n{separator}\n")
            row_line = body.splitlines()[-1]
            assert row_line.startswith("| maxTrials | ")
            assert row_line.endswith(" |")
            desc_parts.append(row_line[len("| maxTrials | ") : -len(" |")])
        assert " ".join(desc_parts) == long_desc

        # Also verify multi-column rows preserve all identifying cells in continuations.
        tri_header = "| Field | Type | Description |"
        tri_sep = "| --- | --- | --- |"
        tri_table = f"{tri_header}\n{tri_sep}\n| maxTrials | integer | {long_desc} |"
        tri_chunks = _chunk_block(
            CanonicalBlock(block_type="table", content=tri_table),
            section,
            target_tokens=350,
            overlap_tokens=50,
        )
        assert len(tri_chunks) > 1
        assert all(
            body.startswith(f"{tri_header}\n{tri_sep}\n| maxTrials | integer | ") and body.endswith(" |")
            for _, body, _ in tri_chunks
        )

        # Also verify multi-row grouping when target_tokens permits multiple rows > max_body_chars.
        row = "| flag | " + ("x" * 600) + " |"
        multi_table = f"{header}\n{separator}\n" + "\n".join([row, row, row])
        multi_block = CanonicalBlock(block_type="table", content=multi_table)
        multi_chunks = _chunk_block(multi_block, section, target_tokens=2000, overlap_tokens=50)
        assert len(multi_chunks) >= 2
        for chunk_type, body, _ in multi_chunks:
            assert chunk_type == "table_row"
            assert len(body) <= MAX_CHUNK_BODY_CHARS
            assert body.startswith(f"{header}\n{separator}\n")

    def test_build_milvus_records_preserves_oversized_nav_description(self):
        mcp_dir = Path(__file__).parent.parent / "docs-agent-mcp" / "mcp-server"
        if str(mcp_dir) not in sys.path:
            sys.path.insert(0, str(mcp_dir))
        from canonical_rag_ingest import MAX_CONTENT_TEXT_CHARS, build_milvus_records
        from citations import extract_clean_content

        tail_marker = "final navigation sentence preserved intact."
        description = ("Overview sentence for the section. " * 55) + tail_marker
        assert len(description) > 1800

        records = build_milvus_records(
            {
                "path": "content/en/docs/components/katib/_index.md",
                "file_name": "_index.md",
                "content": f'---\ntitle: Katib\ndescription: "{description}"\n---\n',
            },
            repo_name="website",
            base_url="https://www.kubeflow.org/docs",
        )

        assert len(records) >= 2
        assert all(r["chunk_type"] == "nav" for r in records)
        assert all(len(r["content_text"]) <= MAX_CONTENT_TEXT_CHARS for r in records)
        combined = " ".join(extract_clean_content(r["content_text"]) for r in records)
        assert tail_marker in combined

    def test_tilde_fence_with_literal_backticks_stays_intact_through_compressor(self):
        mcp_dir = Path(__file__).parent.parent / "docs-agent-mcp" / "mcp-server"
        if str(mcp_dir) not in sys.path:
            sys.path.insert(0, str(mcp_dir))
        import compressor
        from canonical_rag_ingest import MAX_CHUNK_BODY_CHARS, build_milvus_records
        from citations import extract_clean_content

        inner_lines = [
            "Example markdown snippet:",
            "",
            "```yaml",
            "apiVersion: apps/v1",
            "kind: Deployment",
            "spec:",
            "  replicas: 3",
            "```",
            "",
        ]
        inner_lines.extend([f"Additional line {i} with padding text for tilde split." for i in range(45)])
        inner_md = "\n".join(inner_lines)
        assert len(inner_md) > MAX_CHUNK_BODY_CHARS

        records = build_milvus_records(
            {
                "path": "content/en/docs/components/katib/nested-fences.md",
                "file_name": "nested-fences.md",
                "content": f"---\ntitle: Nested Fences\n---\n\n## Tutorial\n\n~~~markdown\n{inner_md}\n~~~\n",
            },
            repo_name="website",
            base_url="https://www.kubeflow.org/docs",
        )

        assert len(records) > 1
        bodies = [extract_clean_content(r["content_text"]) for r in records]
        assert all(body.startswith("~~~markdown\n") and body.endswith("\n~~~") for body in bodies)
        assert all(compressor.CODE_BLOCK_RE.fullmatch(body) is not None for body in bodies)
        assert "\n".join(body[len("~~~markdown\n") : -len("\n~~~")] for body in bodies) == inner_md

        hits = [{"entity": {"content_text": r["content_text"]}} for r in records]
        compressed = compressor.compress_hits("Deployment replicas yaml", hits, max_chars=2200)
        assert len(compressed) > 0
        assert (
            "```yaml\napiVersion: apps/v1\nkind: Deployment\nspec:\n  replicas: 3\n```"
            in (compressed[0]["entity"]["content_text"])
        )

    def test_plain_readme_uses_resolved_h1_title_for_breadcrumb_and_skips_redundant_section(self):
        mcp_dir = Path(__file__).parent.parent / "docs-agent-mcp" / "mcp-server"
        if str(mcp_dir) not in sys.path:
            sys.path.insert(0, str(mcp_dir))
        from canonical_rag_ingest import build_milvus_records
        from citations import extract_clean_content

        readme_md = (
            "# Kubeflow Community Distribution\n\n"
            "Introductory overview of the distribution.\n\n"
            "## Installation\n\n"
            "All components deploy via kustomize.\n"
        )
        records = build_milvus_records(
            {"path": "charts/katib/README.md", "content": readme_md},
            repo_name="community-distribution",
            base_url="https://github.com/kubeflow/community-distribution/blob/master",
            doc_type="distribution",
        )

        assert len(records) == 2
        assert records[0]["content_text"].startswith(
            "Document: Kubeflow Documentation > Kubeflow Community Distribution\n<!--kubeflow:context:end-->\n"
        )
        assert "Section:" not in records[0]["content_text"]
        assert extract_clean_content(records[0]["content_text"]) == "Introductory overview of the distribution."
        assert records[1]["content_text"].startswith(
            "Document: Kubeflow Documentation > Kubeflow Community Distribution\n"
            "Section: Installation\n"
            "<!--kubeflow:context:end-->\n"
        )
        assert extract_clean_content(records[1]["content_text"]) == "All components deploy via kustomize."

    def test_commonmark_info_string_fences_preserved_in_compressor(self):
        mcp_dir = Path(__file__).parent.parent / "docs-agent-mcp" / "mcp-server"
        if str(mcp_dir) not in sys.path:
            sys.path.insert(0, str(mcp_dir))
        import compressor
        from canonical_rag_ingest import build_milvus_records
        from citations import extract_clean_content

        md = (
            "---\n"
            "title: Fence Info Guide\n"
            "---\n\n"
            "## Deploy\n\n"
            "Inline ```code``` spans are not fences.\n\n"
            "```yaml {linenos=table}\n"
            "apiVersion: apps/v1\n"
            "kind: Deployment\n"
            "spec:\n"
            "  replicas: 3\n"
            "```\n\n"
            "Trailing filler text repeated to force compression beyond the tight budget limit.\n"
        )
        records = build_milvus_records(
            {
                "path": "content/en/docs/components/katib/fence-info.md",
                "file_name": "fence-info.md",
                "content": md,
            },
            repo_name="website",
            base_url="https://www.kubeflow.org/docs",
        )
        assert len(records) == 3
        assert compressor.CODE_BLOCK_RE.search("Inline ```code``` spans are not fences.") is None

        code_record = next(r for r in records if r["chunk_type"] == "code")
        combined_hit = {
            "entity": {
                "content_text": (
                    "Document: Kubeflow Documentation > Fence Info Guide\n"
                    "Section: Deploy\n"
                    "<!--kubeflow:context:end-->\n"
                    "Inline ```code``` spans are not fences.\n\n"
                    f"{extract_clean_content(code_record['content_text'])}\n\n"
                    "Trailing unrelated filler paragraph that should be dropped under tight budget."
                )
            }
        }
        compressed = compressor.compress_hits("Deployment replicas yaml", [combined_hit], max_chars=140)
        assert len(compressed) == 1
        assert (
            "```yaml {linenos=table}\napiVersion: apps/v1\nkind: Deployment\nspec:\n  replicas: 3\n```"
            in compressed[0]["entity"]["content_text"]
        )
        assert "Trailing unrelated filler" not in compressed[0]["entity"]["content_text"]

    def test_split_code_fence_accounts_for_split_created_fence_lines(self):
        mcp_dir = Path(__file__).parent.parent / "docs-agent-mcp" / "mcp-server"
        if str(mcp_dir) not in sys.path:
            sys.path.insert(0, str(mcp_dir))
        import compressor
        from canonical_rag_ingest import MAX_CHUNK_BODY_CHARS, _split_code_fence

        # 1688 'A' chars followed by three backticks, newline, and 'more': a 3-backtick
        # wrapper would let the split continuation start with a standalone ``` line.
        inner = ("A" * 1688) + "```\nmore"
        fence = f"```yaml\n{inner}\n```"
        pieces = _split_code_fence(fence, MAX_CHUNK_BODY_CHARS)
        assert len(pieces) == 2
        for piece in pieces:
            assert len(piece) <= MAX_CHUNK_BODY_CHARS
            assert piece.startswith("````yaml\n")
            assert piece.endswith("\n````")
            assert compressor.CODE_BLOCK_RE.fullmatch(piece) is not None
            assert compressor._split_into_blocks(piece) == [piece]

        # Also test exact boundary where a space causes the continuation to start directly at ```.
        spaced_inner = ("A" * 1685) + " ```\nmore"
        spaced_pieces = _split_code_fence(f"```yaml\n{spaced_inner}\n```", MAX_CHUNK_BODY_CHARS)
        assert len(spaced_pieces) == 2
        assert spaced_pieces[1] == "````yaml\n```\nmore\n````"
        assert compressor._split_into_blocks(spaced_pieces[1]) == [spaced_pieces[1]]
        assert all(len(p) <= MAX_CHUNK_BODY_CHARS for p in spaced_pieces)
