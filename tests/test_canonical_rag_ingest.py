"""Tests for Hugo shortcode stripping in the canonical (v4) ingest path."""

import sys
from pathlib import Path

import pytest

PIPELINES_DIR = Path(__file__).parent.parent / "docs-agent-mcp" / "pipelines"
sys.path.insert(0, str(PIPELINES_DIR / "utils"))

from canonical_rag_ingest import _strip_hugo_artifacts, parse_canonical_document  # noqa: E402


@pytest.mark.unit
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        # Angle-bracket shortcode followed later by a percent shortcode: the text
        # between them must survive.
        (
            'A {{< figure src="/a.png" >}} keep this {{% kf-latest-version %}} B',
            "A  keep this  B",
        ),
        ("A {{< tab >}} keep {{< /tab >}} B", "A  keep  B"),
        ("A {{% param %}} keep {{% /param %}} B", "A  keep  B"),
        ('A {{< ref "x" >}}\n\nkeep\n\n{{% x %}}', "A \n\nkeep\n\n"),
    ],
)
def test_strip_hugo_artifacts_only_removes_the_shortcodes(text, expected):
    assert _strip_hugo_artifacts(text) == expected


@pytest.mark.unit
def test_section_between_angle_and_percent_shortcodes_is_indexed():
    doc = """---
title: Install
---
Intro text.

{{< figure src="/a.png" >}}

## Prerequisites

You need Kubernetes 1.29 and kubectl.

## Steps

Run the installer for {{% kf-latest-version %}} now.
"""
    parsed = parse_canonical_document(doc)
    paths = [section.section_path for section in parsed.sections]
    text = " ".join(block.content for section in parsed.sections for block in section.blocks)

    assert "Install > Prerequisites" in paths
    assert "You need Kubernetes 1.29 and kubectl." in text
    assert "{{" not in text
"""Tests for canonical RAG document parsing and chunking."""

import json
import sys
from pathlib import Path

PIPELINES_DIR = Path(__file__).parent.parent / "docs-agent-mcp" / "pipelines"
sys.path.insert(0, str(PIPELINES_DIR))
sys.path.insert(0, str(PIPELINES_DIR / "utils"))

import canonical_rag_ingest as ingest
from canonical_rag_ingest import (
    CanonicalBlock,
    CanonicalDocument,
    CanonicalSection,
    LinkRef,
    _split_table_by_tokens,
    chunk_canonical_document,
    estimate_tokens,
    parse_canonical_document,
    split_prose_by_tokens,
)

class TestLinkRef:
    """Tests for the LinkRef data class."""

    def test_to_dict_returns_text_and_url(self):
        link = LinkRef(
            text="Kubeflow documentation",
            url="https://www.kubeflow.org/docs/",
        )

        assert link.to_dict() == {
            "text": "Kubeflow documentation",
            "url": "https://www.kubeflow.org/docs/",
        }




class TestCanonicalBlock:
    """Tests for the CanonicalBlock data class."""

    def test_to_dict_returns_required_fields(self):
        block = CanonicalBlock(
            block_type="prose",
            content="Kubeflow is a machine learning toolkit.",
        )

        assert block.to_dict() == {
            "block_type": "prose",
            "content": "Kubeflow is a machine learning toolkit.",
        }

    def test_to_dict_includes_optional_fields(self):
        link = LinkRef(
            text="Kubeflow",
            url="https://www.kubeflow.org/",
        )
        block = CanonicalBlock(
            block_type="code_fence",
            content="print('Hello')",
            links=[link],
            language="python",
            admonition_type="warning",
            table_format="gfm",
        )

        assert block.to_dict() == {
            "block_type": "code_fence",
            "content": "print('Hello')",
            "links": [
                {
                    "text": "Kubeflow",
                    "url": "https://www.kubeflow.org/",
                }
            ],
            "language": "python",
            "admonition_type": "warning",
            "table_format": "gfm",
        }




class TestCanonicalSection:
    """Tests for the CanonicalSection data class."""

    def test_to_dict_returns_section_fields_with_empty_blocks(self):
        section = CanonicalSection(
            heading="Installation",
            heading_level=1,
            section_path="Installation",
        )

        assert section.to_dict() == {
            "heading": "Installation",
            "heading_level": 1,
            "section_path": "Installation",
            "blocks": [],
        }

    def test_to_dict_converts_nested_blocks(self):
        section = CanonicalSection(
            heading="Installation",
            heading_level=1,
            section_path="Installation",
            blocks=[
                CanonicalBlock(
                    block_type="prose",
                    content="Install Python first.",
                ),
                CanonicalBlock(
                    block_type="code_fence",
                    content="pip install kubeflow",
                    language="bash",
                ),
            ],
        )

        assert section.to_dict() == {
            "heading": "Installation",
            "heading_level": 1,
            "section_path": "Installation",
            "blocks": [
                {
                    "block_type": "prose",
                    "content": "Install Python first.",
                },
                {
                    "block_type": "code_fence",
                    "content": "pip install kubeflow",
                    "language": "bash",
                },
            ],
        }




class TestCanonicalDocument:
    """Tests for the CanonicalDocument data class."""

    def test_to_dict_returns_document_fields(self):
        document = CanonicalDocument(
            parser_version="1.0.0",
            title="Kubeflow Installation",
            description="Installation guide",
            weight=10,
            frontmatter={"title": "Kubeflow Installation"},
            sections=[],
        )

        assert document.to_dict() == {
            "parser_version": "1.0.0",
            "title": "Kubeflow Installation",
            "description": "Installation guide",
            "weight": 10,
            "frontmatter": {"title": "Kubeflow Installation"},
            "sections": [],
            "links": [],
        }

    def test_to_dict_converts_nested_sections_and_links(self):
        document = CanonicalDocument(
            parser_version="1.0.0",
            title="Kubeflow Installation",
            description="Installation guide",
            weight=10,
            frontmatter={"title": "Kubeflow Installation"},
            sections=[
                CanonicalSection(
                    heading="Prerequisites",
                    heading_level=1,
                    section_path="Prerequisites",
                    blocks=[
                        CanonicalBlock(
                            block_type="prose",
                            content="Install Python first.",
                        )
                    ],
                )
            ],
            links=[
                LinkRef(
                    text="Python",
                    url="https://www.python.org/",
                )
            ],
        )

        assert document.to_dict() == {
            "parser_version": "1.0.0",
            "title": "Kubeflow Installation",
            "description": "Installation guide",
            "weight": 10,
            "frontmatter": {"title": "Kubeflow Installation"},
            "sections": [
                {
                    "heading": "Prerequisites",
                    "heading_level": 1,
                    "section_path": "Prerequisites",
                    "blocks": [
                        {
                            "block_type": "prose",
                            "content": "Install Python first.",
                        }
                    ],
                }
            ],
            "links": [
                {
                    "text": "Python",
                    "url": "https://www.python.org/",
                }
            ],
        }




class TestParseCanonicalDocument:
    """Tests for parsing Markdown into a canonical document."""

    def test_extracts_frontmatter_metadata(self):
        content = """---
title: Installation Guide
description: How to install Kubeflow
weight: 10
---

# Getting Started

Welcome to Kubeflow.
"""

        document = parse_canonical_document(content)

        assert document.title == "Installation Guide"
        assert document.description == "How to install Kubeflow"
        assert document.weight == 10

    def test_builds_nested_section_paths(self):
        content = """---
title: Kubeflow Docs
---

# Getting Started

## Installation

### Linux

Install Kubeflow on Linux.
"""

        document = parse_canonical_document(content)

        assert [section.section_path for section in document.sections] == [
            "Kubeflow Docs",
            "Kubeflow Docs > Getting Started",
            "Kubeflow Docs > Getting Started > Installation",
            "Kubeflow Docs > Getting Started > Installation > Linux",
        ]

        assert document.sections[0].heading == ""
        assert document.sections[0].blocks == []




class TestCanonicalParsingBatch:
    """Additional tests for Markdown parsing."""

    def test_parses_code_fence_and_language(self):
        content = '# Python\n\n```python\nprint("hello")\n```'
        doc = parse_canonical_document(content)

        blocks = [
            block
            for section in doc.sections
            for block in section.blocks
        ]
        assert len(blocks) == 1
        assert blocks[0].block_type == "code_fence"
        assert blocks[0].language == "python"
        assert 'print("hello")' in blocks[0].content

    def test_parses_gfm_table(self):
        content = (
            "# Versions\n\n"
            "| Name | Version |\n"
            "| --- | --- |\n"
            "| Python | 3.11 |\n"
        )
        doc = parse_canonical_document(content)

        blocks = [
            block
            for section in doc.sections
            for block in section.blocks
        ]
        assert len(blocks) == 1
        assert blocks[0].block_type == "table"
        assert blocks[0].table_format == "gfm"
        assert "Python" in blocks[0].content

    def test_extracts_markdown_links(self):
        content = "# Resources\n\nRead [Python docs](https://python.org)."
        doc = parse_canonical_document(content)

        assert len(doc.links) == 1
        assert doc.links[0].text == "Python docs"
        assert doc.links[0].url == "https://python.org"

    def test_parses_empty_document(self):
        doc = parse_canonical_document("")

        assert doc.title == ""
        assert len(doc.sections) == 1
        assert doc.sections[0].heading == ""
        assert doc.sections[0].blocks == []


class TestCanonicalChunkingBatch:
    """Additional tests for token estimation and chunking."""

    def test_estimates_tokens(self):
        assert estimate_tokens("") == 0
        assert estimate_tokens("hello") == 1
        assert estimate_tokens("a" * 20) == 5

    def test_keeps_short_prose_in_one_chunk(self):
        text = "This is a short paragraph."
        chunks = split_prose_by_tokens(text, target_tokens=100, overlap_tokens=0)

        assert chunks == [text]

    def test_splits_long_prose_with_overlap(self):
        text = " ".join(f"word{i}" for i in range(30))
        chunks = split_prose_by_tokens(
            text,
            target_tokens=5,
            overlap_tokens=2,
        )

        assert len(chunks) > 1

        for previous, current in zip(chunks, chunks[1:]):
            previous_words = previous.split()
            current_words = current.split()

            assert previous_words[-1] == current_words[0]

    def test_splits_table_and_preserves_header(self):
        table = (
            "| Name | Version |\n"
            "| --- | --- |\n"
            "| Python | 3.11 |\n"
            "| Java | 21 |\n"
            "| Go | 1.22 |\n"
        )
        chunks = _split_table_by_tokens(table, target_tokens=5)

        assert len(chunks) > 1
        for chunk in chunks:
            assert "| Name | Version |" in chunk
            assert "| --- | --- |" in chunk

        combined = "\n".join(chunks)

        assert "| Python | 3.11 |" in combined
        assert "| Java | 21 |" in combined
        assert "| Go | 1.22 |" in combined
        assert len(chunks) == 3

    def test_chunks_canonical_document(self):
        document = {
            "title": "Test Docs",
            "description": "Test description",
            "weight": 1,
            "frontmatter": {},
            "sections": [
                {
                    "heading": "Introduction",
                    "heading_level": 1,
                    "section_path": "Test Docs > Introduction",
                    "blocks": [
                        {
                            "block_type": "prose",
                            "content": " ".join(
                                f"word{i}" for i in range(30)
                            ),
                        }
                    ],
                }
            ],
            "links": [],
        }

        chunks = chunk_canonical_document(
            document,
            target_tokens=5,
            overlap_tokens=0,
        )

        assert len(chunks) > 1
        assert all(
            chunk["section_path"] == "Test Docs > Introduction"
            for chunk in chunks
        )
        assert all(chunk["chunk_type"] == "text" for chunk in chunks)

        for chunk in chunks:
            assert chunk["estimated_tokens"] == estimate_tokens(
                chunk["content_text"]
            )

        actual_words = [
            word
            for chunk in chunks
            for word in chunk["content_text"].split()
            if word.startswith("word")
        ]

        expected_words = [f"word{i}" for i in range(30)]
        assert actual_words == expected_words
class TestCanonicalMetadata:
    def test_builds_citation_url_for_docs_index(self):
        result = ingest.build_citation_url(
            "content/en/docs/getting-started/_index.md",
            "https://www.kubeflow.org/docs/",
        )
        assert result == "https://www.kubeflow.org/docs/getting-started"

    def test_builds_citation_url_for_regular_file(self):
        result = ingest.build_citation_url(
            "README.md",
            "https://example.com/",
        )
        assert result == "https://example.com/README.md"

    def test_infers_document_status(self):
        assert ingest.infer_doc_status(
            "components/pipelines/legacy-v1/guide.md"
        ) == "deprecated"
        assert ingest.infer_doc_status("docs/guide.md") == "active"

    def test_infers_document_type(self):
        assert ingest.infer_doc_type(
            "docs/guide.md", {"manualLink": "https://example.com"}
        ) == "redirect"
        assert ingest.infer_doc_type(
            "content/en/docs/releases/kubeflow-v1.md", {}
        ) == "release"
        assert ingest.infer_doc_type("content/en/docs/_index.md", {}) == "nav"
        assert ingest.infer_doc_type("content/en/docs/guide.md", {}) == "documentation"

    def test_normalizes_iso_dates(self):
        from datetime import datetime

        assert ingest._normalize_iso_date(" 2024-03-15 ") == "2024-03-15"
        assert ingest._normalize_iso_date(datetime(2024, 3, 15)) == "2024-03-15"
        assert ingest._normalize_iso_date("2024-02-30") is None
        assert ingest._normalize_iso_date("not-a-date") is None
        assert ingest._normalize_iso_date(None) is None

    def test_extracts_release_date_from_frontmatter(self):
        from datetime import datetime, timezone

        date_key = ingest.FRONTMATTER_RELEASE_DATE_KEYS[0]
        source = f"Release date: 2024-03-15"
        expected = int(
            datetime(2024, 3, 15, tzinfo=timezone.utc).timestamp()
        )

        result = ingest.extract_release_date(
            doc_type="release",
            source_text=source,
            frontmatter={date_key: "2024-03-15"},
        )
        assert result == expected

    def test_does_not_extract_release_date_for_non_release(self):
        date_key = ingest.FRONTMATTER_RELEASE_DATE_KEYS[0]
        result = ingest.extract_release_date(
            doc_type="documentation",
            source_text="Release date: 2024-03-15",
            frontmatter={date_key: "2024-03-15"},
        )
        assert result is None


class TestCanonicalMilvusRecords:
    def test_builds_records_for_regular_document(self):
        file_data = {
            "path": "content/en/docs/guide.md",
            "file_name": "guide.md",
            "content": (
                "---\n"
                "title: Getting Started\n"
                "description: A test guide\n"
                "weight: 2\n"
                "version: v1.0\n"
                "---\n"
                "# Introduction\n"
                "This is a test document."
            ),
        }

        records = ingest.build_milvus_records(
            file_data,
            repo_name="kubeflow",
            base_url="https://www.kubeflow.org/docs",
        )

        assert len(records) >= 1
        record = records[0]
        assert record["file_unique_id"] == "kubeflow:content/en/docs/guide.md"
        assert record["repo_name"] == "kubeflow"
        assert record["file_name"] == "guide.md"
        assert record["citation_url"] == "https://www.kubeflow.org/docs/guide"
        assert record["title"] == "Getting Started"
        assert record["doc_type"] == "documentation"
        assert record["version"] == "v1.0"
        assert record["doc_status"] == "active"
        assert record["chunk_index"] == 0

    def test_builds_redirect_record(self):
        file_data = {
            "path": "content/en/docs/old-page.md",
            "content": (
                "---\n"
                "title: Old Page\n"
                "manualLink: https://example.com/new-page\n"
                "---\n"
            ),
        }

        records = ingest.build_milvus_records(
            file_data,
            repo_name="kubeflow",
            base_url="https://www.kubeflow.org/docs",
        )

        assert len(records) == 1
        assert records[0]["doc_type"] == "redirect"
        assert records[0]["chunk_type"] == "redirect"
        assert records[0]["citation_url"] == "https://example.com/new-page"
        assert records[0]["links"] == [
            {"text": "Old Page", "url": "https://example.com/new-page"}
        ]

    def test_builds_navigation_record_without_content_blocks(self):
        file_data = {
            "path": "content/en/docs/_index.md",
            "content": (
                "---\n"
                "title: Documentation Home\n"
                "description: Main documentation page\n"
                "---\n"
            ),
        }

        records = ingest.build_milvus_records(
            file_data,
            repo_name="kubeflow",
            base_url="https://www.kubeflow.org/docs",
        )

        assert len(records) == 1
        assert records[0]["doc_type"] == "nav"
        assert records[0]["chunk_type"] == "nav"
        assert "Documentation Home" in records[0]["content_text"]

    def test_parse_and_chunk_file_returns_expected_structure(self):
        result = ingest.parse_and_chunk_file(
            {
                "path": "content/en/docs/guide.md",
                "content": "# Guide\n\nSome documentation text.",
            },
            repo_name="kubeflow",
            base_url="https://www.kubeflow.org/docs",
        )

        assert "canonical" in result
        assert "chunks" in result
        assert result["chunks"]
        assert result["parser_version"] == ingest.PARSER_VERSION
        assert result["chunker_version"] == ingest.CHUNKER_VERSION

    def test_dumps_jsonl_preserves_unicode(self):
        records = [
            {"title": "Kubeflow 文档", "content_text": "Olá mundo"},
            {"title": "Guide", "content_text": "Hello"},
        ]

        output = ingest.dumps_jsonl(records)
        lines = output.splitlines()

        assert len(lines) == 2
        assert "文档" in output
        assert json.loads(lines[0]) == records[0]
        assert json.loads(lines[1]) == records[1]
