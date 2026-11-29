
"""Tests for production Hugo ingestion helpers."""

import sys
from pathlib import Path

PIPELINES_DIR = Path(__file__).parent.parent / "docs-agent-mcp" / "pipelines"
sys.path.insert(0, str(PIPELINES_DIR))
sys.path.insert(0, str(PIPELINES_DIR / "utils"))

from hugo_ingest import parse_frontmatter, process_html_table


class TestParseFrontmatter:
    def test_parses_yaml_frontmatter(self):
        content = """---
title: Kubeflow Guide
weight: 2
---
# Introduction

Documentation content.
"""
        metadata, body = parse_frontmatter(content)

        assert metadata["title"] == "Kubeflow Guide"
        assert metadata["weight"] == 2
        assert "# Introduction" in body

    def test_parses_toml_frontmatter(self):
        content = """+++
title = "Kubeflow Guide"
weight = 2
+++
# Introduction
"""
        metadata, body = parse_frontmatter(content)

        assert metadata["title"] == "Kubeflow Guide"
        assert metadata["weight"] == 2
        assert "# Introduction" in body

    def test_returns_empty_metadata_without_frontmatter(self):
        content = "# Introduction\n\nDocumentation content."

        metadata, body = parse_frontmatter(content)

        assert metadata == {}
        assert body == content

    def test_handles_empty_content(self):
        assert parse_frontmatter("") == ({}, "")

    def test_handles_invalid_frontmatter(self):
        content = "---\ntitle: [invalid\n---\nBody"

        metadata, body = parse_frontmatter(content)

        assert metadata == {}
        assert body == content

    def test_handles_utf8_bom_before_frontmatter(self):
        content = "\ufeff---\ntitle: Kubeflow\n---\nBody"

        metadata, body = parse_frontmatter(content)

        assert metadata["title"] == "Kubeflow"
        assert body.strip() == "Body"


class TestProcessHtmlTable:
    def test_returns_html_unchanged_without_table(self):
        html = "<p>Documentation content.</p>"

        assert process_html_table(html) == html

    def test_converts_simple_html_table_to_markdown(self):
        html = """
<table>
<tr><th>Name</th><th>Purpose</th></tr>
<tr><td>Kubeflow</td><td>ML toolkit</td></tr>
</table>
"""
        result = process_html_table(html)

        assert "| Name | Purpose |" in result
        assert "| Kubeflow | ML toolkit |" in result

    def test_expands_rowspan_and_colspan(self):
        html = """
<table>
<tr>
    <th>Project</th>
    <th>Feature</th>
    <th>Version</th>
</tr>
<tr>
    <td rowspan="2">Kubeflow</td>
    <td colspan="2">Training</td>
</tr>
<tr>
    <td>Serving</td>
    <td>v1</td>
</tr>
</table>
"""
        result = process_html_table(html)

        rows = [
            line.strip()
            for line in result.splitlines()
            if line.strip().startswith("|")
        ]

        assert "| Project | Feature | Version |" in rows
        assert "| Kubeflow | Training |  |" in rows
        assert "| Kubeflow | Serving | v1 |" in rows

    def test_preserves_content_around_table(self):
        html = """
<p>Before table</p>
<table>
<tr><th>Name</th></tr>
<tr><td>Kubeflow</td></tr>
</table>
<p>After table</p>
"""
        result = process_html_table(html)

        assert "Before table" in result
        assert "After table" in result
        assert "| Name |" in result
