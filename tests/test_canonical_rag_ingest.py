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


@pytest.mark.unit
@pytest.mark.parametrize(
    "fence",
    [
        "```bash\nexport PIPELINE_VERSION={{% pipelines/latest-version %}}\n```",
        "~~~shell\ngit clone -b v{{% hub/latest-version %}} https://github.com/kubeflow/hub.git\n~~~",
        "    ```bash\n    docker image inspect -f '{{.Config.Entrypoint}} {{.Config.Cmd}}' hello-world\n    ```",
        "````\n```\nnested {{< x >}}\n```\n````",
    ],
)
def test_strip_hugo_artifacts_leaves_fenced_code_unchanged(fence):
    text = f"Before {{{{< figure >}}}} fa-check\n\n{fence}\n\nAfter {{{{% x %}}}}"
    assert _strip_hugo_artifacts(text) == f"Before  yes\n\n{fence}\n\nAfter "


@pytest.mark.unit
def test_shortcode_inside_code_fence_reaches_the_code_block():
    doc = """---
title: Install
---
Install {{% pipelines/latest-version %}} with:

```bash
export PIPELINE_VERSION={{% pipelines/latest-version %}}
kubectl apply -k "github.com/kubeflow/pipelines?ref=$PIPELINE_VERSION"
```
"""
    blocks = [block for section in parse_canonical_document(doc).sections for block in section.blocks]
    code = [block.content for block in blocks if block.block_type == "code_fence"]
    prose = [block.content for block in blocks if block.block_type != "code_fence"]

    assert len(code) == 1
    assert "export PIPELINE_VERSION={{% pipelines/latest-version %}}" in code[0]
    assert all("{{" not in text for text in prose)


@pytest.mark.unit
@pytest.mark.parametrize(
    "code",
    [
        "~~~shell\n{{< x >}}\necho '&amp;'\n~~~",
        "~~~shell\nkubectl get pod <name> -o '&amp;'\n~~~",
    ],
)
def test_tilde_fence_is_not_parsed_as_html(code):
    doc = f"---\ntitle: T\n---\nSee <b>this</b>:\n\n{code}\n"
    blocks = [block for section in parse_canonical_document(doc).sections for block in section.blocks]
    assert [block.content for block in blocks if block.block_type == "code_fence"] == [code]
