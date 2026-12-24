"""Behavioral tests for the widget's dependency-free Markdown formatter."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest


CHATBOT_JS = Path(__file__).parent.parent / "frontend" / "docs_scripts" / "chatbot.js"


def run_formatter(text: str, *, streaming: bool = False) -> str:
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is required for widget formatter tests")

    script = f"""
const fs = require('fs');
const vm = require('vm');
const source = fs.readFileSync({json.dumps(str(CHATBOT_JS))}, 'utf8');
const prelude = source.split("document.addEventListener('DOMContentLoaded'")[0];
const context = {{}};
vm.createContext(context);
vm.runInContext(prelude, context);
process.stdout.write(context.formatChatMarkdown(
  {json.dumps(text)},
  {json.dumps(streaming)}
));
"""
    completed = subprocess.run(
        [node, "-e", script],
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout


def run_sse_parser(chunks: list[str]) -> dict:
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is required for widget SSE parser tests")

    script = f"""
const fs = require('fs');
const vm = require('vm');
const source = fs.readFileSync({json.dumps(str(CHATBOT_JS))}, 'utf8');
const prelude = source.split("document.addEventListener('DOMContentLoaded'")[0];
const context = {{}};
vm.createContext(context);
vm.runInContext(prelude, context);
const parser = context.createSSEFrameParser();
const events = [];
for (const chunk of {json.dumps(chunks)}) {{
  events.push(...parser.push(chunk));
}}
events.push(...parser.finish());
process.stdout.write(JSON.stringify({{
  events,
  eventsAfterSecondFinish: parser.finish()
}}));
"""
    completed = subprocess.run(
        [node, "-e", script],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(completed.stdout)


# Since #249, links belong in the Sources panel, not the answer bubble: an http(s)
# Markdown link renders as its (escaped) label and bare URLs are removed.
def test_http_markdown_links_render_as_label_only():
    rendered = run_formatter("[Katib Experiment](https://www.kubeflow.org/docs/components/katib/)")

    assert rendered == "Katib Experiment"
    assert "<a " not in rendered


def test_non_http_links_stay_inert_text():
    rendered = run_formatter("[unsafe](javascript:alert(1))")

    assert rendered == "[unsafe](javascript:alert(1))"
    assert "<a " not in rendered


def test_escapes_markdown_link_label():
    rendered = run_formatter("[<img src=x>](https://example.test/docs?a=1&b=2)")

    assert rendered == "&lt;img src=x&gt;"
    assert "<img" not in rendered


@pytest.mark.parametrize("streaming", [False, True])
def test_preserves_dollar_sequences_and_links_inside_fenced_yaml(streaming):
    closing_fence = "" if streaming else "```"
    markdown = (
        "```yaml\n"
        "command: ${trialParameters.learningRate}\n"
        "replacement: '$&-$1'\n"
        "source: [literal](https://example.test/not-a-link)\n"
        f"{closing_fence}"
    )

    rendered = run_formatter(markdown, streaming=streaming)

    assert "${trialParameters.learningRate}" in rendered
    assert "$&amp;-$1" in rendered
    assert "[literal](https://example.test/not-a-link)" in rendered
    assert "<a " not in rendered
    assert '<pre><code class="language-yaml">' in rendered


def test_keeps_markdown_inside_inline_code_and_strips_prose_links():
    rendered = run_formatter("Use `[title](https://example.test/literal)` then [open docs](https://example.test/docs).")

    assert "<code>[title](https://example.test/literal)</code>" in rendered
    assert rendered.endswith("then open docs.")
    assert "<a " not in rendered


@pytest.mark.parametrize(
    ("info_string", "newline", "expected_lang"),
    [
        (" yaml", "\n", "yaml"),
        ("bash  ", "\n", "bash"),
        ("shell-session", "\n", "shell-session"),
        ('yaml title="pipeline.yaml"', "\n", "yaml"),
        ("yaml", "\r\n", "yaml"),
        ('yaml" onclick="alert(1)', "\n", "yaml"),
    ],
)
@pytest.mark.parametrize("streaming", [False, True])
def test_commonmark_fence_info_strings_preserve_code_and_urls(info_string, newline, expected_lang, streaming):
    closing_fence = "" if streaming else "```"
    markdown = (
        f"```{info_string}{newline}"
        f"kubectl apply -f https://example.test/kubeflow/manifests.yaml{newline}"
        f"{closing_fence}"
    )

    rendered = run_formatter(markdown, streaming=streaming)

    assert f'<pre><code class="language-{expected_lang}">' in rendered
    assert "kubectl apply -f https://example.test/kubeflow/manifests.yaml" in rendered
    assert "onclick" not in rendered
    assert "```" not in rendered


def test_sse_parser_preserves_fragmented_tool_and_citation_events():
    tool_event = {
        "result": {
            "message": {
                "parts": [
                    {
                        "kind": "data",
                        "data": {
                            "name": "search_kubeflow_docs",
                            "args": {"query": "Katib Experiment"},
                        },
                    }
                ]
            }
        }
    }
    citation_event = {
        "result": {
            "message": {
                "parts": [
                    {
                        "kind": "data",
                        "data": {
                            "name": "search_kubeflow_docs",
                            "structuredContent": {
                                "citations": [
                                    {
                                        "title": "Configure a Katib Experiment",
                                        "url": "https://www.kubeflow.org/docs/components/katib/",
                                    }
                                ]
                            },
                        },
                    }
                ]
            }
        }
    }
    final_event = {
        "result": {
            "message": {
                "role": "agent",
                "parts": [{"kind": "text", "text": "Katib uses Experiments."}],
            }
        }
    }

    pretty_citation = json.dumps(citation_event, indent=2)
    citation_frame = "\r\n".join(f"data: {line}" for line in pretty_citation.splitlines())
    wire = (
        ": heartbeat\r\n\r\n"
        f"data: {json.dumps(tool_event)}\r\n\r\n"
        f"{citation_frame}\r\n\r\n"
        f"data: {json.dumps(final_event)}"
    )

    # Split inside CRLF delimiters, JSON keys, and values to model arbitrary
    # ReadableStream chunk boundaries. The final frame intentionally has no
    # blank-line terminator and must be flushed when the stream closes.
    split_points = [1, 14, 15, 37, 73, wire.index("citations") + 4, len(wire) - 9]
    chunks = []
    start = 0
    for end in split_points:
        chunks.append(wire[start:end])
        start = end
    chunks.append(wire[start:])

    parsed = run_sse_parser(chunks)

    assert len(parsed["events"]) == 3
    decoded = [json.loads(event) for event in parsed["events"]]
    assert decoded[0] == tool_event
    assert decoded[1] == citation_event
    assert (
        decoded[1]["result"]["message"]["parts"][0]["data"]["structuredContent"]["citations"]
        == citation_event["result"]["message"]["parts"][0]["data"]["structuredContent"]["citations"]
    )
    assert decoded[2] == final_event
    assert parsed["eventsAfterSecondFinish"] == []


def test_sse_parser_handles_single_byte_lf_frames_without_duplicates():
    first = json.dumps({"result": {"taskId": "task-1"}})
    second = json.dumps({"result": {"final": True}})
    wire = f"data:{first}\n\ndata: {second}\n\n"

    parsed = run_sse_parser(list(wire))

    assert parsed["events"] == [first, second]
    assert parsed["eventsAfterSecondFinish"] == []


def test_source_links_require_bound_tool_evidence():
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is required for widget source tests")

    script = r"""
const assert = require('node:assert/strict');
const vm = require('node:vm');
const source = require('node:fs').readFileSync(process.argv[1], 'utf8');
const ctx = {URL, URLSearchParams, window: {}};
vm.createContext(ctx);
vm.runInContext(source.split("document.addEventListener('DOMContentLoaded'")[0], ctx);

const url = 'https://www.kubeflow.org/docs/components/katib/#overview';
const row = {url, title:'Katib', source:'official', publisher:'Untrusted'};
const external = {...row, url:'https://kubeflow.org.example.test/docs/'};
const bad = [
    'javascript:void(0)', 'https://user@example.test/', 'https://localhost/',
    'http://127.1/', 'http://[::1]/', 'https://app.svc.cluster.local./',
    'https://example.test:9000/', 'https://example.test/search?q=query',
    'https://example.test/?X-Amz-Signature=value', 'https://example.test/#access_token=value',
    'https://example.test/?%74oken=value', 'https://example.test/' + 'x'.repeat(2048)
];
for (const link of bad) assert.equal(ctx.floIsSourceUrl(link), false, link);
assert.ok(ctx.floIsSourceUrl(url));
assert.ok(ctx.floIsSourceUrl('https://github.com/kubeflow/pipelines/issues/1#issuecomment-42'));
assert.equal(ctx.floProvenanceLabel('official'), 'Unverified');
const sites = ctx.floSearchedHosts({packet:{citations:[row, external], searched:bad}});
assert.equal(sites.length, 2);
assert.ok(sites.every(site => site.urls.every(link => link.source === 'unverified')));

const pending = new Map();
const call = {id:'tool-1', name:'search_kubeflow_docs'};
const result = {...call, response:{structuredContent:{citations:[row, external]}}};
ctx.floObserveEvidence(pending, {...call, args:{}});
ctx.floObserveEvidence(new Map(), result);
ctx.floObserveEvidence(pending, {...result, name:'flo_docs_worker'});
ctx.floObserveEvidence(pending, {...result, id:'tool-2'});
assert.equal(ctx.floCitationProvenance(row), 'unverified');
ctx.floObserveEvidence(pending, result);
assert.equal(ctx.floCitationProvenance(row), 'indexed');
assert.equal(ctx.floCitationProvenance(external), 'unverified');
assert.equal(ctx.floCitationProvenance({...row}), 'unverified');
const saved = ctx.cloneCitationsForHistory([row, ...bad.map(url => ({url}))]);
assert.deepEqual(JSON.parse(JSON.stringify(saved)), [{url, title:'Katib'}]);
assert.equal(ctx.floCitationProvenance(saved[0]), 'unverified');
row.url = 'https://www.kubeflow.org/other';
assert.equal(ctx.floCitationProvenance(row), 'unverified');
ctx.floObserveEvidence(pending, result);
assert.equal(ctx.floCitationProvenance(row), 'unverified');
"""
    subprocess.run([node, "-e", script, str(CHATBOT_JS)], check=True)
