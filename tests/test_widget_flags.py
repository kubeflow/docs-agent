"""Exercise the same feature checks used by the widget without a browser or network."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest


def test_web_requires_both_boolean_flags():
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is required for widget tests")

    widget = Path(__file__).parents[1] / "frontend" / "docs_scripts" / "chatbot.js"
    script = """
const fs = require("node:fs");
const vm = require("node:vm");
const source = fs.readFileSync(process.argv[1], "utf8").split("document.addEventListener('DOMContentLoaded'")[0];
const values = [undefined, false, true, "true", "false", 1];
const enabled = [];
for (const researchEnabled of values) {
    for (const webEnabled of values) {
        const context = { window: { FLO_UI: { researchEnabled, webEnabled } } };
        vm.runInNewContext(source, context);
        if (context.floWebAvailable()) enabled.push([researchEnabled, webEnabled]);
    }
}
process.stdout.write(JSON.stringify(enabled));
"""
    result = subprocess.run([node, "-e", script, str(widget)], capture_output=True, text=True, check=True)
    assert json.loads(result.stdout) == [[True, True]]
