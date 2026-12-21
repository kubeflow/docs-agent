"""Triage labels and instruction Markdown stay in sync."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SYNC_SCRIPT = REPO_ROOT / "scripts" / "sync-github-labels.sh"
LABELS_DOC = REPO_ROOT / "docs" / "agents" / "triage-labels.md"
WORKFLOW = REPO_ROOT / "docs" / "agents" / "issue-triage.md"
README = REPO_ROOT / "docs" / "agents" / "README.md"

CREATE_LABEL_RE = re.compile(r'^create_label "([^"]+)"')
ALLOWED_RE = re.compile(r"^\s+- ([a-zA-Z0-9_ /.-]+)\s*$")


def _labels_from_sync_script() -> list[str]:
    names = []
    for line in SYNC_SCRIPT.read_text(encoding="utf-8").splitlines():
        match = CREATE_LABEL_RE.match(line)
        if match:
            names.append(match.group(1))
    return names


def _allowed_from_workflow(path: Path) -> list[str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    in_allowed = False
    names = []
    for line in lines:
        if line.strip() == "allowed:":
            in_allowed = True
            continue
        if in_allowed:
            if line.strip() == "max: 5":
                break
            match = ALLOWED_RE.match(line)
            if match:
                names.append(match.group(1))
            elif line.strip() and not line.strip().startswith("-"):
                break
    return names


class TestTriageLabels:
    def test_sync_can_run_twice_with_more_than_30_labels(self, tmp_path):
        bash = shutil.which("bash")
        if os.name == "nt" and (git := shutil.which("git")):
            # Prefer Git Bash over the Windows System32 WSL launcher.
            bash = shutil.which("bash", path=str(Path(git).parents[1] / "bin"))
        if not bash:
            pytest.skip("Bash is required to run the label sync script")

        (tmp_path / "sync.sh").write_bytes(SYNC_SCRIPT.read_text(encoding="utf-8").encode())
        # Model gh's default list limit and rejection of duplicate creates.
        harness = r"""
labels=(unrelated-{1..6})
gh() {
    case "$1 $2" in
        "label list") printf '%s\n' "${labels[@]:0:30}" ;;
        "label edit") return 0 ;;
        "label create")
            local label
            for label in "${labels[@]}"; do
                if [[ "$label" == "$3" ]]; then
                    [[ " $* " == *" --force "* ]] && return 0
                    echo "duplicate label: $3" >&2
                    return 1
                fi
            done
            labels+=("$3")
            ;;
        *) return 1 ;;
    esac
}
source ./sync.sh test/mock >&2
source ./sync.sh test/mock >&2
printf '%s\n' "${labels[@]}"
"""
        result = subprocess.run([bash, "-c", harness], cwd=tmp_path, capture_output=True, encoding="utf-8")
        assert result.returncode == 0, result.stderr
        expected = [f"unrelated-{i}" for i in range(1, 7)] + _labels_from_sync_script()
        assert len(expected) > 30
        assert sorted(result.stdout.splitlines()) == sorted(expected)

    def test_sync_script_defines_area_mcp(self):
        assert "area/mcp" in _labels_from_sync_script()

    def test_every_sync_label_is_documented(self):
        doc = LABELS_DOC.read_text(encoding="utf-8")
        missing = [name for name in _labels_from_sync_script() if f"`{name}`" not in doc]
        assert missing == []

    def test_allowlist_matches_sync_script(self):
        assert set(_allowed_from_workflow(WORKFLOW)) == set(_labels_from_sync_script())

    def test_instruction_file_is_aw_source(self):
        text = WORKFLOW.read_text(encoding="utf-8")
        assert text.startswith("---\n")
        assert "safe-outputs:" in text
        assert "add-labels:" in text
        assert "docs/agents/architecture.md" in text
        assert "area/mcp" in text

    def test_readme_tells_how_to_open_a_compile_pr(self):
        text = README.read_text(encoding="utf-8")
        assert "gh aw compile" in text
        assert "issue-triage.md" in text
        assert "sync-github-labels.sh" in text
        assert "kfp-issue-triage" not in text
