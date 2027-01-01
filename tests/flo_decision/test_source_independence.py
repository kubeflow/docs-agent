import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE_NAMES = [
    r"artifact ?hub",
    r"typhoon",
    r"\bkatib\b",
    r"\btrainer\b",
    r"\bhelm\b",
    r"workspaces?\b",
    r"spawner",
    r"notebooks-v1",
    r"jupyter-web-app",
    r"\bpypi\b",
    r"docker ?hub",
    r"incubator/charts",
]
BANNED = {
    "deploy/platform/flo-web-mcp/server.py": SOURCE_NAMES
    + [r"SEED_HITS", r"ALLOW_HOSTS", r"ALLOW_PATH_HINTS", r"_seeds_for", r"_rank\b", r"\.sort\("],
    "flo_decision/provenance.py": SOURCE_NAMES,
    "flo_decision/hints.py": SOURCE_NAMES + [r"_COMPONENT_REPOS", r"_COMPONENT_CODE_PATHS"],
    "flo_decision/turn.py": SOURCE_NAMES + [r"Pipelines PVC", r"Notebooks question"],
    "flo_decision/source_filter.py": SOURCE_NAMES,
    "deploy/platform/flo-proxy/flo_runtime_proxy.py": SOURCE_NAMES + [r"component_repos", r"component_code_paths"],
    "docs-agent-mcp/charts/docs-agent/files/web-worker-system-message.txt": SOURCE_NAMES,
    "docs-agent-mcp/charts/docs-agent/files/code-worker-system-message.txt": SOURCE_NAMES,
    "docs-agent-mcp/charts/docs-agent/files/issues-worker-system-message.txt": SOURCE_NAMES,
    "docs-agent-mcp/charts/docs-agent/files/docs-worker-system-message.txt": SOURCE_NAMES,
}


def test_no_per_source_hardcode():
    hits = []
    for rel, pats in BANNED.items():
        text = (ROOT / rel).read_text(encoding="utf-8")
        hits += [f"{rel}: {p}" for p in pats if re.search(p, text, re.I)]
    assert not hits, "per-source hardcode found:\n" + "\n".join(hits)


def test_no_compiled_runtime_files_in_index():
    import subprocess

    if not (ROOT / ".git").exists():
        return
    files = subprocess.check_output(
        ["git", "ls-files", "--", "deploy/platform", "flo_decision"], cwd=ROOT, text=True
    ).splitlines()
    assert not [path for path in files if path.endswith((".pyc", ".pyo"))]
