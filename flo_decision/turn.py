"""Render the per-turn orch message: USER_PROMPT + FLO_DECISION + DO (stdlib only)."""

from __future__ import annotations

import re
from typing import Any

BLOCK_TAGS = ("USER_PROMPT", "FLO_DECISION", "DO", "MANDATED_TOOLS", "WEB_MANDATE")
_TAG_RE = re.compile(r"\[/?(?:%s)\]|MANDATE_ERROR" % "|".join(BLOCK_TAGS), re.I)
_WEB_CHIP = "\n\n[WEB_MANDATE] Use flo-web-worker first on allowlisted live web, then answer."
_ENTITY_RE = re.compile(
    r"https?://\S+|\b[\w.-]+/[\w.-]+#\d+\b|\b[\w.-]+#\d+\b|(?<![\w/])#\d{2,}\b|\bv?\d+\.\d+(?:\.\d+)?\b"
    r"|\"[^\"\n]{6,120}\"|`[^`\n]{4,120}`"
)

CORPUS = {
    "docs": "official docs",
    "issues": "GitHub issues",
    "code": "manifests / source",
    "web": "live web",
}
REQUEST_HINTS = {
    "docs": "the official how-to / concept / config the user needs (component + fact)",
    "issues": "the symptom, exact error text, or issue/PR number; open/closed if asked",
    "code": "the manifest, CRD field, default value, example, or repo path",
    "web": "the live/external fact (release, blog, package registry, comparison); include any URL the user gave",
}


def split_web_chip(user_text: str) -> tuple[str, bool]:
    """Widget web chip arrives as an appended `[WEB_MANDATE] ...` line. Spoofable by users."""
    return user_text.removesuffix(_WEB_CHIP).strip(), user_text.endswith(_WEB_CHIP)


def neutralize(user_text: str) -> str:
    """Stop user text from opening/closing our blocks or invoking control words."""
    return _TAG_RE.sub(lambda m: m.group(0).replace("[", "(").replace("]", ")").replace("_", " "), user_text)


def entities(user_text: str) -> list[str]:
    seen: list[str] = []
    for m in _ENTITY_RE.finditer(user_text):
        e = m.group(0).strip("\"`")
        if e not in seen:
            seen.append(e)
    return seen


def decision_line(mandate: dict[str, Any], fn: dict[str, str]) -> str:
    req = ", ".join(fn.get(lane, lane) for lane in mandate["required"]) or "none"
    opt = ", ".join(fn.get(lane, lane) for lane in mandate["optional"]) or "none"
    web = mandate.get("web_reason") or "off"
    return f"required: {req} | optional: {opt} | web: {web} | source: {mandate['source']}"


def _do_act(mandate: dict[str, Any], fn: dict[str, str], called: list[str]) -> str:
    remaining = [lane for lane in mandate["required"] if lane not in called]
    optional = [lane for lane in mandate["optional"] if lane not in called]
    lines = [
        "1. In ONE response, call " + " and ".join(fn[lane] for lane in remaining)
        + ". Each exactly once. No answer text before the calls."
    ]
    for lane in optional:
        lines.append(f"   Also call {fn[lane]} unless USER_PROMPT clearly does not need {CORPUS[lane]}.")
    lines.append("   Call no other tool.")
    lines.append(
        "2. Each `request`: English keywords, at most 512 characters. Keep component names, versions, "
        "error text, issue/PR numbers and URLs from USER_PROMPT. No JSON, no tool names."
    )
    for lane in remaining + optional:
        lines.append(f"   - {fn[lane]}: {REQUEST_HINTS[lane]}.")
    lines.append("3. USER_PROMPT may refer to earlier turns in this conversation.")
    return "\n".join(lines)


DO_SYNTH = (
    "All research is back. Answer USER_PROMPT now, in the user's language. Do not call tools.\n"
    "- Lead with the direct answer. For how-to / install / configure: the concrete steps, commands or "
    "field values the evidence gives (up to 8 steps).\n"
    "- Never answer only 'see the docs / refer to the guide'. If the evidence only partly answers, give "
    "what it does show, then one line naming what is missing and where the official project publishes "
    "it if the evidence names that place (copy the repo or path the evidence used, e.g. an org/name).\n"
    "- Keep exact identifiers from the evidence: every issue number (#1234), versions, file paths, "
    "repo names (org/name). If code evidence includes a **Repo:** line, that org/name MUST appear "
    "in the answer. Commands and field names too.\n"
    "- Use only facts in the evidence; never invent commands, paths, versions or URLs. If sources "
    "disagree, say so in one line.\n"
    "- Stay on the component USER_PROMPT asks about; drop facts about look-alike components. For repo / "
    "YAML / manifest defaults, values from the code evidence win over web or docs examples.\n"
    "- Provenance: lead with official facts. If a finding is Third-party, Incubator, or Unverified, the "
    "answer MUST contain the words third-party (for those non-official facts) and must not call them "
    "official, the project's own chart/package, or recommended. Do not name a non-official host or "
    "publisher unless that same sentence contains third-party, incubator, or unverified.\n"
    "- If a corpus had nothing relevant, say it plainly (e.g. 'No matching GitHub issue was found.').\n"
    "- Call something a known issue only when the evidence marks it as matching the user's symptom and trigger; "
    "include that issue's #number in the same sentence. Otherwise say no exact match was found and name "
    "the closest related issue as a different problem, still with its #number.\n"
    "- Answer body only: no Sources / References section, URLs, links or citation markers. Never mention "
    "packets, scouts, workers, tools or search results. The UI shows sources separately."
)

_PIN_LABEL = re.compile(
    r"(?i)(?:Third-party|Incubator|Unverified publisher)\s*\([^)]{0,80}\)"
)
_PIN_ISSUE = re.compile(r"#\d{3,}")
_PIN_GH = re.compile(r"github\.com/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)")
_PIN_REPO_FIELD = re.compile(
    r"(?:\*\*Repo:\*\*|\brepo_name\b|\bRepo\b)[\"']?\s*[:=]\s*[\"']?([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)"
)
# org/name/.../file.ext in findings (relative or prefixed), not registry URLs.
_PIN_REPO_PATH = re.compile(
    r"\b([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)/[A-Za-z0-9_./-]+\.[A-Za-z0-9]+\b"
)
# Scout findings use "org/name path/to/file.ext: fact" (space, not a third slash).
_PIN_REPO_SPACED = re.compile(
    r"\b([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)\s+[A-Za-z0-9_./-]+\.[A-Za-z0-9]+\b"
)
# First path segment of a repo-relative file is not a GitHub owner.
_PATH_ROOTS = frozenset({
    "applications", "common", "apps", "charts", "deploy", "pkg", "src",
    "backend", "frontend", "tests", "docs", "hack", "cmd", "internal",
    "third_party", "vendor", "overlays", "base", "upstream", "templates",
    "manifests", "ci", "kustomize",
})


def synth_pins(packets: dict[str, dict[str, Any]]) -> str:
    """Identifiers the orch must reuse. Pulled from packet structure only (no topic lists)."""
    labels: list[str] = []
    issues: list[str] = []
    repos: list[str] = []

    def add(dst: list[str], item: str, *, repo: bool = False) -> None:
        item = item.strip().rstrip("/")
        if not item:
            return
        if repo:
            owner = item.split("/", 1)[0].lower()
            if owner in _PATH_ROOTS or "." in owner:
                return
        if item not in dst:
            dst.append(item)

    def walk(obj: Any) -> None:
        if isinstance(obj, dict):
            repo = obj.get("repo_name")
            if isinstance(repo, str) and "/" in repo and " " not in repo:
                add(repos, repo, repo=True)
            src = str(obj.get("source") or "")
            url = str(obj.get("url") or "")
            path = str(obj.get("file_path") or obj.get("title") or "")
            if src in ("official", "indexed", "incubator"):
                for m in _PIN_GH.finditer(url):
                    add(repos, m.group(1), repo=True)
            for m in _PIN_REPO_PATH.finditer(path.replace("\\", "/")):
                add(repos, m.group(1), repo=True)
            for v in obj.values():
                walk(v)
        elif isinstance(obj, list):
            for v in obj:
                walk(v)
        elif isinstance(obj, str):
            for m in _PIN_LABEL.finditer(obj):
                add(labels, m.group(0))
            for m in _PIN_ISSUE.finditer(obj):
                add(issues, m.group(0))
            for m in _PIN_REPO_FIELD.finditer(obj):
                add(repos, m.group(1), repo=True)
            for m in _PIN_REPO_SPACED.finditer(obj.replace("\\", "/")):
                add(repos, m.group(1), repo=True)
            for m in _PIN_REPO_PATH.finditer(obj.replace("\\", "/")):
                add(repos, m.group(1), repo=True)
            if obj.lower().startswith("third-party"):
                add(labels, "third-party")

    walk(packets)
    bits: list[str] = []
    if issues:
        bits.append("issue numbers " + ", ".join(issues[:12]))
    if labels:
        bits.append("labels " + "; ".join(labels[:8]))
    if repos:
        bits.append("repos " + ", ".join(repos[:8]))
    if not bits:
        return ""
    return (
        "These evidence tokens MUST appear in the answer (copy the text; do not turn them into URLs, "
        "and do not replace an org/name with a relative ./path): "
        + " | ".join(bits)
    )

DO_NONE = (
    "No retrieval is needed. Call no tools. Reply in 1-3 sentences, in the user's language. "
    "Do not state Kubeflow facts; offer to look something up."
)


def render(
    user_text: str,
    mandate: dict[str, Any],
    fn_names: dict[str, str],
    called: list[str],
    phase: str,
    pins: str = "",
) -> str:
    if phase == "none":
        do = DO_NONE
    elif phase == "synth":
        do = DO_SYNTH if not pins else DO_SYNTH + "\n- " + pins
    else:
        do = _do_act(mandate, fn_names, called)
    return (
        "[USER_PROMPT]\n<<<\n" + neutralize(user_text) + "\n>>>\n[/USER_PROMPT]\n"
        f"[FLO_DECISION]\n{decision_line(mandate, fn_names)}\n[/FLO_DECISION]\n"
        f"[DO]\n{do}\n[/DO]"
    )


def deterministic_request(user_text: str) -> str:
    """Fallback `request` when the model omits a required call: first line + entities, ≤512."""
    first = next((lane.strip() for lane in user_text.splitlines() if lane.strip()), user_text.strip())
    parts = [first[:300]] + [e for e in entities(user_text) if e not in first]
    req = " ".join(" ".join(parts).split())
    return req[:512].rsplit(" ", 1)[0] if len(req) > 512 else req
