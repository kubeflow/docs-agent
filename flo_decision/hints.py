"""Deterministic lane hints from the user text (stdlib only).

Explicit corpus mentions and pasted incidents are cheap to detect exactly; Decision Nouls miss
some of them (e.g. "After checking GitHub issues ..." scored need_issues 0.18 on hard-08).
"""

from __future__ import annotations

import re
from typing import Any

_ISSUES = re.compile(
    r"\bgithub issues?\b|\bissue\s*#?\d+|\b[\w.-]+#\d{2,}\b|(?<![\w/])#\d{3,}\b|\bpull request\b|\bPR\s*#?\d+",
    re.I,
)
_DOCS = re.compile(r"\b(official )?(docs|documentation)\b", re.I)
_CODE = re.compile(
    r"\b(manifests?|kustomization|\.ya?ml\b|CRD|source code|repo(sitory)? path|charts?\b|"
    r"install(?:ing)?\b.{0,80}\b(?:with|using|via)\b)",
    re.I,
)
_WEB = re.compile(
    r"\b(search|look)\s+(it\s+up\s+)?(on\s+)?(the\s+)?(web|internet|online)\b|\bon the (web|internet)\b|\bgoogle it\b",
    re.I,
)
_INCIDENT_LINE = re.compile(
    r"(Traceback \(most recent call last\)|^\s*at [\w.$]+\(|Error:|Exception:|"
    r"\b(CrashLoopBackOff|OOMKilled|ImagePullBackOff|panic:)|^\s*E\d{4} |level=error)",
    re.I | re.M,
)


def lane_hints(user_text: str, web_chip: bool = False) -> dict[str, Any]:
    names: list[str] = []
    if _ISSUES.search(user_text):
        names.append("issues")
    if _DOCS.search(user_text):
        names.append("docs")
    if _CODE.search(user_text):
        names.append("code")
    lines = [lane for lane in user_text.splitlines() if lane.strip()]
    pasted = len(lines) >= 4 and len(_INCIDENT_LINE.findall(user_text)) >= 1
    return {
        "names_lanes": names,
        "names_web": bool(_WEB.search(user_text)),
        "pasted_incident": pasted,
        "web_chip": web_chip,
    }
