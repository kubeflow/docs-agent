"""Remove source/citation markup from streamed answer text (stdlib only).

The widget renders scout citations itself, so the answer body must carry none: no
"Sources:" / "References" block, no markdown links or bare URLs, no internal tool names.
Text is processed line by line; code fences and inline code are left untouched.
"""

from __future__ import annotations

import re

_HEAD = re.compile(
    r"^\s*(?:[#>*_\-\s]|\d+\.)*(?:sources?|references?|citations?|links?)(?:\s*(?:&|and)\s*references?)?"
    r"\s*(?:used)?\s*[*_]*\s*(?::|$)",
    re.I,
)
_MD_LINK = re.compile(r"\[([^\]\n]+)\]\((?:https?://|www\.)[^)\s]*\)")
_URL = re.compile(r"\s*[(<\[]?(?:https?://|www\.)[^\s)>\]]+[)>\]]?")
_INLINE_SRC = re.compile(r"\s*[(\[](?:source|sources|ref|see|via)\s*:[^)\]\n]*[)\]]", re.I)
_TOOL = re.compile(r"`?\b(?:docs_agent__NS__)?flo_(?:docs|issues|code|web)_worker\b`?")
_FENCE = re.compile(r"^\s*(```|~~~)")
_INLINE_ONLY_URL = re.compile(r"`(?:https?://|www\.)[^`]+`")
_LEAD = re.compile(
    r"\b(?:based on|according to|from|per) (?:the )?(?:scout|tool|search|retrieved)?\s*(?:results|packets|findings|evidence)"
    r"(?: provided)?\s*[,:]?\s*",
    re.I,
)
_LABEL = re.compile(r"\b(?:the\s+)?(docs|issues|code|web)\s+(?:scout|worker|packet)s?\b", re.I)
_LABEL_WORD = {"docs": "the docs", "issues": "GitHub issues", "code": "the code", "web": "the web"}
_META = re.compile(r"\b(?:the\s+)?(?:research\s+)?(?:packets?|scouts?|search results|tool results)\b", re.I)
_CORPUS_TAG = re.compile(r"^\s*[*_]*\s*(?:docs|issues|code|web)\s*(?:scout|packet)?\s*[*_]*\s*:\s*", re.I)


def _clean_text(seg: str) -> str:
    seg = _MD_LINK.sub(r"\1", seg)
    seg = _INLINE_SRC.sub("", seg)
    seg = _URL.sub("", seg)
    seg = _TOOL.sub("", seg)
    seg = _LEAD.sub("", seg)
    seg = _LABEL.sub(lambda m: _LABEL_WORD[m.group(1).lower()], seg)
    seg = _META.sub("the sources", seg)
    return seg


def clean_line(line: str) -> str:
    line = _CORPUS_TAG.sub("", line)
    line = _INLINE_ONLY_URL.sub("", line)
    parts = line.split("`")
    for i in range(0, len(parts), 2):
        parts[i] = _clean_text(parts[i])
    out = "`".join(parts)
    if out.strip() in ("-", "*", "", "()", "[]", ",", ".") and line.strip():
        return ""
    stripped = out.lstrip()
    if stripped[:1].islower() and out is not line:
        lead = out[: len(out) - len(stripped)]
        out = lead + stripped[0].upper() + stripped[1:]
    return out.rstrip()


class SourceStripper:
    """Feed streamed deltas; returns text safe to emit. Holds back the current partial line."""

    def __init__(self) -> None:
        self.buf = ""
        self.cut = False
        self.in_fence = False
        self.removed = False

    def _line(self, line: str) -> str | None:
        if _FENCE.match(line):
            self.in_fence = not self.in_fence
            return line
        if self.in_fence:
            return line
        if _HEAD.match(line):
            self.cut = True
            self.removed = True
            return None
        cleaned = clean_line(line)
        if cleaned != line.rstrip():
            self.removed = True
        if not cleaned and line.strip():
            return None
        return cleaned

    def feed(self, text: str) -> str:
        if self.cut or not text:
            return ""
        self.buf += text
        out: list[str] = []
        while "\n" in self.buf and not self.cut:
            line, self.buf = self.buf.split("\n", 1)
            kept = self._line(line)
            if kept is not None:
                out.append(kept + "\n")
        if self.cut:
            self.buf = ""
        return "".join(out)

    def flush(self) -> str:
        if self.cut:
            return ""
        line, self.buf = self.buf, ""
        kept = self._line(line) if line else ""
        return kept or ""


def strip_sources(text: str) -> str:
    s = SourceStripper()
    out = s.feed(text) + s.flush()
    return out.rstrip() + ("\n" if text.endswith("\n") else "")
