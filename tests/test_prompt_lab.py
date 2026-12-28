"""Unit tests for the prompt lab scorer (tests/eval/prompt_lab.py)."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent / "eval"))
import prompt_lab


@pytest.mark.parametrize("case", prompt_lab.CASES, ids=lambda c: c["id"])
def test_empty_reply_never_passes(monkeypatch, case):
    # content is null when a thinking model spends max_tokens on reasoning.
    reply = json.dumps({"choices": [{"message": {"content": None, "reasoning_content": "..."}}]})
    monkeypatch.setattr(prompt_lab, "post_json", lambda *args, **kwargs: (reply, {}))
    args = SimpleNamespace(model="m", think=True, base_url="http://llm", timeout=1)

    row = prompt_lab.run_case(args, None, [], "system", case)

    assert row["pass"] is False
    assert "empty answer" in row["issues"]


def test_short_greeting_passes():
    row = prompt_lab.score({"expect": "greet"}, "Hi! What can I help with?", [])
    assert row["pass"] is True
    assert row["issues"] == []
