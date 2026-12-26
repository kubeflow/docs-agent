"""Thought parts must not be scored as the user-visible answer."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from flo_research_e2e import is_thought_part  # noqa: E402


def test_thought_flag_on_part():
    assert is_thought_part({"kind": "text", "text": "plan", "thought": True})
    assert is_thought_part({"kind": "text", "text": "plan", "metadata": {"kagent_thought": True}})
    assert is_thought_part(
        {"kind": "text", "text": "plan"},
        {"metadata": {"kagent_thought": True}},
    )


def test_answer_text_is_not_thought():
    assert not is_thought_part({"kind": "text", "text": "No exact match was found, see #1258."})
    assert not is_thought_part({"kind": "text", "text": "x", "thought": False})


def test_visible_answer_skips_thoughts_and_duplicate_final():
    from flo_research_e2e import artifact_answer_delta, visible_answer_delta

    thought_ev = {
        "kind": "status-update",
        "status": {
            "message": {
                "role": "agent",
                "metadata": {"kagent_adk_partial": True},
                "parts": [{"kind": "text", "text": "The user is asking", "metadata": {"kagent_thought": True}}],
            }
        },
    }
    assert visible_answer_delta(thought_ev, "") == ""

    partial = {
        "kind": "status-update",
        "status": {
            "message": {
                "role": "agent",
                "metadata": {"kagent_adk_partial": True},
                "parts": [{"kind": "text", "text": "No exact match #1258."}],
            }
        },
    }
    acc = visible_answer_delta(partial, "")
    assert acc == "No exact match #1258."
    replay = {
        "kind": "status-update",
        "status": {
            "message": {
                "role": "agent",
                "metadata": {"kagent_adk_partial": False},
                "parts": [{"kind": "text", "text": "No exact match #1258. extra CoT flo_issues_worker"}],
            }
        },
    }
    assert visible_answer_delta(replay, acc) == ""

    art = {
        "kind": "artifact-update",
        "artifact": {
            "parts": [
                {"kind": "text", "text": "plan ", "metadata": {"kagent_thought": True}},
                {"kind": "text", "text": "answer #1258"},
            ]
        },
    }
    assert artifact_answer_delta(art) == "answer #1258"
