"""Version reranking in mcp-server/intent_router.py (Fixes #329)."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "docs-agent-mcp" / "mcp-server"))

import intent_router  # noqa: E402


def _hit(version="", content="", file_path=""):
    return {
        "distance": 0.5,
        "entity": {"version": version, "content_text": content, "file_path": file_path},
    }


def test_no_version_match_returns_no_hits():
    # #329 repro: "When was Kubeflow 1.9 released?" used to return 1.10 hits.
    hits = [_hit("1.10", "Kubeflow 1.10 released"), _hit("1.10", "Kubeflow 1.10 notes")]
    assert intent_router.rerank_for_version_match(hits, "When was Kubeflow 1.9 released?", 5) == []


def test_version_match_returns_only_matching_hits():
    hits = [_hit("1.10", "Kubeflow 1.10"), _hit("1.9", "Kubeflow 1.9"), _hit("1.10", "more 1.10")]
    result = intent_router.rerank_for_version_match(hits, "When was Kubeflow 1.9 released?", 5)
    assert [h["entity"]["version"] for h in result] == ["1.9"]


def test_release_date_plan_returns_no_hits_without_match():
    plan = intent_router.pick_search_plan("When was Kubeflow 1.9 released?")
    assert plan.prefer_version_match is True
    hits = [_hit("1.10", "Kubeflow 1.10")]
    assert intent_router.rerank_hits_after_search(plan, hits, "When was Kubeflow 1.9 released?", 5) == []


def test_query_without_version_keeps_hits():
    hits = [_hit("1.10", "Kubeflow 1.10"), _hit("1.9", "Kubeflow 1.9")]
    assert intent_router.rerank_for_version_match(hits, "When was Kubeflow released?", 5) == hits


def test_substring_version_does_not_match():
    # "1.1" is a substring of "1.10" — it must not match.
    entity = {"version": "1.10", "content_text": "", "file_path": ""}
    assert intent_router.entity_matches_version(entity, ["1.1"]) is False
    assert intent_router.entity_matches_version({**entity, "version": "1.1"}, ["1.1"]) is True
    # Same for the other substring traps: 21.1, and v1beta1 vs v1beta10.
    assert intent_router.entity_matches_version({**entity, "version": "21.1"}, ["1.1"]) is False
    assert (
        intent_router.entity_matches_version({"version": "v1beta10", "content_text": "", "file_path": ""}, ["v1beta1"])
        is False
    )


def test_patch_version_matches():
    # A 1.1 query keeps 1.1.0 hits: a patch release is still that version line.
    entity = {"version": "1.1.0", "content_text": "", "file_path": ""}
    assert intent_router.entity_matches_version(entity, ["1.1"]) is True


def test_v_prefixed_version_matches():
    entity = {"version": "1.9", "content_text": "", "file_path": ""}
    assert intent_router.entity_matches_version(entity, ["v1.9"]) is True


def test_v_prefixed_entity_matches_bare_query():
    # Spec sentence: a 1.1 query keeps v1.1 docs.
    entity = {"version": "v1.9", "content_text": "", "file_path": ""}
    assert intent_router.entity_matches_version(entity, ["1.9"]) is True


def test_version_in_content_or_path_matches():
    hit = _hit("", "Kubeflow 1.9 release notes", "/docs/releases/1.9/index.md")
    assert intent_router.entity_matches_version(hit["entity"], ["1.9"]) is True
