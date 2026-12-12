"""Query routing and post-search reranking in mcp-server/intent_router.py.

Expectations come from the module's docstrings and comments ("first matching
branch wins", "newest release_date first; tie-break by search score", ...),
not from whatever the functions currently return.
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "docs-agent-mcp" / "mcp-server"))

import intent_router  # noqa: E402
from intent_router import (  # noqa: E402
    KEYWORD_FETCH_LIMIT,
    LATEST_RELEASE_FETCH_LIMIT,
    RetrievalPlan,
    boost_release_docs,
    downgrade_plan_for_collection,
    merge_release_and_general_hits,
    pick_search_plan,
    rerank_by_release_date,
    rerank_for_version_match,
    rerank_hits_after_search,
    retrieval_metadata,
)


def hit(hit_id, distance=0.5, **entity):
    return {"id": hit_id, "distance": distance, "entity": entity}


def ids(hits):
    return [h["id"] for h in hits]


# --- pick_search_plan ---------------------------------------------------------


@pytest.mark.parametrize(
    "query",
    [
        "compare Katib and Optuna",
        "KServe versus Seldon",
        "difference between Trainer and Training Operator",
        "Kubeflow 1.9 and 1.10 changes",
    ],
)
def test_comparison_queries_use_hybrid_with_keyword_depth(query):
    plan = pick_search_plan(query)

    assert plan.intent == "comparison"
    assert plan.retrieval_mode == "hybrid"
    assert plan.candidate_depth == KEYWORD_FETCH_LIMIT


def test_release_date_question_prefers_version_match():
    plan = pick_search_plan("When was Kubeflow 1.9 released?")

    assert plan.intent == "release_date"
    assert plan.retrieval_mode == "bm25"
    assert plan.candidate_depth == LATEST_RELEASE_FETCH_LIMIT
    assert plan.prefer_version_match is True
    assert plan.rerank_by_release_date is False


@pytest.mark.parametrize(
    "query",
    [
        "what is the latest Kubeflow release",
        "which Katib version is current",
        "newest Kubeflow Pipelines",
        "most recent Trainer docs",
        "which Python versions are supported",
        "what is in the new release",
        "notes for the recent release",
        "what changes in the upcoming release",
        "when is the next release",
        "what was in the last release",
    ],
)
def test_latest_or_current_query_filters_release_notes_and_sorts_by_date(query):
    plan = pick_search_plan(query)

    assert plan.intent == "temporal"
    assert plan.retrieval_mode == "bm25"
    assert plan.filter_expr == 'doc_type == "release"'
    assert plan.rerank_by_release_date is True
    assert plan.candidate_depth == LATEST_RELEASE_FETCH_LIMIT
    # Release notes alone do not answer "is X in the latest release?"
    assert plan.add_general_hits is True


@pytest.mark.parametrize(
    "query",
    [
        "install kfp 2.5.0",
        "katib v1beta1 experiment spec",
        "set spec.runPolicy.cleanPodPolicy",
        "pipeline step failed with OOM",
        "notebook spawn hits a timeout",
    ],
)
def test_exact_version_config_key_or_error_uses_bm25(query):
    plan = pick_search_plan(query)

    assert plan.intent == "exact"
    assert plan.retrieval_mode == "bm25"
    assert plan.candidate_depth == KEYWORD_FETCH_LIMIT


# "e.g." / "i.e." match the dotted-config-key regex, but they are sentence
# abbreviations and must not reroute conceptual questions to exact/BM25.
@pytest.mark.parametrize(
    "query",
    [
        "How do I pass secrets to a pipeline step, e.g. an API token?",
        "Explain how caching works, i.e. when steps are skipped",
        "E.g. how do I cache pipeline steps?",
        "How do I cache steps...e.g. with Redis?",
        "Explain caching...i.e. when steps are skipped",
    ],
)
def test_sentence_abbreviations_do_not_trigger_exact_routing(query):
    plan = pick_search_plan(query)

    assert plan.intent == "conceptual"
    assert plan.retrieval_mode == "hybrid"


def test_real_config_key_beside_abbreviation_stays_exact():
    plan = pick_search_plan("How do I set spec.replicas, e.g. to 3?")

    assert plan.intent == "exact"
    assert plan.retrieval_mode == "bm25"


# The abbreviation stripper must not remove i.e/e.g segments inside a real
# dotted key: "foo.i.enabled" is a key, not "foo" plus the abbreviation "i.e".
@pytest.mark.parametrize(
    "query",
    [
        "How do I set foo.i.enabled?",
        "How do I set foo.i.e.enabled?",
        "How do I set foo.e.g.enabled?",
        "How do I set e.g.enabled?",
        "How do I set i.e.enabled?",
        "How do I set ...e.g.enabled?",
    ],
)
def test_config_key_segments_that_look_like_abbreviations_stay_exact(query):
    plan = pick_search_plan(query)

    assert plan.intent == "exact"
    assert plan.retrieval_mode == "bm25"


@pytest.mark.parametrize("query", ["how does Katib tune hyperparameters", "explain the KServe architecture"])
def test_conceptual_queries_use_hybrid_without_candidate_depth(query):
    plan = pick_search_plan(query)

    assert plan.intent == "conceptual"
    assert plan.retrieval_mode == "hybrid"
    assert plan.candidate_depth is None


def test_unmatched_query_falls_back_to_general_hybrid():
    plan = pick_search_plan("Kubeflow notebooks")

    assert plan.intent == "general"
    assert plan.retrieval_mode == "hybrid"
    assert plan.filter_expr == ""


@pytest.mark.parametrize(
    "query, expected_intent",
    [
        # compare/vs is checked before every other rule
        ("compare the latest releases", "comparison"),
        # release-date wording is checked before latest/current
        ("when was the latest release", "release_date"),
        # latest/current is checked before exact version
        ("is 1.9 the current release", "temporal"),
        # error wording is checked before how/why
        ("how do I fix this timeout error", "exact"),
    ],
)
def test_first_matching_rule_wins(query, expected_intent):
    assert pick_search_plan(query).intent == expected_intent


# --- downgrade_plan_for_collection -------------------------------------------

TEMPORAL = pick_search_plan("latest Kubeflow release")


@pytest.mark.parametrize("mode", ["bm25", "hybrid"])
def test_collection_without_bm25_falls_back_to_plain_dense(mode):
    plan = RetrievalPlan(
        intent="temporal",
        retrieval_mode=mode,
        reason="r",
        candidate_depth=50,
        filter_expr='doc_type == "release"',
        rerank_by_release_date=True,
        prefer_version_match=True,
    )

    downgraded = downgrade_plan_for_collection(plan, has_bm25=False, has_release_fields=True)

    assert downgraded.retrieval_mode == "dense"
    assert downgraded.filter_expr == ""
    assert downgraded.rerank_by_release_date is False
    assert downgraded.prefer_version_match is False
    assert downgraded.candidate_depth is None
    assert "dense fallback" in downgraded.reason
    assert downgraded.intent == "temporal"


def test_collection_without_release_fields_drops_release_filter_and_reranks():
    downgraded = downgrade_plan_for_collection(TEMPORAL, has_bm25=True, has_release_fields=False)

    assert downgraded.retrieval_mode == "bm25"
    assert downgraded.candidate_depth == TEMPORAL.candidate_depth
    assert downgraded.filter_expr == ""
    assert downgraded.rerank_by_release_date is False
    assert downgraded.prefer_version_match is False


def test_capable_collection_keeps_the_plan():
    assert downgrade_plan_for_collection(TEMPORAL, has_bm25=True, has_release_fields=True) == TEMPORAL


# --- reranking ----------------------------------------------------------------


def test_boost_release_docs_moves_release_notes_first_keeping_order():
    hits = [hit(1, doc_type="guide"), hit(2, doc_type="release"), hit(3), hit(4, doc_type="release")]

    assert ids(boost_release_docs(hits)) == [2, 4, 1, 3]


def test_boost_release_docs_without_release_notes_is_unchanged():
    hits = [hit(1), hit(2, doc_type="guide")]

    assert boost_release_docs(hits) == hits


def test_rerank_by_release_date_puts_newest_first_and_undated_last():
    hits = [
        hit(1, release_date=1_700_000_000),
        hit(2),
        hit(3, release_date=1_720_000_000),
        hit(4, release_date=1_710_000_000),
    ]

    assert ids(rerank_by_release_date(hits, top_k=10)) == [3, 4, 1, 2]


def test_rerank_by_release_date_breaks_ties_by_score():
    hits = [hit(1, 0.2, release_date=1), hit(2, 0.9, release_date=1)]

    assert ids(rerank_by_release_date(hits, top_k=10)) == [2, 1]


def test_rerank_by_release_date_trims_to_top_k():
    hits = [hit(i, release_date=i) for i in range(5)]

    assert ids(rerank_by_release_date(hits, top_k=2)) == [4, 3]


def test_rerank_by_release_date_without_dates_only_trims():
    hits = [hit(1), hit(2), hit(3)]

    assert ids(rerank_by_release_date(hits, top_k=2)) == [1, 2]


@pytest.mark.parametrize(
    "entity",
    [
        {"version": "1.9"},
        {"content_text": "Kubeflow 1.9 was released in July"},
        {"file_path": "content/en/docs/releases/kubeflow-1.9.md"},
        {"content_text": "see v1.9 notes"},
    ],
)
def test_rerank_for_version_match_keeps_hits_mentioning_the_version(entity):
    hits = [hit(1, version="1.8"), hit(2, **entity)]

    assert ids(rerank_for_version_match(hits, "when was v1.9 released", top_k=5)) == [2]


def test_rerank_for_version_match_keeps_all_hits_when_none_match():
    hits = [hit(1, version="1.7"), hit(2, version="1.8"), hit(3)]

    assert ids(rerank_for_version_match(hits, "when was 1.9 released", top_k=2)) == [1, 2]


def test_rerank_for_version_match_without_version_only_trims():
    hits = [hit(1), hit(2), hit(3)]

    assert ids(rerank_for_version_match(hits, "when was Katib released", top_k=2)) == [1, 2]


def test_temporal_rerank_orders_by_release_date_over_doc_type():
    hits = [hit(1, release_date=1_730_000_000), hit(2, doc_type="release", release_date=1_700_000_000), hit(3)]

    reranked = rerank_hits_after_search(TEMPORAL, hits, "latest release", top_k=3)

    assert ids(reranked) == [1, 2, 3]


def test_temporal_rerank_without_release_dates_puts_release_notes_first():
    # A collection without release fields drops the date rerank, so the boost decides.
    plan = downgrade_plan_for_collection(TEMPORAL, has_bm25=True, has_release_fields=False)
    hits = [hit(1, doc_type="guide"), hit(2, doc_type="release"), hit(3)]

    assert ids(rerank_hits_after_search(plan, hits, "latest release", top_k=3)) == [2, 1, 3]


# --- merge_release_and_general_hits -------------------------------------------


def test_merge_gives_general_hits_at_most_half_the_slots():
    release = [hit(i, doc_type="release") for i in range(1, 6)]
    general = [hit(i) for i in range(11, 16)]

    assert ids(merge_release_and_general_hits(release, general, top_k=5)) == [1, 2, 3, 11, 12]


def test_merge_drops_general_hits_already_in_release_hits():
    release = [hit(1, doc_type="release"), hit(2, doc_type="release")]
    general = [hit(2), hit(3)]

    assert ids(merge_release_and_general_hits(release, general, top_k=4)) == [1, 2, 3]


def test_merge_lets_either_side_fill_unused_slots():
    many = [hit(i) for i in range(11, 16)]

    assert ids(merge_release_and_general_hits([hit(1)], many, top_k=4)) == [1, 11, 12, 13]
    assert ids(merge_release_and_general_hits([hit(i) for i in range(1, 6)], [], top_k=4)) == [1, 2, 3, 4]


def test_release_date_rerank_filters_to_version_matches():
    plan = pick_search_plan("When was Kubeflow 1.9 released?")
    hits = [hit(1, version="1.8"), hit(2, version="1.9"), hit(3, version="1.9.1")]

    assert ids(rerank_hits_after_search(plan, hits, "When was Kubeflow 1.9 released?", top_k=5)) == [2, 3]


def test_plans_without_rerank_flags_only_trim():
    plan = pick_search_plan("install kfp 2.5.0")
    hits = [hit(i) for i in range(10)]

    assert ids(rerank_hits_after_search(plan, hits, "install kfp 2.5.0", top_k=3)) == [0, 1, 2]


def test_retrieval_metadata_reports_plan_and_extras():
    meta = retrieval_metadata(TEMPORAL, candidate_depth=50, filter_fallback=True)

    assert meta == {
        "retrieval_mode": "bm25",
        "intent": "temporal",
        "reason": TEMPORAL.reason,
        "candidate_depth": 50,
        "filter_fallback": True,
    }


def test_configmap_aliases_match_fetch_limits():
    assert intent_router.AUTO_TEMPORAL_CANDIDATE_DEPTH == LATEST_RELEASE_FETCH_LIMIT
    assert intent_router.AUTO_BM25_CANDIDATE_DEPTH == KEYWORD_FETCH_LIMIT
