"""Compose model scores and deterministic hints into a scout policy."""

from __future__ import annotations

from typing import Any

from flo_decision.routing_signals import CATEGORIES, SIGNAL_KEYS

HIGH_SCORE = 0.7
LOW_SCORE = 0.3
SECONDARY_LANE_THRESHOLD = 0.25

LANE_SIGNAL = {"docs": "need_docs", "issues": "need_issues", "code": "need_code", "web": "need_web"}


def _signal_score(answers: dict[str, Any], key: str) -> float | None:
    v = (answers.get(key) or {}).get("score")
    return float(v) if isinstance(v, (int, float)) else None


def should_search_web(scores: dict[str, float | None]) -> bool:
    """Web fires ONLY for (a) low docs-full confidence OR (b) non-straightforward beyond docs."""
    if (scores.get("cites_issue_or_pr") or 0) >= HIGH_SCORE:
        return False
    docs_full = scores.get("docs_fully_answers")
    insufficient_docs = docs_full is not None and docs_full < LOW_SCORE
    needs_external_context = (
        (scores.get("non_straightforward_beyond_docs") or 0) >= HIGH_SCORE
        or (scores.get("asks_external_comparison") or 0) >= HIGH_SCORE
    )
    if (scores.get("need_web") or 0) >= HIGH_SCORE and (insufficient_docs or needs_external_context):
        return True
    if needs_external_context:
        return True
    if insufficient_docs:
        local = max(scores.get("need_docs") or 0, scores.get("need_issues") or 0, scores.get("need_code") or 0)
        return local < HIGH_SCORE
    return False


def select_categories(
    category: str | None,
    category_probs: dict[str, Any] | None,
    scores: dict[str, float | None],
) -> set[str]:
    categories: set[str] = set()
    for key, cat in (("need_docs", "docs"), ("need_issues", "issues"), ("need_code", "code")):
        p = scores.get(key)
        if p is not None and p >= HIGH_SCORE:
            categories.add(cat)
    if (scores.get("cites_issue_or_pr") or 0) >= HIGH_SCORE:
        categories.add("issues")
    if should_search_web(scores):
        categories.add("web")
    if isinstance(category_probs, dict) and category_probs:
        ranked = sorted(
            ((k, float(v)) for k, v in category_probs.items() if k in CATEGORIES),
            key=lambda kv: kv[1],
            reverse=True,
        )
        for name, p in ranked[:2]:
            if name in ("none", "web"):
                continue
            if name == ranked[0][0] or p > SECONDARY_LANE_THRESHOLD:
                categories.add(name)
    elif category in CATEGORIES and category not in ("none", "web"):
        categories.add(category)

    needs = scores.get("needs_retrieval")
    if needs is not None and needs < LOW_SCORE:
        return {"none"}
    if not categories:
        if category == "none" or (needs is not None and needs < HIGH_SCORE):
            return {"none"}
        if category in CATEGORIES and category != "web":
            return {category}
        return {"none"}
    categories.discard("none")
    return categories or {"none"}


def parse_answers(body: dict[str, Any]) -> dict[str, Any]:
    answers = body.get("answers") or {}
    category = (answers.get("category") or {}).get("choice")
    category_probs = (answers.get("category") or {}).get("probabilities")
    scores = {k: _signal_score(answers, k) for k in SIGNAL_KEYS}
    composed = select_categories(category, category_probs, scores)

    primary = category if category in CATEGORIES else "none"
    needs = scores.get("needs_retrieval")
    if needs is not None and needs < LOW_SCORE:
        primary = "none"
    elif primary == "web":
        if not should_search_web(scores):
            local_scores = sorted(
                [
                    ("docs", scores.get("need_docs") or 0),
                    ("issues", scores.get("need_issues") or 0),
                    ("code", scores.get("need_code") or 0),
                ],
                key=lambda x: x[1],
                reverse=True,
            )
            if local_scores[0][1] >= LOW_SCORE:
                primary = local_scores[0][0]
            elif composed - {"none", "web"}:
                primary = next(iter(sorted(composed - {"none", "web"})))
            else:
                primary = "docs"
    elif primary == "none" and needs is not None and needs >= HIGH_SCORE and composed - {"none"}:
        primary = next(iter(sorted(composed - {"none"})))

    return {
        "pred_category": category,
        "primary": primary,
        "selected_categories": sorted(composed),
        "category_probs": category_probs,
        "signal_scores": scores,
    }


LOCAL_LANES = ("docs", "issues", "code")
REQUIRED_LANE_THRESHOLD = 0.2
MIN_ISSUE_SCORE = 0.5
OPTIONAL_LANE_THRESHOLD = 0.3
WEB_NEED_THRESHOLD = 0.6
WEB_COMPLEXITY_THRESHOLD = 0.5


def lane_score(lane: str, parsed: dict[str, Any]) -> float:
    scores = parsed["signal_scores"]
    probs = parsed.get("category_probs") or {}
    score = max(scores.get(LANE_SIGNAL[lane]) or 0.0, float(probs.get(lane) or 0.0))
    if lane == "issues":
        score = max(score, scores.get("cites_issue_or_pr") or 0.0)
    return score


def web_policy(scores: dict[str, float | None], hints: dict[str, Any]) -> str:
    """Decide whether web search is required, optional or disabled for this turn."""
    cited = (scores.get("cites_issue_or_pr") or 0) >= HIGH_SCORE
    if hints.get("pasted_incident"):
        return "optional" if hints.get("web_chip") or hints.get("names_web") else "off"
    if hints.get("web_chip") or hints.get("names_web"):
        return "required"
    if not cited and (scores.get("asks_external_comparison") or 0) >= HIGH_SCORE:
        return "required"
    if (
        not cited
        and (scores.get("need_web") or 0) >= WEB_NEED_THRESHOLD
        and (scores.get("non_straightforward_beyond_docs") or 0) >= WEB_COMPLEXITY_THRESHOLD
    ):
        return "optional"
    return "off"


def should_skip_retrieval(parsed: dict[str, Any], hints: dict[str, Any]) -> bool:
    scores = parsed["signal_scores"]
    if (scores.get("needs_retrieval") if scores.get("needs_retrieval") is not None else 1) < LOW_SCORE:
        return True
    if hints.get("names_lanes") or hints.get("pasted_incident"):
        return False
    no_retrieval_score = float((parsed.get("category_probs") or {}).get("none") or 0)
    if parsed["primary"] == "none" and not hints.get("web_chip"):
        no_retrieval_score = max(no_retrieval_score, 0.5)
    return no_retrieval_score >= 0.5 and all((scores.get(LANE_SIGNAL[lane]) or 0) < HIGH_SCORE for lane in LOCAL_LANES)


def build_mandate(
    parsed: dict[str, Any],
    hints: dict[str, Any] | None = None,
    cap: int = 3,
    optional_cap: int = 2,
    source: str = "router",
) -> dict[str, Any]:
    """Rank required and optional scouts within the per-turn limits."""
    hints = hints or {}
    scores = parsed["signal_scores"]
    probs = parsed.get("category_probs") or {}
    web = web_policy(scores, hints)

    if should_skip_retrieval(parsed, hints):
        return _format_mandate([], [], "none", None, parsed, source)

    required_lanes: set[str] = set(lane for lane in hints.get("names_lanes", []) if lane in LOCAL_LANES)
    if hints.get("pasted_incident"):
        required_lanes.add("issues")
    for lane in LOCAL_LANES:
        if (scores.get(LANE_SIGNAL[lane]) or 0) >= HIGH_SCORE or float(probs.get(lane) or 0) > REQUIRED_LANE_THRESHOLD:
            required_lanes.add(lane)
    if (
        (scores.get("cites_issue_or_pr") or 0) >= HIGH_SCORE
        or (scores.get("need_issues") or 0) >= MIN_ISSUE_SCORE
    ):
        required_lanes.add("issues")
    primary = parsed["primary"] if parsed["primary"] in LOCAL_LANES else None
    if primary is None:
        primary = max(LOCAL_LANES, key=lambda lane: lane_score(lane, parsed))
    required_lanes.add(primary)

    required = sorted(required_lanes, key=lambda lane: (lane != primary, -lane_score(lane, parsed)))
    web_reason = None
    if web == "required":
        required = (["web"] + required)[:cap] if hints.get("web_chip") or hints.get("names_web") else (required[: cap - 1] + ["web"])
        web_reason = "chip" if hints.get("web_chip") else ("user_asked" if hints.get("names_web") else "external_comparison")
    else:
        required = required[:cap]

    optional = [
        lane for lane in sorted(LOCAL_LANES, key=lambda lane: -lane_score(lane, parsed))
        if lane not in required and lane_score(lane, parsed) >= OPTIONAL_LANE_THRESHOLD
    ]
    if web == "optional" and "web" not in required:
        optional = ["web"] + optional
        web_reason = "optional"
    optional = optional[:optional_cap]

    primary_lane = "web" if required and required[0] == "web" else primary
    return _format_mandate(required, optional, primary_lane, web_reason, parsed, source)


def _format_mandate(
    required: list[str],
    optional: list[str],
    primary: str,
    web_reason: str | None,
    parsed: dict[str, Any],
    source: str,
) -> dict[str, Any]:
    signals = {
        k: round(v, 2)
        for k, v in (parsed.get("signal_scores") or {}).items()
        if isinstance(v, (int, float)) and v >= LOW_SCORE
    }
    return {
        "required": required,
        "optional": optional,
        "primary": primary,
        "web_reason": web_reason,
        "signals": signals,
        "source": source,
    }
