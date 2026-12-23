"""Compose model scores and deterministic hints into a scout policy."""

from __future__ import annotations

from typing import Any

from flo_decision.questions import CATEGORY_CRITERIA, NOUL_KEYS, TOOL_TO_CAT

NOUL_YES = 0.7
NOUL_NO = 0.3
SECOND_LANE_P = 0.25

LANE_NOUL = {"docs": "need_docs", "issues": "need_issues", "code": "need_code", "web": "need_web"}


def _noul(answers: dict[str, Any], key: str) -> float | None:
    v = (answers.get(key) or {}).get("noul")
    return float(v) if isinstance(v, (int, float)) else None


def web_fire_ok(noul: dict[str, float | None]) -> bool:
    """Web fires ONLY for (a) low docs-full confidence OR (b) non-straightforward beyond docs."""
    if (noul.get("cites_issue_or_pr") or 0) >= NOUL_YES:
        return False
    docs_full = noul.get("docs_fully_answers")
    cond_a = docs_full is not None and docs_full < NOUL_NO
    cond_b = (
        (noul.get("non_straightforward_beyond_docs") or 0) >= NOUL_YES
        or (noul.get("asks_external_comparison") or 0) >= NOUL_YES
    )
    if (noul.get("need_web") or 0) >= NOUL_YES and (cond_a or cond_b):
        return True
    if cond_b:
        return True
    if cond_a:
        local = max(noul.get("need_docs") or 0, noul.get("need_issues") or 0, noul.get("need_code") or 0)
        return local < NOUL_YES
    return False


def compose_set(
    category: str | None,
    category_probs: dict[str, Any] | None,
    noul: dict[str, float | None],
) -> set[str]:
    cats: set[str] = set()
    for key, cat in (("need_docs", "docs"), ("need_issues", "issues"), ("need_code", "code")):
        p = noul.get(key)
        if p is not None and p >= NOUL_YES:
            cats.add(cat)
    if (noul.get("cites_issue_or_pr") or 0) >= NOUL_YES:
        cats.add("issues")
    if web_fire_ok(noul):
        cats.add("web")
    if isinstance(category_probs, dict) and category_probs:
        ranked = sorted(
            ((k, float(v)) for k, v in category_probs.items() if k in CATEGORY_CRITERIA),
            key=lambda kv: kv[1],
            reverse=True,
        )
        for name, p in ranked[:2]:
            if name in ("none", "web"):
                continue
            if name == ranked[0][0] or p > SECOND_LANE_P:
                cats.add(name)
    elif category in CATEGORY_CRITERIA and category not in ("none", "web"):
        cats.add(category)

    needs = noul.get("needs_retrieval")
    if needs is not None and needs < NOUL_NO:
        return {"none"}
    if not cats:
        if category == "none" or (needs is not None and needs < NOUL_YES):
            return {"none"}
        if category in CATEGORY_CRITERIA and category != "web":
            return {category}
        return {"none"}
    cats.discard("none")
    return cats or {"none"}


def parse_answers(body: dict[str, Any]) -> dict[str, Any]:
    answers = body.get("answers") or {}
    tool = (answers.get("tool") or {}).get("choice")
    category = (answers.get("category") or {}).get("choice")
    category_probs = (answers.get("category") or {}).get("probabilities")
    noul = {k: _noul(answers, k) for k in NOUL_KEYS}
    composed = compose_set(category, category_probs, noul)

    primary = category if category in CATEGORY_CRITERIA else TOOL_TO_CAT.get(tool or "", "none")
    needs = noul.get("needs_retrieval")
    if needs is not None and needs < NOUL_NO:
        primary = "none"
    elif primary == "web":
        if not web_fire_ok(noul):
            local_scores = sorted(
                [
                    ("docs", noul.get("need_docs") or 0),
                    ("issues", noul.get("need_issues") or 0),
                    ("code", noul.get("need_code") or 0),
                ],
                key=lambda x: x[1],
                reverse=True,
            )
            if local_scores[0][1] >= NOUL_NO:
                primary = local_scores[0][0]
            elif composed - {"none", "web"}:
                primary = next(iter(sorted(composed - {"none", "web"})))
            else:
                primary = "docs"
    elif primary == "none" and needs is not None and needs >= NOUL_YES and composed - {"none"}:
        primary = next(iter(sorted(composed - {"none"})))

    return {
        "pred_tool": tool,
        "pred_category": category,
        "primary": primary,
        "pred_cats_noul": sorted(composed),
        "tool_probs": (answers.get("tool") or {}).get("probabilities"),
        "category_probs": category_probs,
        "noul_raw": noul,
    }


LOCAL_LANES = ("docs", "issues", "code")
CHOICE_LANE_P = 0.2
ISSUES_NOUL_MIN = 0.5
OPTIONAL_MIN = 0.3
WEB_OPT_NEED = 0.6
WEB_OPT_NONSTRAIGHT = 0.5


def lane_score(lane: str, parsed: dict[str, Any]) -> float:
    noul = parsed["noul_raw"]
    probs = parsed.get("category_probs") or {}
    score = max(noul.get(LANE_NOUL[lane]) or 0.0, float(probs.get(lane) or 0.0))
    if lane == "issues":
        score = max(score, noul.get("cites_issue_or_pr") or 0.0)
    return score


def web_policy(noul: dict[str, float | None], hints: dict[str, Any]) -> str:
    """'required' | 'optional' | 'off'. A web scout costs 15-40 s, so it is forced only on an
    explicit ask; low docs confidence alone fired web on generic error strings (140-gold)."""
    cited = (noul.get("cites_issue_or_pr") or 0) >= NOUL_YES
    if hints.get("pasted_incident"):
        return "optional" if hints.get("web_chip") or hints.get("names_web") else "off"
    if hints.get("web_chip") or hints.get("names_web"):
        return "required"
    if not cited and (noul.get("asks_external_comparison") or 0) >= NOUL_YES:
        return "required"
    if (
        not cited
        and (noul.get("need_web") or 0) >= WEB_OPT_NEED
        and (noul.get("non_straightforward_beyond_docs") or 0) >= WEB_OPT_NONSTRAIGHT
    ):
        return "optional"
    return "off"


def is_none(parsed: dict[str, Any], hints: dict[str, Any]) -> bool:
    noul = parsed["noul_raw"]
    if (noul.get("needs_retrieval") if noul.get("needs_retrieval") is not None else 1) < NOUL_NO:
        return True
    if hints.get("names_lanes") or hints.get("pasted_incident"):
        return False
    p_none = float((parsed.get("category_probs") or {}).get("none") or 0)
    if parsed["primary"] == "none" and not hints.get("web_chip"):
        p_none = max(p_none, 0.5)
    return p_none >= 0.5 and all((noul.get(LANE_NOUL[lane]) or 0) < NOUL_YES for lane in LOCAL_LANES)


def build_mandate(
    parsed: dict[str, Any],
    hints: dict[str, Any] | None = None,
    cap: int = 3,
    optional_cap: int = 2,
    source: str = "router",
) -> dict[str, Any]:
    """P1 policy (Red/Blue pass 2): required = primary + strong local lanes + issue cues +
    Choice lanes; web forced only on explicit asks; optional = remaining plausible lanes."""
    hints = hints or {}
    noul = parsed["noul_raw"]
    probs = parsed.get("category_probs") or {}
    web = web_policy(noul, hints)

    if is_none(parsed, hints):
        return _mandate([], [], "none", None, parsed, source)

    req: set[str] = set(lane for lane in hints.get("names_lanes", []) if lane in LOCAL_LANES)
    if hints.get("pasted_incident"):
        req.add("issues")
    for lane in LOCAL_LANES:
        if (noul.get(LANE_NOUL[lane]) or 0) >= NOUL_YES or float(probs.get(lane) or 0) > CHOICE_LANE_P:
            req.add(lane)
    if (
        (noul.get("cites_issue_or_pr") or 0) >= NOUL_YES
        or (noul.get("need_issues") or 0) >= ISSUES_NOUL_MIN
    ):
        req.add("issues")
    primary = parsed["primary"] if parsed["primary"] in LOCAL_LANES else None
    if primary is None:
        primary = max(LOCAL_LANES, key=lambda lane: lane_score(lane, parsed))
    req.add(primary)

    required = sorted(req, key=lambda lane: (lane != primary, -lane_score(lane, parsed)))
    web_reason = None
    if web == "required":
        required = (["web"] + required)[:cap] if hints.get("web_chip") or hints.get("names_web") else (required[: cap - 1] + ["web"])
        web_reason = "chip" if hints.get("web_chip") else ("user_asked" if hints.get("names_web") else "external_comparison")
    else:
        required = required[:cap]

    optional = [
        lane for lane in sorted(LOCAL_LANES, key=lambda lane: -lane_score(lane, parsed))
        if lane not in required and lane_score(lane, parsed) >= OPTIONAL_MIN
    ]
    if web == "optional" and "web" not in required:
        optional = ["web"] + optional
        web_reason = "optional"
    optional = optional[:optional_cap]

    out_primary = "web" if required and required[0] == "web" else primary
    return _mandate(required, optional, out_primary, web_reason, parsed, source)


def _mandate(
    required: list[str],
    optional: list[str],
    primary: str,
    web_reason: str | None,
    parsed: dict[str, Any],
    source: str,
) -> dict[str, Any]:
    signals = {
        k: round(v, 2)
        for k, v in (parsed.get("noul_raw") or {}).items()
        if isinstance(v, (int, float)) and v >= NOUL_NO
    }
    return {
        "required": required,
        "optional": optional,
        "primary": primary,
        "web_reason": web_reason,
        "signals": signals,
        "source": source,
    }
