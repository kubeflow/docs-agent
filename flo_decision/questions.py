"""Decision model `questions` body for Flo scout routing (stdlib only)."""

from __future__ import annotations

from typing import Any

LANES = ("docs", "issues", "code", "web")
CATEGORIES = LANES + ("none",)

_CAT_DOCS = {
    "what": (
        "FIRST CHOICE for official Kubeflow documentation: install, upgrade, versioned "
        "releases in docs, concepts, configuration, component how-tos, compile/cache/"
        "notebook defaults, and feature pages that live in the docs index — including "
        "'what's new in X.Y' when that page is documentation, not a blog announcement"
    ),
    "not_for": (
        "Tracked bugs / #NNNN / PR threads; external product comparisons; "
        "press-style release blogs when the ask is explicitly current-event news"
    ),
    "examples": [
        "How do I install Kubeflow 1.10 on Kubernetes?",
        "What is a Profile?",
        "How do I configure Katib hyperparameter tuning?",
        "How do I compile a Kubeflow Pipeline?",
        "What is new in Kubeflow Pipelines 2.4?",
        "What Kubernetes versions does Kubeflow 1.9 support?",
        "What is the default notebook volume size?",
        "How do I enable pipeline step caching?",
        "What does parallelTrialCount do in Katib?",
        "How do I configure a KServe InferenceService?",
    ],
}
_CAT_ISSUES = {
    "what": "Tracked bugs, open/closed status, #NNNN or PR threads, product regressions and crash symptoms",
    "not_for": "Generic install howto; asking what a file or CRD contains; official docs feature pages",
    "examples": [
        "InferenceService deploymentMode cannot be changed",
        "ml-pipeline OOMKilled after 2.4.1",
        "is #10391 still open?",
        "notebooks#1011 WorkspaceKinds 403 for non-admin users",
    ],
}
_CAT_CODE = {
    "what": "Source, YAML/manifests, CRD fields, repo paths, defaults set in files",
    "not_for": "Status of a GitHub issue; official docs howto; release blog announcements",
    "examples": [
        "What does the sklearn InferenceService example look like?",
        "What maxTrialCount does examples/v1beta1/hp-tuning/random.yaml set?",
    ],
}
_CAT_WEB = {
    "role": "CONDITIONAL_ONLY",
    "what": (
        "Fire ONLY when (a) confidence is low that official docs fully answer the ask, "
        "OR (b) the ask is non-straightforward: complex/multi-part, external-live beyond "
        "local docs (outside product comparison, press/blog announcement, off-index "
        "Discussion/URL). Never prefer web as the default or blanket fallback."
    ),
    "not_for": (
        "Straightforward docs howtos (use docs); #NNNN / PR / tracked bug (use issues); "
        "YAML/CRD/file contents (use code); any ask docs/issues/code can fully cover"
    ),
    "examples": [
        "How does Kubeflow compare to Vertex AI for pipelines?",
        "Fetch this Discussion URL for maintainer nuance not in docs",
        "Multi-part ask spanning a blog matrix plus an off-index community page",
    ],
}
_CAT_NONE = {
    "what": "Greeting, chitchat, off-topic, or no retrieval needed",
    "not_for": "Any Kubeflow how-to, bug, code, or live/external info ask",
    "examples": ["hi", "thanks", "bye"],
}

CATEGORY_CRITERIA: dict[str, dict[str, Any]] = {
    "docs": _CAT_DOCS,
    "issues": _CAT_ISSUES,
    "code": _CAT_CODE,
    "web": _CAT_WEB,
    "none": _CAT_NONE,
}

TOOL_CRITERIA: dict[str, dict[str, Any]] = {
    "search_kubeflow_docs": {**_CAT_DOCS, "via": "MCP search over the Kubeflow docs index"},
    "search_github_issues": {**_CAT_ISSUES, "via": "MCP search over indexed GitHub issues"},
    "search_kubeflow_code": {**_CAT_CODE, "via": "MCP search over source and YAML manifests"},
    "web_search": {**_CAT_WEB, "via": "MCP public web search (SearXNG)"},
    "web_fetch": {
        "what": "Fetch one specific public URL for live/external page content",
        "not_for": "Open-ended search with no URL; local docs/issues/code asks",
        "examples": ["Fetch https://github.com/kserve/kserve/discussions/3505"],
        "via": "MCP web_fetch",
    },
    "flo-docs-worker": {**_CAT_DOCS, "via": "Scout worker that calls search_kubeflow_docs"},
    "flo-issues-worker": {**_CAT_ISSUES, "via": "Scout worker that calls search_github_issues"},
    "flo-code-worker": {**_CAT_CODE, "via": "Scout worker that calls search_kubeflow_code"},
    "flo-web-worker": {**_CAT_WEB, "via": "Scout worker that calls web_search / web_fetch"},
    "none": _CAT_NONE,
}

TOOL_TO_CAT = {
    "search_kubeflow_docs": "docs",
    "search_github_issues": "issues",
    "search_kubeflow_code": "code",
    "web_search": "web",
    "web_fetch": "web",
    "flo-docs-worker": "docs",
    "flo-issues-worker": "issues",
    "flo-code-worker": "code",
    "flo-web-worker": "web",
    "none": "none",
}

NOUL_KEYS = (
    "needs_retrieval",
    "need_docs",
    "docs_fully_answers",
    "need_issues",
    "need_code",
    "need_web",
    "cites_issue_or_pr",
    "non_straightforward_beyond_docs",
    "asks_external_comparison",
)

_FOLLOWUP_NOTE = (
    " If `previous_user_query` is present, it is the prior turn; use it only to resolve "
    "follow-ups like 'and for v2?' — route the current `user_query`."
)


def _noul(instructions: str, true: str, false: str) -> dict[str, Any]:
    return {"type": "noul", "instructions": instructions, "criteria": {"true": true, "false": false}}


def build_questions(include_tool: bool = False, followup_note: bool = True) -> dict[str, Any]:
    """System One questions. `include_tool=True` reproduces the 140-gold harness body exactly."""
    note = _FOLLOWUP_NOTE if followup_note else ""
    questions: dict[str, Any] = {}
    if include_tool:
        questions["tool"] = {
            "type": "choice",
            "instructions": (
                "Which single Flo tool or scout best serves `user_query`? "
                "Default to docs/issues/code (search_* or flo-*-worker). "
                "Do NOT pick web as primary. Web tools only if docs likely cannot fully "
                "answer OR the ask is complex/multi-part/external-live beyond local docs."
            ),
            "criteria": TOOL_CRITERIA,
        }
    questions["category"] = {
        "type": "choice",
        "instructions": (
            "Which primary retrieval category fits `user_query`? "
            "Default docs for straightforward documentation asks; else issues or code. "
            "Never choose web as the primary default." + note
        ),
        "criteria": CATEGORY_CRITERIA,
    }
    questions["needs_retrieval"] = _noul(
        "Does `user_query` need any retrieval tool (docs, issues, code, or web)?" + note,
        "Needs retrieval to answer",
        "Greeting, chitchat, or no retrieval needed",
    )
    questions["need_docs"] = _noul(
        "Does `user_query` need official Kubeflow docs (install, upgrade, versioned "
        "feature pages, concepts, config, compile/cache/notebook how-tos)?",
        "Official docs howto, versioned feature page, or concept",
        "Not a docs ask",
    )
    questions["docs_fully_answers"] = _noul(
        "High confidence that official Kubeflow docs alone fully answer `user_query` "
        "(straightforward docs coverage)?",
        "Docs alone fully answer with high confidence",
        "Low confidence docs fully cover it",
    )
    questions["need_issues"] = _noul(
        "Does `user_query` need GitHub issues for a tracked bug, regression, or open/closed status?",
        "Tracked bug / status / regression",
        "Not an issues ask",
    )
    questions["need_code"] = _noul(
        "Does `user_query` need source code, YAML manifests, or CRD field defaults?",
        "Needs code or manifest content",
        "Does not need code",
    )
    questions["need_web"] = _noul(
        "Should web fire? ONLY if (a) low confidence docs fully answer, OR "
        "(b) non-straightforward: complex/multi-part/external-live beyond local docs. "
        "False for straightforward docs/issues/code asks.",
        "Web fire condition (a) or (b) met",
        "Do not fire web",
    )
    questions["cites_issue_or_pr"] = _noul(
        "Does `user_query` cite a GitHub issue or PR number (e.g. #NNNN, PR #, repo#NNNN)?",
        "Cites issue or PR number",
        "No issue/PR citation",
    )
    questions["non_straightforward_beyond_docs"] = _noul(
        "Is `user_query` non-straightforward beyond local docs: complex/multi-part, "
        "external product comparison, or live/press content outside the docs index?",
        "Complex/multi-part/external-live beyond local docs",
        "Straightforward local docs/issues/code ask",
    )
    questions["asks_external_comparison"] = _noul(
        "Does `user_query` compare Kubeflow to an external product or outside ecosystem?",
        "External comparison",
        "No external comparison",
    )
    return questions
