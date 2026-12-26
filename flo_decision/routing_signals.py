"""Shared names for CPU decision scores and scout policy signals."""

LANES = ("docs", "issues", "code", "web")
CATEGORIES = LANES + ("none",)

SIGNAL_KEYS = (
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
