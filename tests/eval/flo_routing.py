"""Offline first-scout diagnostic. No model generation, credentials or live tools."""

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from flo_decision.client import scores_to_answers  # noqa: E402
from flo_decision.routing_policy import build_mandate, parse_answers  # noqa: E402
from flo_decision.hints import lane_hints  # noqa: E402
from flo_decision.model import classify  # noqa: E402

TOOLS = {"search_kubeflow_docs": "docs", "search_github_issues": "issues", "search_kubeflow_code": "code"}


def previous_lanes(history):
    """Mirror the proxy. Only tools after the last historical user turn count."""
    lanes = []
    for message in history:
        if "user" in message:
            lanes.clear()
        if message.get("tool") in TOOLS:
            lanes.append(TOOLS[message["tool"]])
    return lanes


def evaluate_case(case):
    query = case["q"]
    previous = previous_lanes(case.get("history", []))
    scores = classify(query, previous)
    mandate = build_mandate(parse_answers(scores_to_answers(scores)), lane_hints(query)) if scores else {}
    expected = [TOOLS[t] for t in case["expect"].get("tools", [])]
    primary = mandate.get("primary")
    return {
        "id": case["id"],
        "expected": expected,
        "primary": primary,
        "required": mandate.get("required", []),
        "previous_lanes": previous,
        "outcome": "deferred" if not scores else ("accepted" if primary in expected else "miss"),
    }


def evaluate(*, details=False, use_history=True):
    cases = json.loads((HERE / "flo_eval_dataset.json").read_text(encoding="utf8"))["cases"]
    rows = [evaluate_case(c if use_history else dict(c, history=[])) for c in cases if c["expect"]["type"] == "call"]
    report = {
        "first_tool_cases": len(rows),
        "primary_in_accepted_set": sum(r["outcome"] == "accepted" for r in rows),
        "primary_outside_accepted_set": sum(r["outcome"] == "miss" for r in rows),
        "deferred_to_llm": sum(r["outcome"] == "deferred" for r in rows),
        "multiple_required": sum(len(r["required"]) > 1 for r in rows),
        "excluded_answer_or_no_call": len(cases) - len(rows),
    }
    if details:
        report["cases"] = rows
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--details", action="store_true", help="Include the per-case expected lanes, required set and outcome."
    )
    parser.add_argument(
        "--query-only",
        action="store_true",
        help="Ignore prior turns for comparison with the original query-only diagnostic.",
    )
    args = parser.parse_args()
    print(json.dumps(evaluate(details=args.details, use_history=not args.query_only), indent=2))
