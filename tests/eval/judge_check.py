"""Check the eval's judges against labelled cases.

staging_eval.py asks a judge model whether each answer is grounded (gated) and which of its
claims the retrieved text supports (faithfulness, not gated). This compares the judge's
replies on the cases in judge_labels.json with the verdicts written there. It is a report,
not a gate. Standard library only.

  # Ask the judge about every labelled case, keep its raw replies, and compare
  kubectl -n ml-infra port-forward svc/llm-judge 8082:80
  JUDGE_URL=http://localhost:8082/v1/chat/completions \\
    python tests/eval/judge_check.py run --log replies.jsonl

  # Compare saved replies again, without a model (after changing a label or the parser)
  python tests/eval/judge_check.py replay replies.jsonl

The log has the format staging_eval.py writes when JUDGE_LOG is set, which is also where to
find real answers worth labelling. Replies about cases that are not labelled are ignored.

The judge words claims its own way, so each of its claims is paired with the most similar
labelled claim (ROUGE-L of at least MIN_SIMILARITY). Claims left over on either side are
counted on their own, not as disagreements about support.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import staging_eval as se

LABELS = Path(__file__).with_name("judge_labels.json")
MIN_SIMILARITY = 0.5


def load_labels(path: Path = LABELS) -> dict[str, dict]:
    return {c["id"]: c for c in json.loads(path.read_text(encoding="utf-8"))["cases"]}


def load_replies(path: Path) -> list[dict]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def pair_claims(judged: list[dict], labelled: list[dict]) -> list[tuple[dict, dict]]:
    """(judge claim, labelled claim) pairs, most similar first, each claim used once."""
    ranked = sorted(
        (-se.rouge_l(j["claim"], want["claim"]), ji, li)
        for ji, j in enumerate(judged)
        for li, want in enumerate(labelled)
    )
    pairs, used_j, used_l = [], set(), set()
    for distance, ji, li in ranked:
        if -distance >= MIN_SIMILARITY and ji not in used_j and li not in used_l:
            used_j.add(ji)
            used_l.add(li)
            pairs.append((judged[ji], labelled[li]))
    return pairs


def share(claims: list[dict]) -> float:
    return sum(c["supported"] for c in claims) / len(claims)


def compare(labels: dict[str, dict], replies: list[dict]) -> dict:
    """Judge against label, for every logged reply about a labelled case."""
    faith = {"replies": 0, "unreadable": 0, "paired": 0, "agree": 0, "false_yes": 0, "false_no": 0}
    faith |= {"not_listed": 0, "not_labelled": 0, "no_claims": 0, "no_claims_right": 0}
    grounded = {"replies": 0, "unreadable": 0, "agree": 0, "too_high": 0, "too_low": 0}
    scores, details, ignored, stale, seen = [], [], 0, set(), {"faithfulness": set(), "grounded": set()}
    rank = {"no": 0, "partial": 1, "yes": 2}

    for entry in replies:
        case, name = labels.get(entry.get("case")), entry.get("judge")
        if not case or name not in seen:
            ignored += 1
            continue
        if any(entry.get(k) != case[k] for k in ("q", "context", "answer")):
            stale.add(case["id"])  # the case was edited after this reply
            continue
        if name == "grounded" and "grounded" not in case:
            continue
        seen[name].add(case["id"])
        counts = faith if name == "faithfulness" else grounded
        counts["replies"] += 1
        try:
            if entry.get("error"):
                raise ValueError(entry["error"])
            verdict = se.parse_claims(entry["reply"]) if name == "faithfulness" else se.parse_verdict(entry["reply"])
            if name == "grounded" and verdict["grounded"] not in rank:
                raise ValueError(f"no verdict in reply: {str(entry['reply'])[:80]!r}")
        except (ValueError, KeyError, TypeError, AttributeError) as e:
            counts["unreadable"] += 1
            details.append(f"{case['id']}: {name}: unreadable reply: {e}")
            continue

        if name == "grounded":
            diff = rank[verdict["grounded"]] - rank[case["grounded"]]
            grounded["agree" if not diff else "too_high" if diff > 0 else "too_low"] += 1
            if diff:
                details.append(f"{case['id']}: grounded: judge {verdict['grounded']}, label {case['grounded']}")
            continue

        want = case["claims"]
        if not want:
            faith["no_claims"] += 1
            faith["no_claims_right"] += not verdict
        elif verdict:
            scores.append((share(verdict), share(want)))
        pairs = pair_claims(verdict, want)
        faith["paired"] += len(pairs)
        for got, label in pairs:
            if got["supported"] == label["supported"]:
                faith["agree"] += 1
                continue
            faith["false_yes" if got["supported"] else "false_no"] += 1
            said, should = ("yes" if c["supported"] else "no" for c in (got, label))
            wording = "" if got["claim"] == label["claim"] else f" (label: {label['claim']!r})"
            details.append(f"{case['id']}: supported: judge {said}, label {should}: {got['claim']!r}{wording}")
        paired = [id(c) for pair in pairs for c in pair]
        for kind, claims in (("not_labelled", verdict), ("not_listed", want)):
            for c in claims:
                if id(c) not in paired:
                    faith[kind] += 1
                    details.append(f"{case['id']}: claim {kind.replace('_', ' ')}: {c['claim']!r}")

    if scores:
        faith["mean_score"] = round(sum(got for got, _ in scores) / len(scores), 3)
        faith["mean_label"] = round(sum(label for _, label in scores) / len(scores), 3)
        faith["scored"] = len(scores)
    wanted = {"faithfulness": set(labels), "grounded": {i for i, c in labels.items() if "grounded" in c}}
    return {
        "faithfulness": faith,
        "grounded": grounded,
        "missing": {name: sorted(wanted[name] - seen[name]) for name in seen},
        "stale": sorted(stale),
        "ignored": ignored,
        "details": details,
    }


def render(result: dict) -> str:
    f, g = result["faithfulness"], result["grounded"]
    lines = [
        f"faithfulness: {f['replies']} replies, {f['unreadable']} unreadable",
        f"  same verdict as the label      {f['agree']} of {f['paired']} paired claims",
        f"  judge yes, label no            {f['false_yes']}  (raises the score)",
        f"  judge no, label yes            {f['false_no']}  (lowers the score)",
        f"  labelled claims not listed     {f['not_listed']}",
        f"  listed claims without a label  {f['not_labelled']}",
        f"  no claims to list              {f['no_claims_right']} of {f['no_claims']} replies right",
    ]
    if "scored" in f:
        lines.append(
            f"  mean score                     {f['mean_score']} (labels: {f['mean_label']}, {f['scored']} replies)"
        )
    lines += [
        f"grounded: {g['replies']} replies, {g['unreadable']} unreadable",
        f"  same verdict as the label      {g['agree']} of {g['replies'] - g['unreadable']}",
        f"  judge higher / lower           {g['too_high']} / {g['too_low']}",
    ]
    if result["details"]:
        lines += ["", "Differences:", *(f"  {d}" for d in result["details"])]
    for name, ids in result["missing"].items():
        if ids:
            lines.append(f"no {name} reply for: {', '.join(ids)}")
    if result["stale"]:
        lines.append(f"skipped, edited since they were logged: {', '.join(result['stale'])}")
    if result["ignored"]:
        lines.append(f"ignored {result['ignored']} replies about other cases")
    return "\n".join(lines)


def ask(labels: dict[str, dict], log: Path, repeats: int) -> None:
    """Send every labelled case to both judges; staging_eval writes the replies to log."""
    se.JUDGE_LOG, se.FAITHFULNESS = str(log), True
    print(f"asking {se.JUDGE_MODEL} at {se.JUDGE_URL} about {len(labels)} cases, {repeats} time(s)", file=sys.stderr)
    for _ in range(repeats):
        for c in labels.values():
            case = {"id": c["id"], "q": c["q"], "expect": {"type": "call"}}
            out = {"context": c["context"], "answer": c["answer"]}
            if "grounded" in c:
                se.judge(case, out)
            se.faithfulness(case, out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="ask the judge about the labelled cases, then compare")
    run.add_argument("--log", type=Path, required=True, help="new file for the raw replies")
    run.add_argument("--repeats", type=int, default=1)
    replay = sub.add_parser("replay", help="compare saved replies, offline")
    replay.add_argument("log", type=Path)
    args = parser.parse_args(argv)

    labels = load_labels()
    if args.command == "run":
        try:
            os.close(os.open(args.log, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        except OSError as e:
            parser.error(f"cannot create {args.log}: {e.strerror}")
        ask(labels, args.log, args.repeats)
    try:
        result = compare(labels, load_replies(args.log))
    except (OSError, ValueError) as e:
        parser.error(f"cannot read {args.log}: {e}")
    print(render(result))
    readable = sum(result[name]["replies"] - result[name]["unreadable"] for name in ("faithfulness", "grounded"))
    return 0 if readable else 1  # disagreeing is a finding; having nothing to compare is a failure


if __name__ == "__main__":
    sys.exit(main())
