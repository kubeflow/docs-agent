"""Pre-merge eval of a pull request, reported as a PR comment.

A maintainer comments /eval on a PR (.github/workflows/pr-eval.yaml). That builds the
PR's MCP image and labels the PR `eval` and `eval-sha:<sha>`; Argo CD then deploys that
commit into the preview namespace and starts this script from main in
docs-agent-staging (see deploy/argocd/apps/docs-agent-pr-eval.yaml). It:

1. waits until every Deployment in the preview namespace is rolled out and the MCP
   server runs the PR's image,
2. runs the staging eval (staging_eval.evaluate) against staging, which runs main, and
   then against the preview, so both are measured with the same model, index and judge
   (main first, so nothing the PR deploys can load the shared services during main's run),
3. posts a comparison to the PR, with public Langfuse traces for every case,
4. tries to remove both labels. The /eval workflow's release job removes them too when
   this comment appears, so the token only needs to comment; Argo CD then tears the
   preview down.

The script, the dataset and the judge come from main, so a PR cannot change how it is
graded. Standard library only.

Environment (besides staging_eval's):
  PR_NUMBER, HEAD_SHA        the PR and the commit under test
  EXPECTED_IMAGE_TAG         MCP image tag the preview must run (pr-<n>-<sha8>)
  PREVIEW_NAMESPACE          default docs-agent-preview
  BASELINE_NAMESPACE         default docs-agent-staging
  MCP_DEPLOYMENT             default mcp-kubeflow-docs
  READY_TIMEOUT              seconds to wait for the preview (default 1200)
  GITHUB_TOKEN               may comment on GITHUB_REPO (Secret pr-eval-github, key
                             token); the workflow removes the labels once it does.
                             Optional: without it, or if GitHub rejects it, the report
                             is only printed to the log and the eval still succeeds;
                             the labels then stay until removed by hand or by the
                             /eval workflow after 3 hours.
  EVAL_LABEL                 default eval
  REPEAT_MAIN                "1" runs main a second time, after the PR, and marks the cases
                             whose verdict changed between the two runs of main (default off).
                             It is not recorded as a Langfuse experiment; the agents still
                             send their own traces
  JOB_TIMEOUT                the Job's activeDeadlineSeconds (default 5400); a second run of
                             main still going 15 minutes before it is dropped
  LANGFUSE_UI_URL            public Langfuse URL used in links
"""

from __future__ import annotations

import json
import os
import re
import signal
import ssl
import sys
import threading
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request

import staging_eval as se

PR_NUMBER = os.getenv("PR_NUMBER", "")
HEAD_SHA = os.getenv("HEAD_SHA", "")
EXPECTED_TAG = os.getenv("EXPECTED_IMAGE_TAG", "")
PREVIEW_NS = os.getenv("PREVIEW_NAMESPACE", "docs-agent-preview")
BASELINE_NS = os.getenv("BASELINE_NAMESPACE", "docs-agent-staging")
MCP_DEPLOYMENT = os.getenv("MCP_DEPLOYMENT", "mcp-kubeflow-docs")
READY_TIMEOUT = int(os.getenv("READY_TIMEOUT", "1200"))
GITHUB_TOKEN = os.getenv("GITHUB_TOKEN", "")
EVAL_LABEL = os.getenv("EVAL_LABEL", "eval")
LANGFUSE_UI = os.getenv("LANGFUSE_UI_URL", "").rstrip("/")
REPEAT_MAIN = os.getenv("REPEAT_MAIN", "") == "1"
JOB_TIMEOUT = int(os.getenv("JOB_TIMEOUT", "5400"))
# Kept free at the end of the Job, to post the report and for the Pod startup before STARTED.
REPORT_RESERVE = 900
STARTED = time.time()
MARKER = "<!-- flo-pr-eval -->"

GROUNDED_RANK = {"yes": 2, "partial": 1, "no": 0}


# ----- Kubernetes (service-account token, read-only) ---------------------------------------

SA = "/var/run/secrets/kubernetes.io/serviceaccount"


def kube_get(path: str) -> dict:
    with open(f"{SA}/token") as f:
        token = f.read().strip()
    ctx = ssl.create_default_context(cafile=f"{SA}/ca.crt")
    req = urllib.request.Request(f"https://kubernetes.default.svc{path}", headers={"Authorization": f"Bearer {token}"})
    with urllib.request.urlopen(req, timeout=20, context=ctx) as r:
        return json.loads(r.read())


def image_tag(deployment: dict) -> str:
    image = deployment["spec"]["template"]["spec"]["containers"][0]["image"]
    return image.rsplit(":", 1)[-1] if ":" in image.rsplit("/", 1)[-1] else ""


def rolled_out(deployment: dict) -> bool:
    spec, status = deployment["spec"], deployment.get("status", {})
    want = spec.get("replicas", 1)
    return (
        status.get("observedGeneration", 0) >= deployment["metadata"].get("generation", 0)
        and status.get("updatedReplicas", 0) == want
        and status.get("availableReplicas", 0) == want
        and status.get("replicas", 0) == want
    )


def preview_problem(deployments: list[dict]) -> str | None:
    """Why the preview is not ready yet, or None when it is."""
    by_name = {d["metadata"]["name"]: d for d in deployments}
    mcp = by_name.get(MCP_DEPLOYMENT)
    if not mcp:
        return f"no {MCP_DEPLOYMENT} Deployment yet"
    if EXPECTED_TAG and image_tag(mcp) != EXPECTED_TAG:
        return f"{MCP_DEPLOYMENT} runs {image_tag(mcp) or '?'}, waiting for {EXPECTED_TAG}"
    for agent in se.AGENTS.values():
        if agent not in by_name:
            return f"no {agent} Deployment yet"
    for name, d in by_name.items():
        if not rolled_out(d):
            return f"{name} is still rolling out"
    return None


def wait_for_preview() -> None:
    deadline, problem = time.time() + READY_TIMEOUT, "not checked"
    while time.time() < deadline:
        try:
            problem = preview_problem(kube_get(f"/apis/apps/v1/namespaces/{PREVIEW_NS}/deployments")["items"])
        except (urllib.error.URLError, OSError, KeyError) as e:
            problem = f"cannot read Deployments: {e}"
        if problem is None:
            return
        print(f"preview not ready: {problem}")
        time.sleep(20)
    raise RuntimeError(f"preview {PREVIEW_NS} not ready after {READY_TIMEOUT}s: {problem}")


def baseline_revision() -> str:
    """Staging tags its MCP image with the short SHA of the main commit it runs."""
    try:
        return image_tag(kube_get(f"/apis/apps/v1/namespaces/{BASELINE_NS}/deployments/{MCP_DEPLOYMENT}"))
    except (urllib.error.URLError, OSError, KeyError) as e:
        print(f"warn: baseline revision unknown: {e}", file=sys.stderr)
        return ""


def baseline_snapshot() -> dict | None:
    """What staging runs (uid, generation and image per Deployment), or None if that is not settled."""
    try:
        items = kube_get(f"/apis/apps/v1/namespaces/{BASELINE_NS}/deployments")["items"]
        by_name = {d["metadata"]["name"]: d for d in items}
        deployments = [by_name[name] for name in (MCP_DEPLOYMENT, *se.AGENTS.values())]
        if not all(rolled_out(d) for d in deployments):
            return None
        meta = [d["metadata"] for d in deployments]
        return {m["name"]: (m["uid"], m["generation"], image_tag(d)) for m, d in zip(meta, deployments, strict=True)}
    except Exception as e:  # only the optional second run needs this
        print(f"warn: cannot read the staging Deployments: {e}", file=sys.stderr)
        return None


# ----- Comparison ----------------------------------------------------------------------


def case_state(row: dict) -> dict:
    judge = row.get("judge") or {}
    return {
        "routing": bool(row["routing"]),
        "fidelity": row.get("fidelity"),
        "grounded": judge.get("grounded"),
        "error": bool(row["out"].get("error")),
        "reason": judge.get("reason", ""),
        "tools": [c["name"] for c in row["out"]["calls"]],
    }


def case_score(state: dict) -> tuple:
    """Higher is better: no error, then routing, then query fidelity, then groundedness."""
    return (
        not state["error"],
        state["routing"],
        state["fidelity"] is not False,
        GROUNDED_RANK.get(state["grounded"] or "", -1),
    )


def compare(base_rows: list[dict], pr_rows: list[dict]) -> dict:
    base = {r["case"]["id"]: case_state(r) for r in base_rows}
    pr = {r["case"]["id"]: case_state(r) for r in pr_rows}
    worse, better = [], []
    for cid in pr:
        if cid not in base:
            continue
        b, p = case_score(base[cid]), case_score(pr[cid])
        if p < b:
            worse.append(cid)
        elif p > b:
            better.append(cid)
    return {"base": base, "pr": pr, "worse": worse, "better": better}


def unstable_cases(first_rows: list[dict], second_rows: list[dict]) -> set[str]:
    """Cases that scored differently in two runs of main. Without an answer or a valid verdict there is no score."""
    diff = compare(first_rows, second_rows)

    def scored(cid: str) -> bool:
        states = (diff["base"][cid], diff["pr"][cid])
        # None: a case the judge does not grade, compared on routing only.
        return all(not s["error"] and s["grounded"] in (None, *GROUNDED_RANK) for s in states)

    return {cid for cid in diff["worse"] + diff["better"] if scored(cid)}


def fmt(v, digits=2) -> str:
    return "–" if v is None else f"{v:.{digits}f}" if isinstance(v, float) else str(v)


def delta(b, p) -> str:
    if not isinstance(b, (int, float)) or not isinstance(p, (int, float)):
        return ""
    d = p - b
    if abs(d) < 1e-9:
        return "0"
    return f"{d:+.2f}"


def plain(text: str, limit: int = 160) -> str:
    """Judge output is model text about PR-controlled answers: no markup, links or mentions."""
    text = re.sub(r"<[^>]*>|!\[|\]\(", " ", text or "")
    text = text.replace("@", "@\u200b").replace("|", "\\|").replace("`", "'")
    return " ".join(text.split())[:limit]


def describe(state: dict) -> str:
    if state["error"]:
        return "error"
    route = "routing ok" if state["routing"] else f"routing ✗ ({', '.join(state['tools']) or 'no tool'})"
    query = ", query lost key terms" if state["fidelity"] is False else ""
    return f"{route}{query}, grounded {state['grounded'] or '–'}"


def trace_link(recorded: dict, cid: str, project_id: str, label: str = "trace") -> str:
    item = (recorded or {}).get("items", {}).get(cid) or {}
    trace = item.get("agent_trace") or item.get("trace")
    if not (trace and LANGFUSE_UI and project_id):
        return ""
    return f"[{label}]({LANGFUSE_UI}/project/{project_id}/traces/{trace})"


def render(
    pr: str, head: str, base_rev: str, base: dict, cand: dict, project_id: str, repeat: dict | None = None
) -> str:
    bs, ps = base["summary"], cand["summary"]
    diff = compare(base["rows"], cand["rows"])
    unstable = unstable_cases(base["rows"], repeat["rows"]) if repeat else set()
    metrics = [
        ("Tool routing", "routing"),
        ("Query fidelity", "query_fidelity"),
        ("Grounded (judge)", "grounded"),
        ("Answers the question (judge)", "answers"),
        ("Errors", "errors"),
        ("Latency p50 (s)", "latency_p50_s"),
        ("Latency p95 (s)", "latency_p95_s"),
    ]
    lines = [
        MARKER,
        f"### Flo eval: #{pr} at `{head[:8]}` vs main at `{(base_rev or '?')[:8]}`",
        "",
        "| | main | this PR | Δ |",
        "|---|---:|---:|---:|",
    ]
    lines += [
        f"| {label} | {fmt(bs.get(k))} | {fmt(ps.get(k))} | {delta(bs.get(k), ps.get(k))} |" for label, k in metrics
    ]
    gates = ps["gates"]
    lines += [
        "",
        f"**Gates** (routing ≥ {gates['min_routing']}, grounded ≥ {gates['min_grounded']}, no errors): "
        + ("✅ pass" if ps["passed"] else "❌ fail"),
        "",
        f"**{len(diff['worse'])} case(s) got worse, {len(diff['better'])} got better** out of {ps['cases']}."
        + (
            f" One case moves a rate by {1 / ps['cases']:.2f}, and the model and judge vary a little between"
            " runs, so a single changed case is weak evidence; look at what changed in its trace."
            if ps["cases"]
            else ""
        ),
    ]
    if repeat:
        rs = repeat["summary"]
        lines += [
            "",
            f"**main vs main:** {len(unstable)} case(s) changed between two runs of main"
            f" (grounded {fmt(bs.get('grounded'))} and {fmt(rs.get('grounded'))}). They are marked ⚠️ if listed below.",
        ]
    for title, ids in (("Got worse", diff["worse"]), ("Got better", diff["better"])):
        if not ids:
            continue
        lines += [
            "",
            f"<details><summary>{title} ({len(ids)})</summary>",
            "",
            "| case | main | this PR | judge on this PR | traces |",
            "|---|---|---|---|---|",
        ]
        for cid in ids:
            b, p = diff["base"][cid], diff["pr"][cid]
            reason = plain(p["reason"])
            traces = " · ".join(
                t
                for t in (
                    trace_link(base.get("recorded"), cid, project_id, "main"),
                    trace_link(cand.get("recorded"), cid, project_id, "this PR"),
                )
                if t
            )
            mark = " ⚠️" if cid in unstable else ""
            lines.append(f"| `{cid}`{mark} | {describe(b)} | {describe(p)} | {reason} | {traces} |")
        lines += ["", "</details>"]
    links = []
    if LANGFUSE_UI and project_id and (cand.get("recorded") or {}).get("dataset_id"):
        links.append(
            f"[both runs in Langfuse]({LANGFUSE_UI}/project/{project_id}/datasets/{cand['recorded']['dataset_id']})"
            f" (experiments `{bs['run']}` and `{ps['run']}`)"
        )
    lines += [
        "",
        "Each trace link opens without a login and shows the agent's tool calls, the retrieved text and the"
        " answer. " + (" ".join(links) + " (maintainer login)." if links else ""),
        "",
        "<sub>Same model, index and judge for both runs; the dataset and this script come from main."
        " Commits pushed after `/eval` are not included; a maintainer can run `/eval` again.</sub>",
    ]
    return "\n".join(lines)


# ----- GitHub --------------------------------------------------------------------------


def github(method: str, path: str, body=None):
    headers = {"Accept": "application/vnd.github+json", "Authorization": f"Bearer {GITHUB_TOKEN}"}
    return se.http(method, f"https://api.github.com/repos/{se.REPO}{path}", body, headers, timeout=30)


def comment(text: str) -> None:
    """Best effort: the report is always in the log; posting it must not fail the eval."""
    print(text)
    if not GITHUB_TOKEN:
        print("warn: no GITHUB_TOKEN (Secret pr-eval-github), report not posted", file=sys.stderr)
        return
    try:
        github("POST", f"/issues/{PR_NUMBER}/comments", {"body": text})
    except (urllib.error.URLError, TimeoutError) as e:
        print(f"warn: report not posted: {e}", file=sys.stderr)


def release_preview() -> None:
    """Removing the label makes the ApplicationSets delete the preview and this Job."""
    if not GITHUB_TOKEN:
        return
    for label in (EVAL_LABEL, f"eval-sha:{HEAD_SHA}"):
        try:
            github("DELETE", f"/issues/{PR_NUMBER}/labels/{urllib.parse.quote(label)}")
        except (urllib.error.URLError, TimeoutError) as e:
            print(f"warn: could not remove label {label}: {e}", file=sys.stderr)


def langfuse_project_id() -> str:
    try:
        return (se.lf("GET", "/projects").get("data") or [{}])[0].get("id", "")
    except Exception as e:  # links are a convenience
        print(f"warn: Langfuse project id: {e}", file=sys.stderr)
        return ""


def repeat_main(base_rev: str, before: dict | None) -> dict | None:
    """A second run of main, or None. Nothing that happens here may cost the finished report.

    All of it runs in a daemon thread. This one only waits, until the cutoff or until SIGTERM
    (the Job deadline), which from here on sets a flag instead of raising: the report still has
    to be posted. The result only counts when staging is still the deployment the first run
    measured (before, from baseline_snapshot()).
    """
    if not REPEAT_MAIN:
        return None
    stop_at = STARTED + JOB_TIMEOUT - REPORT_RESERVE
    terminated, result = [], {}
    signal.signal(signal.SIGTERM, lambda *_: terminated.append(True))

    def run():
        try:
            if before is None or baseline_snapshot() != before:
                print("warn: staging changed or is rolling out, main not repeated", file=sys.stderr)
                return
            second = se.evaluate(BASELINE_NS, base_rev, run_prefix=f"pr-{PR_NUMBER} main repeat ", stop_at=stop_at)
            if baseline_snapshot() == before:
                result["run"] = second
            else:
                print("warn: staging changed during the second run of main, not compared", file=sys.stderr)
        except Exception as e:
            print(f"warn: second run of main failed: {e}", file=sys.stderr)

    worker = threading.Thread(target=run, daemon=True)
    if time.time() < stop_at:
        worker.start()
    while worker.is_alive() and not terminated and time.time() < stop_at:
        worker.join(1)
    if "run" not in result:
        print("warn: no second run of main to compare", file=sys.stderr)
    return result.get("run")


# ----- Main ----------------------------------------------------------------------------


def main() -> int:
    if not (PR_NUMBER and HEAD_SHA):
        print("PR_NUMBER and HEAD_SHA are required", file=sys.stderr)
        return 2
    # activeDeadlineSeconds and evictions stop the pod with SIGTERM; turn it into an
    # exception so the finally block still removes the label.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit("terminated"))
    try:
        wait_for_preview()
        base_rev = baseline_revision()
        # Recorded apart from the post-merge staging runs that promotions are judged on.
        se.ENVIRONMENT, se.PUBLIC_TRACES = "pr-eval", True
        before = baseline_snapshot() if REPEAT_MAIN else None
        base = se.evaluate(BASELINE_NS, base_rev, run_prefix=f"pr-{PR_NUMBER} main ")
        cand = se.evaluate(PREVIEW_NS, HEAD_SHA, run_prefix=f"pr-{PR_NUMBER} ")
        project_id = langfuse_project_id()
        repeat = repeat_main(base_rev, before)  # last: everything the report needs is ready
        comment(render(PR_NUMBER, HEAD_SHA, base_rev, base, cand, project_id, repeat))
        return 0
    except (Exception, SystemExit) as e:
        traceback.print_exc()
        comment(f"{MARKER}\n### Flo eval for `{HEAD_SHA[:8]}` could not run\n\n```\n{str(e)[:800]}\n```")
        return 1
    finally:
        release_preview()


if __name__ == "__main__":
    sys.exit(main())
