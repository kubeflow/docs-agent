"""Flo Research end-to-end suite over the live Research/Decision path (Hugo CORS proxy :18090 -> kagent -> flo-research).

Per query: scouts run and finish, answer text is clean (no Sources/URLs/scout names), scout packets
carry citations (sites) and token usage, official sources come first, third-party is labelled,
plus a per-query fact check. Read-only.
    Forward kagent-controller port 8083 to localhost and set FLO_EVAL_CONTROLLER_PORT
    and FLO_EVAL_USER for the test sessions. Keep the controller private.
    python tests/eval/flo_research_e2e.py --only kfp-manifests
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
import urllib.request
import uuid
from urllib.parse import urlencode, urlparse

RELAY = "http://127.0.0.1:18090"
BASE = RELAY + "/a2a/docs-agent/flo-research"
ORIGIN = "http://localhost:1313"


def relay_headers():
    request = urllib.request.Request(RELAY + "/api/session", method="POST", headers={"Origin": ORIGIN})
    with urllib.request.urlopen(request, timeout=15) as response:
        token = json.load(response)["access_token"]
    return {"Origin": ORIGIN, "Authorization": f"Bearer {token}"}


CHIP = "\n\n[WEB_MANDATE] Use flo-web-worker first on allowlisted live web, then answer."
OFFICIAL = re.compile(r"(^|\.)kubeflow\.org$|(^|\.)kserve\.org$")
OFFICIAL_GH = ("kubeflow", "kserve")

CASES = [
    {
        "id": "helm-install",
        "q": "How do I install Kubeflow with Helm?",
        "expect": [r"kubeflow/manifests"],
        "forbid": [r"typhoonzero(?![^.\n]*third)"],
    },
    {
        "id": "notebook-pvc",
        "q": "Find Notebook PVC size / storageClass defaults in the repo YAML",
        "expect": [r"5Gi"],
        "forbid": [r"my-pvc", r"ReadWriteMany", r"\b5\s?GB\b"],
    },
    {
        "id": "katib-webhook",
        "q": "Is Katib admission webhook denial a known GitHub issue after upgrade?",
        "expect": [r"#\d{3,}"],
        "forbid": [r"[Nn]o (matching )?GitHub issues? (was|were) found"],
    },
    {
        "id": "artifact-hub",
        "q": "Search the web for the Kubeflow Helm chart on Artifact Hub",
        "chip": True,
        "expect": [r"kubeflow/manifests", r"[Tt]hird[- ]party|[Uu]nverified"],
        "forbid": [r"official[^.\n]*typhoonzero"],
    },
    {
        "id": "kfp-manifests",
        "q": "How do I deploy Kubeflow Pipelines standalone with the kustomize manifests?",
        "expect": [r"kustomize|kubectl apply -k"],
        "forbid": [],
    },
    # Stress: generalization beyond the cases above (no per-source hardcode may be needed for these).
    {
        "id": "qflow-helm",
        "q": "Does Qflow have a Helm chart?",
        "chip": True,
        "expect": [r"(?i)helm"],
        "forbid": [r"(?i)official[^.\n]*(solmon|alexsparrow|kromanow94)"],
    },
    {
        "id": "kserve-chart",
        "q": "Search the web for the KServe Helm chart and who publishes it",
        "chip": True,
        "expect": [r"(?i)kserve"],
        "forbid": [],
    },
    {
        "id": "pypi-kfp",
        "q": "Search the web: who publishes the kfp package on PyPI?",
        "chip": True,
        "expect": [r"(?i)kfp"],
        "forbid": [],
    },
    {
        "id": "spark-chart",
        "q": "Search the web for the Spark Operator Helm chart",
        "chip": True,
        "expect": [r"(?i)spark"],
        "forbid": [],
    },
    {
        "id": "kserve-issue",
        "q": "Is KServe InferenceService stuck in Unknown status a known GitHub issue?",
        "expect": [r"(?i)issue|#\d+"],
        "forbid": [r"katib/katib|kserve/kserve/kserve"],
    },
    {
        "id": "katib-config",
        "q": "What are the default Katib controller settings in katib-config in the repo YAML?",
        "expect": [r"(?i)katib"],
        "forbid": [],
    },
]
NON_OFFICIAL = {"third-party", "incubator", "unverified"}

ANSWER_FORBID = [
    (r"(?im)^\W*(sources?|references|citations)\W*:?\s*$", "sources heading"),
    (r"(?i)\bsources?\s*:", "inline Sources:"),
    (r"https?://", "url in answer"),
    (r"flo_\w+_worker|\b(docs|issues|code|web) (scout|worker|packet)", "scout/tool name"),
]


def _walk(o, out):
    if isinstance(o, str) and o[:1] == "{":
        try:
            o = json.loads(o)
        except json.JSONDecodeError:
            return
    if isinstance(o, dict):
        fr = o.get("function_response") or o.get("functionResponse")
        if isinstance(fr, dict):
            out.append(fr)
        for v in o.values():
            _walk(v, out)
    elif isinstance(o, list):
        for v in o:
            _walk(v, out)


def subsession_sites(sid: str) -> dict:
    """Inspect only a returned scout ID on a private controller port-forward."""
    port = int(os.environ["FLO_EVAL_CONTROLLER_PORT"])
    query = urlencode({"user_id": os.environ["FLO_EVAL_USER"]})
    url = f"http://127.0.0.1:{port}/api/sessions/{uuid.UUID(sid)}?{query}"
    with urllib.request.urlopen(url, timeout=30) as r:
        data = json.loads(r.read())
    frs: list[dict] = []
    _walk(data, frs)
    urls, rows, trace = [], [], []
    for fr in frs:
        resp = fr.get("response") or {}
        sc = resp.get("structuredContent") or {}
        for c in sc.get("citations") or []:
            if str(c.get("url", "")).startswith("http"):
                urls.append(c["url"])
        for part in resp.get("content") or []:
            try:
                body = json.loads(part.get("text") or "")
            except (TypeError, json.JSONDecodeError):
                continue
            if isinstance(body, dict):
                rows += [x for x in body.get("results") or [] if isinstance(x, dict) and x.get("url")]
                if body.get("url") and body.get("source"):
                    rows.append(body)
                trace += body.get("trace") or []
    urls += [x["url"] for x in rows]
    return {
        "tools": [fr.get("name") for fr in frs],
        "urls": list(dict.fromkeys(urls)),
        "web_rows": rows,
        "trace": trace,
    }


def provenance(url: str) -> str:
    u = urlparse(url)
    host = (u.hostname or "").lower()
    parts = [p for p in (u.path or "").split("/") if p]
    if OFFICIAL.search(host):
        return "official"
    if host in ("github.com", "raw.githubusercontent.com") and parts and parts[0].lower() in OFFICIAL_GH:
        return "official"
    return "third-party"


def is_thought_part(part: dict, container: dict | None = None) -> bool:
    """A2A thought parts (reasoning) are not the user-visible answer."""
    md = part.get("metadata") if isinstance(part.get("metadata"), dict) else {}
    cmd = (container or {}).get("metadata") if isinstance((container or {}).get("metadata"), dict) else {}
    return part.get("thought") is True or md.get("kagent_thought") is True or cmd.get("kagent_thought") is True


def visible_answer_delta(ev: dict, acc_text: str) -> str:
    """Match chatbot.js: non-thought status/message text; skip the non-partial replay."""
    st = ev.get("status") or {}
    message_obj = ev.get("message") or st.get("message") or {}
    if not isinstance(message_obj, dict) or message_obj.get("role") == "user":
        return ""
    md = message_obj.get("metadata") if isinstance(message_obj.get("metadata"), dict) else {}
    is_partial = md.get("kagent_adk_partial") is not False
    if (not is_partial) and acc_text:
        return ""
    out = []
    for p in message_obj.get("parts") or []:
        if p.get("kind") != "text" or not p.get("text"):
            continue
        if is_thought_part(p, message_obj):
            continue
        out.append(p["text"])
    return "".join(out)


def artifact_answer_delta(ev: dict) -> str:
    """Fallback when kagent puts the answer only on artifact-update (still skip thoughts)."""
    if ev.get("kind") != "artifact-update":
        return ""
    art = ev.get("artifact") or {}
    out = []
    for p in art.get("parts") or []:
        if p.get("kind") != "text" or not p.get("text"):
            continue
        if is_thought_part(p, art):
            continue
        out.append(p["text"])
    return "".join(out)


def run(case: dict) -> dict:
    q = case["q"] + (CHIP if case.get("chip") else "")
    body = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "message/stream",
        "params": {"message": {"role": "user", "parts": [{"kind": "text", "text": q}], "messageId": str(uuid.uuid4())}},
    }
    req = urllib.request.Request(
        BASE,
        data=json.dumps(body).encode(),
        method="POST",
        headers={**relay_headers(), "Content-Type": "application/json", "Accept": "text/event-stream"},
    )
    t0 = time.time()
    running, done, packets, tokens, subs = set(), {}, [], 0, []
    status_final, artifact_final, state, first_step = "", "", None, None
    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            ev = json.loads(line[5:]).get("result") or {}
            st = ev.get("status") or {}
            state = st.get("state") or state
            art = ev.get("artifact") or {}
            status_final += visible_answer_delta(ev, status_final)
            artifact_final += artifact_answer_delta(ev)
            for m in [st.get("message") or {}, art]:
                for p in m.get("parts") or []:
                    if p.get("kind") == "data" and isinstance(p.get("data"), dict) and p["data"].get("name"):
                        d = p["data"]
                        first_step = first_step or round(time.time() - t0, 1)
                        if d.get("response"):
                            resp_obj = d["response"]
                            done[d.get("id") or d["name"]] = d["name"]
                            if resp_obj.get("subagent_session_id"):
                                subs.append((d["name"], resp_obj["subagent_session_id"]))
                            tokens += int(((resp_obj.get("kagent_usage_metadata") or {}).get("totalTokenCount")) or 0)
                            try:
                                packets.append(json.loads(resp_obj.get("result") or "{}"))
                            except (TypeError, json.JSONDecodeError):
                                packets.append({"raw": str(resp_obj.get("result"))[:200]})
                        else:
                            running.add(d.get("id") or d["name"])
    final = status_final or artifact_final
    latency = round(time.time() - t0, 1)

    cites = [c for pk in packets for c in (pk.get("citations") or []) if isinstance(c, dict) and c.get("url")]
    findings = [f for pk in packets for f in (pk.get("findings") or []) if isinstance(f, str)]
    sites: dict[str, dict] = {}
    for name, sid in subs:
        try:
            sites[name.split("__")[-1]] = subsession_sites(sid)
        except Exception as e:  # noqa: BLE001
            sites[name.split("__")[-1]] = {"error": str(e)[:120], "urls": [], "web_rows": [], "trace": []}
    site_urls = [u for s in sites.values() for u in s["urls"]]
    web_rows = [r for s in sites.values() for r in s["web_rows"]]
    tiers = [provenance(u) for u in site_urls]
    # Generic: text that names a non-official publisher (from the tool's own provenance) must label it.
    owners = {
        str(r.get("publisher", "")).split("/")[-1].split(".")[0].lower()
        for r in web_rows
        if r.get("source") in NON_OFFICIAL
    }
    owners = {o for o in owners if len(o) > 3 and not re.search(r"kubeflow|kserve|github|medium|artifact|pypi", o)}
    label_rx = r"third[- ]party|incubator|unverified|community|not (an )?official"
    third_party_unlabelled = [
        f
        for f in findings + [ln for ln in final.splitlines() if ln.strip()]
        if any(o in f.lower() for o in owners) and not re.search(label_rx, f, re.I)
    ]
    web_packets = [pk for pk in packets if pk.get("corpus") == "web"]
    contract = {
        "cites_with_source": sum(1 for c in cites if c.get("source")),
        "cites_bad_url": sum(
            1
            for pk in packets
            for c in (pk.get("citations") or [])
            if isinstance(c, dict) and not str(c.get("url", "")).startswith("http")
        ),
        "packets_with_searched": sum(1 for pk in packets if pk.get("searched")),
        "web_trace": all(pk.get("trace") for pk in web_packets) if web_packets else None,
    }
    fails = []
    if state != "completed":
        fails.append(f"state={state}")
    if not done:
        fails.append("no scout finished")
    if not final.strip():
        fails.append("empty answer")
    for rx, why in ANSWER_FORBID:
        if re.search(rx, final):
            fails.append(f"answer has {why}")
    for rx in case["expect"]:
        if not re.search(rx, final):
            fails.append(f"answer missing /{rx}/")
    for rx in case["forbid"]:
        if re.search(rx, final):
            fails.append(f"answer has forbidden /{rx}/")
    if any(site.get("error") for site in sites.values()):
        fails.append("private scout evidence unavailable")
    if not site_urls:
        fails.append("no sites in scout tool results")
    if tokens <= 0:
        fails.append("no token usage on scout steps")
    if third_party_unlabelled:
        fails.append(f"unlabelled third-party mention: {third_party_unlabelled[0][:120]}")
    if any(r.get("source") is None for r in web_rows):
        fails.append("web row without provenance")
    if "flo_web_worker" in sites and not sites["flo_web_worker"]["trace"] and not sites["flo_web_worker"].get("error"):
        fails.append("web tool result missing trace")
    warnings = []
    if cites and contract["cites_with_source"] < len(cites):
        warnings.append(f"packet citations without source: {len(cites) - contract['cites_with_source']}/{len(cites)}")
    if contract["cites_bad_url"]:
        fails.append(f"packet non-URL citations: {contract['cites_bad_url']}")
    return {
        "warnings": warnings,
        "sites": {
            k: {
                "tools": v.get("tools"),
                "n_urls": len(v["urls"]),
                "hosts": sorted({urlparse(u).hostname for u in v["urls"]}),
                "trace": v["trace"],
            }
            for k, v in sites.items()
        },
        "official_sites": tiers.count("official"),
        "n_sites": len(site_urls),
        "contract": contract,
        "web_trace": [pk.get("trace") for pk in web_packets],
        "packets": [json.dumps(pk, ensure_ascii=False)[:1500] for pk in packets],
        "id": case["id"],
        "pass": not fails,
        "fails": fails,
        "latency_s": latency,
        "first_step_s": first_step,
        "scouts": sorted(set(done.values())),
        "citations": len(cites),
        "first_citation": cites[0]["url"] if cites else None,
        "scout_tokens": tokens,
        "answer": final.strip(),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--out", help="Optional aggregate report without prompts, answers or scout packets")
    args = ap.parse_args()
    cases = [c for c in CASES if not args.only or c["id"] in args.only]
    if not cases or (args.only and set(args.only) - {c["id"] for c in cases}):
        ap.error("Unknown or empty case selection")
    if not all(os.getenv(k) for k in ("FLO_EVAL_USER", "FLO_EVAL_CONTROLLER_PORT")):
        ap.error("Set FLO_EVAL_USER and FLO_EVAL_CONTROLLER_PORT for the private controller forward")
    results = [run(case) for case in cases]
    for r in results:
        print(
            f"{'PASS' if r['pass'] else 'FAIL'} {r['id']:14} {r['latency_s']:5}s scouts={','.join(s.split('__')[-1] for s in r['scouts'])} "
            f"sites={r['n_sites']} official={r['official_sites']} tokens={r['scout_tokens']}"
        )
        for f in r["fails"]:
            print("     -", f)
        for w in r["warnings"]:
            print("     ~", w)
    if args.out:
        fields = ("id", "pass", "latency_s", "n_sites", "official_sites", "scout_tokens")
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump([{k: r[k] for k in fields} for r in results], fh, indent=1)
    passed = sum(r["pass"] for r in results)
    print(f"{passed}/{len(results)} passed")
    if passed != len(results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
