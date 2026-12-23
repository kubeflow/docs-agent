# Running Flo Research

The existing gateway and kagent controller own authentication and sessions. The
widget sends Research turns to flo-research. Its model points to flo-proxy.
The proxy offers permitted scouts to the generator, checks returned calls and
returns them to kagent. kagent runs the workers and supplies their evidence on the
next model call. Workers call the generator directly. Docs and Debug keep their
original routes. No session database or queue is required.

## Local verification

Run from the repository root with Python 3.11 or 3.12, Helm 3, Terraform and Docker.

    python -m pip install -r requirements-test.txt
    python -m pytest -q tests/flo_decision tests/test_citations.py tests/test_widget_markdown.py
    python tests/eval/flo_routing.py --details
    python tests/eval/flo_routing.py --query-only
    terraform -chdir=docs-agent-mcp/terraform fmt -check -recursive
    terraform -chdir=docs-agent-mcp/terraform init -backend=false -lockfile=readonly
    terraform -chdir=docs-agent-mcp/terraform validate
    docker build -t flo-runtime:check -f deploy/platform/flo-proxy/Dockerfile .
    docker build -t flo-web:check -f deploy/platform/flo-web-mcp/Dockerfile .
    helm template flo docs-agent-mcp/charts/docs-agent -n docs-agent --set research.enabled=true,research.image=flo-runtime:check,research.enableDecisions=true

The offline diagnostic scores only the first choice for explicit tool-call cases.
A deferral requires an LLM and counts separately. This does not score answer quality.
The proxy tests use a local OpenAI-compatible fixture. No live model credentials
are required. For a manual CPU-only server run python -m flo_decision.model.
It accepts POST /v1/decisions with JSON fields model (flo-decision) and query.
The self-hosted router uses lexical centroids and explicit intent signals. There are
no downloaded weights. Incident signatures override generic code terms, and the
router distinguishes producing a file from inspecting its source. For short
follow-ups it can reuse the previous local scout via the optional previous_lanes
array. The client sends lane names, never previous message text. The proxy
rechecks tool permissions for the current turn. An empty score map defers to
the generator. Relative weights are not probabilities.

The diagnostic uses earlier tool names from the dataset's conversation fixtures.
Use --query-only for the original input contract. The dataset was used during
development. A high score on it does not establish performance on unseen queries.
Live Research runs must test previous turns with actual tools and fresh session IDs.
Do not interpret the normal staging Docs/Debug suite as an evaluation of Research.

## Release configuration

Start with research.enabled=false. In an isolated namespace install matching
kagent controller and CRDs, then verify that kagent.dev/v1alpha2 is served.
Terraform pins both charts to 0.10.7. For an existing cluster inspect installed
versions and a reviewed environment plan before changing either. Never downgrade
a controller or replace CRDs blindly. The chart owns proxy, model, workers and
optional Web MCP. Do not deploy a second standalone orchestrator or a patched SDK.

| Setting | Behavior |
| --- | --- |
| research.enabled | Deploy Research only after supplying research.image. Use an immutable image digest for releases. |
| research.enableDecisions | Maps to ENABLE_DECISIONS. False by default, with no CPU service or client. True adds flo-decision on port 8080. Invalid flags fail startup. |
| research.decisionTimeoutSeconds | DECISION_TIMEOUT_SECONDS defaults to 0.8 per socket operation. The client makes one attempt. |
| research.upstream | Internal generator origin without /v1. Keep the served alias flo-llm. Match worker and generator configuration to the environment. |
| research.tracesEndpoint | Optional OTLP HTTP traces URL. Proxy spans carry routing, timing and status. |
| kagent.webMcp.enabled | Requires research.webImage and an internal SearXNG service at research.searchUrl. Default off. |

DECISION_MODEL_URL and DECISION_MODEL_NAME default to http://flo-decision:8080
and flo-decision. Use a trusted cluster service. The web chip is an untrusted
request signal. The deployment must allow web and the agent must advertise the
tool. Third-party search links may appear in results. Direct fetch is restricted
to official HTTPS destinations. Restrict network access to trusted callers and
apply cluster egress controls before enabling web.

Deploy the backend before directing the widget to the Research route.
Before loading the widget, set window.FLO_UI.researchEnabled to true and set
window.FLO_UI.webEnabled to true only when Web MCP is available. Both default to
false so baseline installations do not expose routes they cannot serve. Set
KUBEFLOW_DOCS_AGENT_URL to the intended gateway URL ending in the Docs agent
name. In staging, verify an authenticated Docs, Debug and Research turn,
a follow-up in the same context, a second independent session, cancellation,
one failed scout and a request with no evidence. Compare permitted tool names,
URLs, citations, answer quality and latency with identical inputs in both modes.
Verify that the web-disabled path makes no web requests and a missing classifier
logs a fallback without losing the system prompt. Confirm traces omit sensitive
data throughout the actual collector pipeline. Run the maintainer evaluation
with a judge from a different family. No re-ingest is required by this change.

## Add or change a scout

Update the worker prompt under charts/docs-agent/files and its scoped tool names
and agentTools entry in values.yaml. Extend the lane registry, permission matcher,
decision policy and widget mapping together. Add a success case, a permission
denial and an unavailable-source case. Return corpus, findings, confidence,
citations, searched and gaps. Empty or failed evidence must never support a claim.
Do not add credentials to the chart or log user queries.

## Recovery

Set research.enableDecisions=false to keep Research on constrained LLM selection.
If Research itself fails, restore the previous widget route and chart revision
together. In a standalone preview use helm history and helm rollback with the
previous revision. Check rollout status and confirm the decision Service and
Deployment disappear. In GitOps environments use the repository's separate
promotion and revert workflow. Check for orphan resources and restore the
previous image digests. Do not change GPU synchronization or shared storage.
