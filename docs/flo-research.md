# Running Flo Research

This guide describes the opt-in Research release. The deployment and verification steps require the Research runtime and MCP evidence tools. Keep Research disabled in the widget until both are available.

The existing gateway and kagent controller own authentication and sessions. The
widget sends Research turns to flo-research. Its model points to flo-proxy.
The proxy offers permitted scouts to the generator, checks returned calls and
returns them to kagent. kagent runs the workers and supplies their evidence on the
next model call. Workers call the second Gemma instance through the existing flo-judge endpoint. Docs and Debug keep their
original routes. No session database or queue is required.

## Request and failure boundaries

![Request paths for Docs, Debug and Research](../assets/flo-runtime.svg)

```mermaid
sequenceDiagram
    participant K as kagent
    participant P as Runtime proxy
    participant C as CPU router
    participant G as Generator
    participant S as Scout
    K->>P: Research turn and advertised tools
    P->>P: Restrict tools to the permitted set
    opt Decisions enabled
        P->>C: Query and previous local scout names
        C-->>P: Scores or abstention
    end
    P->>G: Supply allowed tools and applicable policy
    G-->>P: Proposed calls
    P-->>K: Validated calls
    K->>S: Run permitted worker
    S-->>K: Evidence, citations and gaps
    K->>P: Continue the same turn with evidence
    P->>G: Synthesize answer
    G-->>P: Model output
    opt Eligible empty synthesis
        P->>G: One retry with tools removed
        G-->>P: Final response
    end
    P-->>K: Visible text or explicit failure
```

This example follows one scout. A turn can also finish without retrieval.
The proxy checks the current tool list again on each model call. Web access
requires an advertised Web scout, server permission and a request signal.
Treat the widget signal as untrusted. It cannot grant server permission.

| Symptom | First check | Expected behavior |
| --- | --- | --- |
| Router is unavailable | Decision status and latency | Generator chooses among permitted tools only |
| A scout has no useful results | Returned evidence and gaps | Use supported findings and explain missing evidence |
| A completed turn has no visible text | Final artifact and synthesis retry | One eligible retry without tools, then an explicit failure. The staging gate rejects missing text and the failure response |
| A follow-up uses the wrong source | Previous tool names and current intent | Explicit incidents and source requests take precedence over short follow-up hints |

## Deployment ownership

Terraform installs the controller and CRDs at the same configured version.
The [application chart](../docs-agent-mcp/charts/docs-agent/Chart.yaml)
owns the proxy and optional services. The [agent template](../docs-agent-mcp/charts/docs-agent/templates/kagent.yaml)
connects the orchestrator to `flo-research-model` and scouts to `flo-worker`.
Keep the direct worker model separate from the proxy to prevent recursion.

The [gateway chart](../docs-agent-mcp/charts/gateway-guardrails/templates/virtualservice.yaml)
matches only Docs, Docs with thinking, Debug and Research in the configured
namespace. The public route accepts their A2A request and discovery paths.
Scouts stay internal. Before upgrading, inventory any custom public agents and
paths. Add each intended public route explicitly and test it. Apply the gateway
restriction before exposing Research in an existing installation.

The gateway and application charts install independently. The gateway accepts
the `flo-research` name even if this release has Research disabled. Check who
owns any existing agent with that name before applying the gateway chart.
In a default-deny mesh, verify the orchestrator can reach the proxy, the proxy
can reach the generator and optional decision service, and the Web scout can
reach Web MCP when enabled. Keep those services internal. Check a real session
through ingress before switching on the widget.

## Local verification

Run from the repository root with Python 3.11 or 3.12, Helm 3, Terraform and Docker.

    python -m pip install -r requirements-test.txt
    python -m pytest -q tests/flo_decision tests/test_citations.py tests/test_widget_markdown.py tests/test_gateway_routes.py tests/eval/test_research_answer_stream.py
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
data throughout the actual collector pipeline. Confirm the deployed evaluator
runs the private reporting code and unauthenticated readers cannot open traces.
Use synthetic inputs. Check Docs with Think and Research separately because
the PR comparison covers Docs and Debug. Missing SDK files need separate ingestion.

## Verify separate scout inference

Render both llm-runtime releases and confirm that they use the same Gemma
revision and separate service selectors, caches and GPUs. Keep the second
release on manual sync. Its compatibility alias is flo-judge. Verify the
actual workers ask that endpoint for tool calls and summarization. Compare
overlapping worker inference spans with the user-facing generator spans.

For a request to compare SDK behavior with the docs, require a completed
Docs and Code scout, or explicit missing coverage. Confirm claims against
retrieved passages. Do not treat the second Gemma instance as an independent
judge. Keep the original Helm revision for rollback.

## Production switch and rollback

1. Compare the live gateway with the production Helm render. Check allowed
   origins, session issuance and every widget endpoint. If the last-applied
   annotation contains server-generated metadata, inspect the pending Argo
   revision before repairing it. Self-healing may immediately apply that revision.
   Dry-run the metadata repair with the current resource version. Verify that the
   route spec and UID stay unchanged. Never delete the route to fix a sync.
2. Record the prior application revisions, image digests and widget build.
   Drain evaluation traffic, check available cache space and sync only the
   secondary inference release. Check readiness, model revision and a real tool
   call before changing any agent bindings. Keep the primary service running.
3. After the reviewed change merges and the images exist, use the separate
   promotion PR. Verify the new agent internally before switching public
   routes. Coordinate cached widgets with the gateway allowlist. A stale client
   targeting a retired agent must prompt a reload.
4. Check the deployed widget against the promoted revision. If checks fail,
   restore compatible widget and routing revisions, revert the agent promotion,
   then restore the secondary model. Check Docs and an authenticated Research
   request after rollback. Preserve both model caches.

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
