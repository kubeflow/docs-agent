# Kubeflow website chatbot (Kagent A2A)

Static assets for the docs-site chat widget. The bot talks to **Kagent** over JSON-RPC `message/stream` (not the legacy REST API).

## Chat controls

New visitors start in Docs. Returning visitors resume their active conversation on the same origin and browser profile.
In expanded view, select a conversation in the **Chat history** sidebar. Compact and mobile layouts
offer a **History** button in the header. The options menu contains **New Chat**, **Save Transcript** and **Clear Chat**.
Starting a new chat keeps the previous thread.
**Clear Chat** deletes the current local copy. It does not erase server logs. Clearing site data removes local history.

**Think** changes the next reply without clearing the transcript. Docs uses separate kagent sessions for
`kubeflow-docs-agent` and `kubeflow-docs-agent-think`. When switching between them, the widget includes
up to six previous messages, capped at 1,000 characters each. It excludes hidden thoughts and tool traces.
Debug and Research retain their respective endpoints when Think changes.

| Mode | Available sources |
| --- | --- |
| Docs and Docs Think | Kubeflow documentation and GitHub issues |
| Debug | Kubeflow code, GitHub issues and documentation |
| Research | Documentation, code and issue scouts. Web requires separate opt-in and server permission. |

With Think off, the widget drops marked thought parts. Sources starts collapsed and supports Enter and Space.

Set these booleans before loading the widget. Omitting them keeps both features off.

```js
window.FLO_UI = { researchEnabled: false, webEnabled: false };
```

| Control | Where it is enforced |
| --- | --- |
| Research | Set `researchEnabled` only after deploying the Research agent. |
| Web | Both client flags must be true to show the switch. The proxy separately requires `ENABLE_WEB`, an allowed and advertised Web worker, and a Web request. |
| CPU routing | Helm `research.enableDecisions` sets `ENABLE_DECISIONS` on the proxy. This is independent of Think. |

The browser cannot grant tool permissions. Keep Helm `kagent.webMcp.enabled` false for a deployment without Web.
See [Research deployment and verification](../docs/flo-research.md) for prerequisites and fallback behavior.

## Website theme

Flo reads the host page’s `<html data-theme="dark">` attribute through CSS. Changing the attribute updates
the open widget immediately. The light palette applies when the value is `light` or the attribute is absent.
The website owns the preference. Flo has no separate theme switch or stored theme setting.

## Configure the agent URL

Set one of these before the widget loads:

```html
<script>
  window.KUBEFLOW_DOCS_AGENT_URL = 'https://YOUR_HOST/a2a/docs-agent/kubeflow-docs-agent';
</script>
<script src="/docs_scripts/chatbot.js" defer></script>
```

Or on the script tag:

```html
<script
  src="/docs_scripts/chatbot.js"
  data-agent-url="https://YOUR_HOST/a2a/docs-agent/kubeflow-docs-agent"
  defer
></script>
```

Or base URL only (path is appended automatically):

```html
<script
  src="/docs_scripts/chatbot.js"
  data-agent-base="http://YOUR_LOAD_BALANCER_IP"
  defer
></script>
```

## Vercel demo page

Host `docs_scripts/` and `docs_styles/` on Vercel and set `KUBEFLOW_DOCS_AGENT_URL` to your cluster endpoint:

- **LoadBalancer (current OKE setup):** `kagent-ui-lb` external IP + `/a2a/docs-agent/kubeflow-docs-agent` (use HTTPS ingress if the Vercel site is `https://` to avoid mixed-content blocking).
- **Istio ingress (optional Terraform):** set `enable_kagent_ingress = true` and `kagent_domain_name` in `docs-agent-mcp/terraform/`, then point DNS and use `https://your-domain/...`.

CORS: browser calls require the agent host to allow your site's origin. The Istio ingress only allows the exact origins listed in `kagent_cors_allow_origins` (terraform) / `routing.cors.allowOrigins` (gateway-guardrails Helm chart) — add your deployment's origin there; the LB path depends on Kagent's own CORS settings.

Session auth: when `sessionAuth.enforce=true` is set on the gateway-guardrails chart, the widget must first `POST /api/session` to get a short-lived bearer token and send it as `Authorization: Bearer <token>` on every A2A call (re-fetch on 401).

## Milvus collections (MCP tools)

| Tool | Collection |
|------|------------|
| Docs | `kubeflow_docs` |
| Issues | `issues_rag` |
| Code | `code_rag` |
