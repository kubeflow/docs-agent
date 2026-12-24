---
name: flo-research-gates
description: Review changes to Flo Research scout permissions, decision routing, proxy fallbacks and Helm feature flags. Use for runtime changes that affect which tools can run.
---

# Review Research permissions

Trace the change from docs-agent-mcp/charts/docs-agent/templates/research.yaml through deploy/platform/flo-proxy/flo_runtime_proxy.py and flo_decision/permissions.py.

- Start with research.enableDecisions and kagent.webMcp.enabled false. Exercise both independently. With decisions off, the generator may select only permitted tools. Test the same boundary with a timeout, invalid scores and an unknown tool.
- With Web off, include a Web mandate in the test input and a Web function in the advertised list. Verify that no Web call reaches a worker. With Web on, test missing intent and missing permission separately. Keep external traffic mocked.
- Run `helm lint docs-agent-mcp/charts/docs-agent`, `python -m pytest -q tests/flo_decision` and `python tests/eval/flo_routing.py --details`. Separate first-tool matches, deferrals and exclusions from answer quality.
- Follow AGENTS.md for chart versions and evaluation guidance. Use sanitized fixtures. Keep session identifiers, trace payloads and cluster configuration out of shared reports.
