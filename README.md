<p align="center">
  <img src="assets/readme/flo-banner.png" alt="Flo, your Kubeflow docs assistant" width="100%">
</p>

<p align="center">
  <a href="#try-flo-locally"><strong>Try Flo</strong></a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="docs-agent-mcp/README.md">Deploy</a> ·
  <a href="CONTRIBUTING.md">Contribute</a>
</p>

Flo helps you find answers in Kubeflow documentation, source code and GitHub issues.
Ask a question, then open **Sources** to check the original pages.

<img src="assets/readme/flo-desktop.png" width="100%" alt="Flo on the local Kubeflow website with three assistant modes and saved conversations in the sidebar">

## Choose a mode

| Mode | Sources | Example question |
| --- | --- | --- |
| **Docs** | Documentation and issues | What is Katib? |
| **Debug** | Code, issues and documentation | How can I list pods in the Kubeflow namespace? |
| **Research** | Specialist agents for docs, code and issues | How do I disable caching for one Kubeflow Pipelines task? |

**Think** switches the next Docs reply to the thinking agent while keeping the conversation visible.
Pick up a saved thread from **Chat history** in the sidebar or **History** in the compact header.
Flo stores chat history in this browser. It removes inactive chats on the next load or save after 30 days. Set `window.FLO_UI.historyRetentionDays` before loading the widget to change that period. Set it to `0` to disable persistent history.
History stays in the current browser profile. Reopened chats include source links and a summary of Research steps.
Flo follows the website’s light or dark theme.

<details>
<summary><strong>See a Docs answer and its sources</strong></summary>

<p align="center">
  <img src="assets/readme/flo-docs.png" width="45%" alt="A live answer to What is Katib with five references">
  <img src="assets/readme/flo-sources.png" width="45%" alt="The same answer with all five Kubeflow links expanded">
</p>

</details>

<details>
<summary><strong>Compare Think, Debug and Research</strong></summary>

<p align="center">
  <img src="assets/readme/flo-think.png" width="32%" alt="Docs with Think enabled explains Kubeflow Notebooks">
  <img src="assets/readme/flo-debugger.png" width="32%" alt="Debug supplies a kubectl command to list pods">
  <img src="assets/readme/flo-research.png" width="32%" alt="Research consults the docs scout to explain pipeline task caching">
</p>

</details>

<details>
<summary><strong>Explore dark mode, mobile history and chat options</strong></summary>

<img src="assets/readme/flo-desktop-dark.png" width="100%" alt="A restored Katib conversation in the website’s dark theme">

<p align="center">
  <img src="assets/readme/flo-mobile.png" width="28%" alt="Compact mobile welcome with the History shortcut">
  <img src="assets/readme/flo-mobile-history.png" width="28%" alt="Mobile history lists three recent chats">
  <img src="assets/readme/flo-options.png" width="37%" alt="Menu with New Chat, Save Transcript and Clear Chat">
</p>

</details>

## Try Flo locally

From the repository root, start the widget demo with Python 3.

```sh
python frontend/demo/mock_server.py
```

Open [localhost:8000/demo/index.html](http://localhost:8000/demo/index.html) and select Flo.
The server streams a fixed response so you can test the interface without a cluster or API key.
For live retrieval, follow the [deployment guide](docs-agent-mcp/README.md).

The screenshots show the local Kubeflow website connected to staging. The standalone demo uses
the widget in this repository with sample responses and a different layout.

## Architecture

The gateway verifies the session. **kagent** runs the selected agent and its tools.
Docs and Debug call the generator directly. Research sends model requests through a proxy
that limits which specialist agents, called scouts, can run.

<img src="assets/flo-runtime.svg" width="100%" alt="The two paths converge when kagent retrieves evidence and the model generates a response">

<details>
<summary><strong>How Research selects a tool</strong></summary>

The proxy filters the available tools first. The optional CPU router can select a scout.
If it is disabled, unavailable or uncertain, the generator chooses from the same permitted set.

<img src="assets/readme/flo-routing.svg" width="100%" alt="Both routing paths validate proposed calls before dispatching a scout">

[Routing policy and failure handling](docs/flo-research.md#request-and-failure-boundaries)

</details>

<details>
<summary><strong>How a question reaches the search index</strong></summary>

Kubeflow Pipelines builds the index separately from chat. At query time, the MCP server
embeds the question with Text Embeddings Inference (TEI) and searches Milvus for relevant passages.

<img src="assets/readme/flo-retrieval.svg" width="100%" alt="Offline ingestion and live search share the Milvus index">

[Retrieval architecture](docs/RAG_V4_ARCHITECTURE.md) · [Ingestion pipelines](docs-agent-mcp/pipelines/README.md)

</details>

### Deployment defaults

Docs starts with Think off. Research, CPU decisions and Web are opt-in features.
The CPU router and Think operate independently. Web requires a deployed worker, server permission
and an explicit request. See [widget controls](frontend/README.md#chat-controls) and
[Research deployment settings](docs/flo-research.md).

## Repository layout

| Path | Purpose |
|------|---------|
| `docs-agent-mcp/` | MCP server, Kagent manifests, RAG pipelines, and Terraform platform stack |
| `docs/agents/` | Issue-triage instruction Markdown, labels (`area/mcp`, …), architecture map |
| `legacy/` | Historical FastAPI servers, older manifests, and Feast-era pipeline copies |
| `frontend/` | Docs site chatbot assets (`docs_scripts/`, `docs_styles/`) |
| `.github/workflows/` | CI/CD (`oke-cicd.yaml` builds MCP, runs tests, deploys to OKE) |

## Project guide

| I want to… | Start here |
| --- | --- |
| Embed the widget | [Frontend configuration](frontend/README.md) |
| Understand retrieval and citations | [RAG architecture](docs/RAG_V4_ARCHITECTURE.md) · [Ingestion pipelines](docs-agent-mcp/pipelines/README.md) |
| Deploy and operate Flo | [Helm charts](docs-agent-mcp/charts/README.md) · [Terraform](docs-agent-mcp/terraform/) · [Gateway](docs-agent-mcp/charts/gateway-guardrails/README.md) |
| Check model behavior | [Evaluation guide](tests/eval/README.md) · [Routing checks](docs/flo-research.md#local-verification) |
| Review the original implementation | [Design proposal](https://github.com/kubeflow/community/issues/867) · [Legacy setup](https://github.com/kubeflow/docs-agent/blob/b506c147808b30926cc672b783cfd52f7a05d859/README.md#installation) |

## Contribute

For a runtime change, start with the [architecture map](docs/agents/architecture.md) and
[repository instructions](AGENTS.md). Check the permission filter (`flo_decision/permissions.py`)
and routing policy (`flo_decision/routing_policy.py`) together when adding a scout.

For focused review checklists, see [widget behavior](.agents/skills/flo-widget/SKILL.md) and
[Research permissions](.agents/skills/flo-research-gates/SKILL.md).

Run the offline routing check from the repository root with Python 3.11 or 3.12.

```sh
python tests/eval/flo_routing.py --details
```

This checks which scout Flo selects first. Use the [evaluation guide](tests/eval/README.md) to assess answer quality.

Found a question Flo answered poorly? [Open an issue](https://github.com/kubeflow/docs-agent/issues/new/choose)
with a sanitized example and a link to the source you expected. Leave out private chat history, credentials and cluster details.

Read the [contributor guide](CONTRIBUTING.md) before submitting a change.

[Contributors](https://github.com/kubeflow/docs-agent/graphs/contributors) · [Apache 2.0 license](LICENSE)
