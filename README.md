<p align="center">
  <img src="assets/readme/flo-banner.png" alt="Flo, your Kubeflow docs assistant" width="100%">
</p>

<p align="center">
  <a href="#try-flo-locally"><strong>Try Flo</strong></a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="docs/flo-research.md">Deploy</a> ·
  <a href="CONTRIBUTING.md">Contribute</a>
</p>

Ask Flo how to configure a Katib experiment, debug a pipeline or find the issue behind an error.
Flo searches Kubeflow documentation, source code and GitHub issues, then links you to the evidence behind its answer.

![Flo Debugger showing a command to check for a missing Katib Experiment resource and a link to the documentation](assets/readme/flo-debugger.png)

*Screenshots show the Kubeflow chat widget running locally with sample replies. Research was enabled for these screenshots.*

## Choose a mode

| Mode | Try asking |
| --- | --- |
| **AI Companion** · Learn a concept | How do I disable caching for one pipeline task? |
| **Debugger** · Troubleshoot code or YAML | Why does kubectl say the Experiment resource is missing? |
| **Research** · Compare sources | Does the Katib controller use the default trial count documented for an Experiment? |

<details>
<summary><strong>See Research in action</strong> · Katib trials and linked sources</summary>

![Flo Research answering a Katib question with two documentation references](assets/readme/flo-research.png)

</details>

## Try Flo locally

From the repository root, start the widget demo with Python 3.

```sh
python frontend/demo/mock_server.py
```

Open [localhost:8000/demo/index.html](http://localhost:8000/demo/index.html) and select Flo.
The server streams a fixed response so you can test the interface without a cluster or API key.
For live retrieval, follow the [deployment guide](docs-agent-mcp/README.md).

## Architecture

The gateway checks the session token. **kagent** manages the session and runs the tools.
AI Companion and Debugger call the model directly. Research adds a proxy that checks which specialist workers, called *scouts*, can run.

<img src="assets/flo-runtime.svg" width="100%" alt="Flo request paths from the widget through kagent to the generator, optional CPU router and MCP tools">

### How Research selects a source

```mermaid
flowchart TD
    Q[Research question] --> P[Filter tools by permission]
    P --> R{Usable CPU decision?}
    R -->|Yes| A[Apply routing policy]
    R -->|Disabled, unavailable or uncertain| B[Generator selects permitted tools]
    A --> V[Validate proposed calls]
    B --> V
    V -->|Retrieval needed| S[Run approved scouts]
    S --> E[Answer from evidence]
    V -->|No tools needed| D[Answer directly]
    classDef decision fill:#e9efff,stroke:#5072df,color:#102969
    classDef output fill:#d9f8f2,stroke:#158578,color:#0a4943
    class R,V decision
    class E,D output
```

Research is off by default. Its optional CPU router uses the question and recent tool names to select sources.
Web search requires a configured worker, server permission and user opt-in.
See the [request sequence and failure handling](docs/flo-research.md#request-and-failure-boundaries).

<details>
<summary><strong>How content reaches the search index</strong></summary>

```mermaid
flowchart LR
    A[Docs, code and issues] --> B[Kubeflow Pipelines]
    B --> C[Parse and embed]
    C --> D[(Milvus)]
    E[MCP search] --> F[TEI query embedding]
    F --> D
    D --> G[Ranked passages and citations]
```

The ingestion pipeline runs separately from chat. Changing a routing rule does not require rebuilding the index.

</details>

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
[repository instructions](AGENTS.md). Check the [permission filter](flo_decision/permissions.py)
and [routing policy](flo_decision/routing_policy.py) together when adding a scout.

Run the offline routing check from the repository root with Python 3.11 or 3.12.

```sh
python tests/eval/flo_routing.py --details
```

This checks which scout Flo selects first. Use the [evaluation guide](tests/eval/README.md) to assess answer quality.

Found a question Flo answered poorly? [Open an issue](https://github.com/kubeflow/docs-agent/issues/new/choose)
with a sanitized example and a link to the source you expected. Leave out private chat history, credentials and cluster details.

Read the [contributor guide](CONTRIBUTING.md) before submitting a change.

[Contributors](https://github.com/kubeflow/docs-agent/graphs/contributors) · [Apache 2.0 license](LICENSE)
