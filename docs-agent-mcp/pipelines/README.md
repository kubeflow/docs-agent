# Kubeflow RAG pipelines

Kubeflow Pipelines (KFP) definitions for indexing Kubeflow documentation and related corpora into Milvus.

## Layout

| Path | Role |
|------|------|
| **`kubeflow-pipeline.py`** | Production **docs v4** pipeline: GitHub docs download → chunk/embed → Milvus store |
| **`issues-pipeline.py`** | GitHub **issues** RAG pipeline |
| **`code-pipeline.py`** | GitHub **code/manifests** RAG pipeline |
| **`utils/`** | Shared helpers used by the live pipelines: ingest, parsers, Milvus store, TEI |
| **`ingest_schedule.py`** | Registers the pipelines as Kubeflow Pipelines recurring runs, or starts one run by hand |
| **`Dockerfile.pipeline`** | Ingest image (`docs-rag-ingest`): the docs helpers as flat `/app` modules for the chunk and store steps, plus the pipelines and `ingest_schedule.py`. CI pushes it for every commit on main, tagged with the short SHA |
| **`legacy/pipelines/`** (repo root) | Older pipelines, including **incremental** docs ingest — **not** the live v4 docs path |

## Recurring runs

Ingest runs on a schedule as Kubeflow Pipelines recurring runs. The schedule is the
`ingest.schedules` list in the `docs-agent` chart values. After every Argo CD sync of an
environment with `ingest.enabled: true` (production), a Job runs
`ingest_schedule.py register` from the ingest image of that commit: it compiles the
pipelines, uploads them as a new version of `flo-ingest-{docs,issues,code}` and replaces
only the matching managed schedules in the `flo-ingest` experiment. A matching
name must also carry the Flo ownership marker and the expected pipeline ID.
Replacements start disabled. The registrar suspends prior triggers before enabling
new ones and restores them if activation fails. Unrelated jobs stay untouched.
To retire a schedule, set `enabled: false`, sync and verify it is disabled before
removing the entry. Removing a name alone leaves the existing trigger unchanged.

| Schedule | Pipeline | When (UTC) | What |
|---|---|---|---|
| `docs-website` | docs | daily 02:00 | `kubeflow/website` `content/en/docs` |
| `docs-distribution` | docs | daily 02:30 | `kubeflow/community-distribution` Markdown (README, Helm chart READMEs, releases, proposals), `doc_type: distribution` |
| `issues` | issues | every 6 h | 16 repositories since each verified checkpoint, with a 24-hour overlap |
| `code` | code | daily 03:00 | changed source files and manifests across the same 16 repositories |

Both docs schedules write to `kubeflow_docs`. Each re-downloads its whole source, replaces
the chunks of every file, and removes files that are gone upstream. If more than 20% of a
source's indexed files would be removed, the run fails before writing anything: that
is a broken download, not upstream deleting its docs.

### Shared inventory and rollout

Edit [repositories.yaml](utils/repositories.yaml) once for both images. Each entry
has a GitHub ID and expected default branch. Use aliases for renames, pin for an
intentional branch override and enabled/code/issues switches to narrow coverage.
Rebuild both images together. Removing a repository from the catalog excludes it
from searches and future syncs. It does not authorize deleting a collection.

Code keeps the existing code_rag schema. Verify changed, renamed and removed files
and commit links on a staging copy before enabling the schedule. Code and issue
tasks share the claim and writer lock. Mount github-pat in the KFP namespace.
The API client checks quota before work and reserves 20 percent. After a deferral
check the next run resumes from the last verified checkpoint.

Before replacing an additive install, inspect the effective Helm values and
existing KFP owners, wait for active writers to drain and set ingest.preserveExisting
to false. Confirm exactly one enabled trigger per name. Validate a full backfill
and a subsequent scheduled run for every repository before switching reads.
Keep issues_rag available for rollback. Drop obsolete collections manually only
after merge and verification.

### Issue index cutover

Terraform provisions the `flo-ingest-state` claim in the Pipelines namespace.
Use the existing state and verify the plan before applying. A cluster with a
default storage class is required. A missing journal triggers a fresh scan.
The writer holds an exclusive file lock across inventory, embedding and verification.

The first run builds `issues_rag_threads` separately. Later runs use GitHub's
UTC `since` filter. A second traversal checks for shifting pages. Each repository
advances independently after a successful comparison. When two reads return
the same unique comment IDs below GitHub's reported count and the issue remains
unchanged, the writer verifies the body and available comments, retains previously
indexed missing comments and advances the checkpoint. SQLite records the issue
number, expected and received counts, timestamp and retry count in
`comment_mismatches`. Incremental runs retry up to ten mismatches per repository,
at most three times per outstanding issue, even outside the overlap window.
A complete read clears the mismatch. Changed issues and explicit full scans
remain eligible after retries are exhausted.

Unstable pagination, API failures during the main scan and unverified writes
still prevent advancement. Set the overlap to zero for manual reconciliation.

Each issue body and comment has its own chunks and permalink. Content hashes
allow reuse of vectors when labels or state change. Retire old chunk IDs only
after their replacements are readable. Compare repository coverage and sample
open, closed and edited threads before switching MCP to
Helm values `mcp.config.issuesCollection=issues_rag_threads` and
`mcp.config.issuesSearchMode=hybrid`.
Keep the previous collection during verification. Revert both variables to
roll back. Exact label lists use GitHub directly and indicate remaining pages.

Start a run by hand (from a laptop, port-forward `svc/ml-pipeline` in `kubeflow` first):

```bash
helm template docs-agent ../charts/docs-agent --set ingest.enabled=true \
  -s templates/ingest-schedule-job.yaml | yq 'select(.kind == "ConfigMap") | .data."schedules.json"' > schedules.json
export DOCS_INGEST_IMAGE=ghcr.io/kubeflow/docs-rag-ingest:<short sha>
python ingest_schedule.py run --config schedules.json --host http://localhost:8888 --name docs-distribution
# Into a test copy of the docs collection (any name starting with kubeflow_docs_):
python ingest_schedule.py run --config schedules.json --host http://localhost:8888 \
  --name docs-distribution --set collection_name=kubeflow_docs_staging
# First backfill of issues (no time window):
python ingest_schedule.py run --config schedules.json --host http://localhost:8888 \
  --name issues --set updated_within_hours=0
```

The pipelines need these Secrets in the Kubeflow Pipelines namespace: `github-pat`
(`Github_Pat`), `milvus-auth` (`MILVUS_USER`, `MILVUS_PASSWORD`) and
`milvus-maintenance-lock`.

## Docs pipeline (core)

**Purpose:** Sync one documentation source (a directory of Markdown in a GitHub repository) into the v4 hybrid Milvus collection (`kubeflow_docs`).

1. **Download GitHub directory** — every `.md` / `.html` under a repo path at the default branch head; any unreadable file fails the run (stock Python image)  
2. **Chunk and embed** — thin step that imports `hugo_ingest` / `canonical_rag_ingest` from the ingest image, then POSTs to TEI  
3. **Store in Milvus** — thin step that imports `milvus_store` helpers from the same image

Compile writes the YAML recipe (no Docker required). A **cluster run** needs the ingest image:

```bash
cd docs-agent-mcp/pipelines
# The chunk and store steps run in this image; CI tags it with the short commit SHA.
export DOCS_INGEST_IMAGE=ghcr.io/kubeflow/docs-rag-ingest:<short sha>
python kubeflow-pipeline.py
```

Key defaults: `target_tokens=350`, `overlap_tokens=50`, 768-d dense vectors, explicit `clean_rebuild` confirmation for destructive drops.

## Issue sync recovery

Keep the checkpoint volume mounted for every run. The first run scans full issue threads.
Routine runs overlap the last verified checkpoint regardless of its age.
Set updated_within_hours=0 for manual reconciliation. Only another full scan
resumes interrupted full-scan work. Scheduled runs with a checkpoint remain
incremental even if the manual scan failed.

A full scan records previously known issue IDs absent from both inventories in
SQLite (missing_issues), scoped to the collection and repository. Issues newer
than the cutoff are excluded from this comparison. Missing IDs do not block the
checkpoint. Their indexed content stays searchable until separately retired.
A verified reappearance clears the flag. Check per-repository progress and compare exact
labels against GitHub before switching the search collection. Retain the old
collection until a scheduled follow-up succeeds.

Set `preserveExisting: true` to refuse schedule replacement. If registration
finds an existing schedule, inspect its owner, version and parameters before
changing it. Never delete other pipelines in the experiment.

## Issues and code pipelines

Compile from the pipelines directory with DOCS_INGEST_IMAGE set to the immutable ingest image tag used for docs.

```bash
python issues-pipeline.py
python code-pipeline.py
```

These pipelines are self-contained KFP components. Parsers and test helpers live in `utils/issues_utils.py` and `utils/code_utils.py`.

## Incremental docs ingest

The incremental GitHub docs pipeline lives under **`legacy/pipelines/incremental-pipeline.py`**. It predates v4 hybrid schema and is kept for reference only; use **`kubeflow-pipeline.py`** for production docs indexing.

## Dependencies

See `requirements.txt`. Compile-time needs `kfp` (and optionally `kfp-kubernetes` for secret wiring in cluster runs).
