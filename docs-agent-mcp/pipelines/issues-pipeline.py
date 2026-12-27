"""Compile the recurring issue sync using the same pinned image as its registrar."""

import os
import sys
from pathlib import Path

from kfp import compiler, dsl, kubernetes

sys.path.insert(0, str(Path(__file__).resolve().parent / "utils"))
from repo_catalog import repositories

IMAGE = os.environ.get("DOCS_INGEST_IMAGE")
if not IMAGE or IMAGE.endswith(":latest"):
    raise ValueError("Set DOCS_INGEST_IMAGE to the published ingest image for this commit")


@dsl.component(base_image=IMAGE, install_kfp_package=False)
def sync_repository(repo: str, updated_within_hours: int):
    import fcntl
    import os
    from datetime import datetime, timezone
    from functools import partial
    from pymilvus import MilvusClient
    from issue_source import GitHub
    from issue_sync import Journal, sync
    from issue_store import IssueStore
    from utils import DEFAULT_EMBEDDINGS_URL, DEFAULT_MILVUS_HOST, embed_texts

    # Serialize manual and scheduled writers on the same PVC, including older releases.
    # Keep the global lock because the journal and collection creation are shared.
    with open("/state/issues.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        source = GitHub(repo, os.environ["Github_Pat"])
        client = MilvusClient(
            uri=f"http://{DEFAULT_MILVUS_HOST}:19530",
            user=os.environ["MILVUS_USER"],
            password=os.environ["MILVUS_PASSWORD"],
        )
        journal = Journal("/state/issues.sqlite")
        try:
            store = IssueStore(client, partial(embed_texts, embeddings_service_url=DEFAULT_EMBEDDINGS_URL))
            print(repo, sync(source, store, journal, datetime.now(timezone.utc), updated_within_hours))
        finally:
            journal.db.close()
            client.close()
            source.session.close()


def _schedule(repo, updated_within_hours):
    task = sync_repository(repo=repo, updated_within_hours=updated_within_hours)
    task.set_caching_options(False)
    task.set_cpu_request("100m").set_cpu_limit("1").set_memory_request("256Mi").set_memory_limit("1Gi")
    kubernetes.mount_pvc(task, pvc_name="flo-ingest-state", mount_path="/state")
    kubernetes.use_secret_as_env(task, secret_name="github-pat", secret_key_to_env={"Github_Pat": "Github_Pat"})
    kubernetes.use_secret_as_env(
        task,
        secret_name="milvus-auth",
        secret_key_to_env={"MILVUS_USER": "MILVUS_USER", "MILVUS_PASSWORD": "MILVUS_PASSWORD"},
    )


@dsl.pipeline(name="github-issues-rag", description="Incremental issue and comment ingestion")
def github_issues_rag_pipeline(updated_within_hours: int = 24, repo: str = ""):
    with dsl.If(repo != ""):
        _schedule(repo, updated_within_hours)
    with dsl.Else():
        with dsl.ParallelFor(items=list(repositories("issues")), parallelism=1) as item:
            _schedule(item, updated_within_hours)


if __name__ == "__main__":
    compiler.Compiler().compile(
        pipeline_func=github_issues_rag_pipeline, package_path="github_issues_rag_pipeline.yaml"
    )
