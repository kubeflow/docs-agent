"""Sync pinned code per repository. Workers and registrar share the same immutable image."""

import os
import sys
from pathlib import Path

import kfp
from kfp import dsl, kubernetes

sys.path.insert(0, str(Path(__file__).resolve().parent / "utils"))
from repo_catalog import repositories

IMAGE = os.environ.get("DOCS_INGEST_IMAGE")
if not IMAGE or IMAGE.endswith(":latest"):
    raise ValueError("Set DOCS_INGEST_IMAGE to the published ingest image for this commit")


@dsl.component(base_image=IMAGE, install_kfp_package=False)
def sync_code_repository(repo: str):
    import fcntl
    import os
    import sqlite3
    from contextlib import closing
    from functools import partial

    from pymilvus import MilvusClient
    from code_store import CodeStore
    from code_sync import sync_code
    from utils import DEFAULT_EMBEDDINGS_URL, DEFAULT_MILVUS_HOST, embed_texts

    # Serialize with older issue writers and manual runs on the shared PVC.
    with open("/state/issues.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with (
            closing(sqlite3.connect("/state/code.sqlite")) as db,
            closing(
                MilvusClient(
                    uri=f"http://{DEFAULT_MILVUS_HOST}:19530",
                    user=os.environ["MILVUS_USER"],
                    password=os.environ["MILVUS_PASSWORD"],
                )
            ) as client,
        ):
            store = CodeStore(client, partial(embed_texts, embeddings_service_url=DEFAULT_EMBEDDINGS_URL))
            print(sync_code(repo, store, db))


def _task(repo):
    task = sync_code_repository(repo=repo)
    task.set_caching_options(False)
    task.set_cpu_request("100m").set_cpu_limit("1").set_memory_request("512Mi").set_memory_limit("2Gi")
    kubernetes.mount_pvc(task, pvc_name="flo-ingest-state", mount_path="/state")
    kubernetes.use_secret_as_env(task, secret_name="github-pat", secret_key_to_env={"Github_Pat": "Github_Pat"})
    kubernetes.use_secret_as_env(
        task,
        secret_name="milvus-auth",
        secret_key_to_env={"MILVUS_USER": "MILVUS_USER", "MILVUS_PASSWORD": "MILVUS_PASSWORD"},
    )


@dsl.pipeline(name="code-rag", description="Incremental source and manifest ingestion")
def code_rag_pipeline(repo: str = ""):
    with dsl.If(repo != ""):
        _task(repo)
    with dsl.Else():
        with dsl.ParallelFor(items=list(repositories("code")), parallelism=1) as name:
            _task(name)


if __name__ == "__main__":
    kfp.compiler.Compiler().compile(pipeline_func=code_rag_pipeline, package_path="code_rag_pipeline.yaml")
