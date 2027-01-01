"""Verified file replacement on the existing auto-ID Milvus code collection."""

from collections import defaultdict
import json
import time
from pathlib import PurePosixPath
from urllib.parse import quote

from code_utils import chunk_code_file
from utils import CODE_COLLECTION, DEFAULT_EMBEDDING_DIM

LENGTHS = {
    "file_unique_id": 512,
    "repo_name": 256,
    "file_path": 512,
    "file_name": 256,
    "citation_url": 1024,
    "content_text": 2000,
    "resource_kind": 128,
    "resource_name": 256,
    "resource_namespace": 256,
    "file_type": 64,
}


def create_collection(client, name):
    from pymilvus import DataType, MilvusClient

    schema = MilvusClient.create_schema(auto_id=True, enable_dynamic_field=False)
    schema.add_field("id", DataType.INT64, is_primary=True, auto_id=True)
    for field, size in LENGTHS.items():
        schema.add_field(field, DataType.VARCHAR, max_length=size)
    schema.add_field("chunk_index", DataType.INT64)
    schema.add_field("last_updated", DataType.INT64)
    schema.add_field("vector", DataType.FLOAT_VECTOR, dim=DEFAULT_EMBEDDING_DIM)
    indexes = client.prepare_index_params()
    indexes.add_index(field_name="vector", index_type="FLAT", metric_type="COSINE")
    client.create_collection(
        collection_name=name,
        schema=schema,
        index_params=indexes,
        description="RAG collection for Kubeflow code and manifests (v=1)",
    )


def records(repo, path, commit, content, chunk_size):
    url = f"https://github.com/{repo}/blob/{commit}/{quote(path)}"
    for i, chunk in enumerate(chunk_code_file(content, path, chunk_size, min(60, chunk_size // 4))):
        start = chunk.pop("line_start", None)
        anchor = f"#L{start}-L{chunk.pop('line_end')}" if start else ""
        row = dict(
            file_unique_id=f"{repo}:{path}",
            repo_name=repo,
            file_path=path,
            file_name=PurePosixPath(path).name,
            citation_url=url + anchor,
            chunk_index=i,
            content_text=chunk.pop("content"),
            **chunk,
        )
        # Truncation could collide file IDs, lose source text or corrupt permalinks.
        if any(len(row[k].encode()) > size for k, size in LENGTHS.items()):
            raise ValueError("Code row exceeds the existing collection's UTF-8 limits")
        yield row


class CodeStore:
    def __init__(self, client, embed, collection=CODE_COLLECTION):
        self.client = client
        self.embed = embed
        self.name = collection
        if not client.has_collection(collection):
            create_collection(client, collection)
        info = client.describe_collection(collection)
        fields = {f["name"]: f for f in info["fields"]}
        required = {"id", "vector", "chunk_index", "last_updated", *LENGTHS}
        if (
            not info.get("auto_id")
            or fields.keys() != required
            or not fields["id"]["is_primary"]
            or int(fields["vector"]["params"]["dim"]) != DEFAULT_EMBEDDING_DIM
            or any(int(fields[k]["params"]["max_length"]) != n for k, n in LENGTHS.items())
        ):
            raise RuntimeError("Incompatible code collection schema")
        self.identity = f"{collection}:{info['collection_id']}"
        client.load_collection(collection)

    def inventory(self, repo):
        cursor = self.client.query_iterator(
            collection_name=self.name,
            filter=f"repo_name == {json.dumps(repo)}",
            output_fields=["id", "file_path"],
            consistency_level="Strong",
            batch_size=1024,
        )
        rows = defaultdict(set)
        try:
            while page := cursor.next():
                for row in page:
                    rows[row["file_path"]].add(row["id"])
        finally:
            cursor.close()
        return dict(rows)

    def remove(self, ids):
        ids = list(ids)
        for i in range(0, len(ids), 256):
            self.client.delete(collection_name=self.name, ids=ids[i : i + 256])

    def insert_verified(self, rows):
        """Return only new, verified IDs. Callers defer pruning until the whole source is accounted for."""
        ids = set()
        for i in range(0, len(rows), 32):
            batch = rows[i : i + 32]
            vectors = self.embed([r["content_text"] for r in batch])
            data = [dict(r, vector=v, last_updated=int(time.time())) for r, v in zip(batch, vectors, strict=True)]
            new = self.client.insert(collection_name=self.name, data=data)["ids"]
            if len(set(new)) != len(batch) or ids.intersection(new):
                raise RuntimeError("Incomplete code insertion")
            saved = self.client.get(
                collection_name=self.name,
                ids=list(new),
                consistency_level="Strong",
                output_fields=["id", "chunk_index", *LENGTHS],
            )
            by_index = {r["chunk_index"]: r for r in saved}
            if len(by_index) != len(batch) or any(
                by_index.get(row["chunk_index"], {}).get(key) != value for row in batch for key, value in row.items()
            ):
                raise RuntimeError("Code write verification failed")
            ids.update(new)
        return ids
