"""Versioned issue chunks. The legacy issues_rag collection is never mutated."""

import json
import time
from array import array
from issue_sync import digest

COLLECTION = "issues_rag_threads"
INT_FIELDS = ("issue_id", "issue_number", "chunk_index", "comment_id", "comment_order", "last_updated")
TEXT_FIELDS = (
    "file_unique_id",
    "repo_name",
    "issue_state",
    "citation_url",
    "source_type",
    "title",
    "issue_type",
    "updated_at",
    "comment_updated_at",
    "fingerprint",
)


def create_collection(client):
    from pymilvus import DataType, Function, FunctionType, MilvusClient

    schema = MilvusClient.create_schema(auto_id=False, enable_dynamic_field=False)
    schema.add_field("id", DataType.VARCHAR, max_length=160, is_primary=True)
    for key in INT_FIELDS:
        schema.add_field(key, DataType.INT64)
    for key in TEXT_FIELDS:
        schema.add_field(key, DataType.VARCHAR, max_length=4096)
    schema.add_field("issue_labels", DataType.ARRAY, element_type=DataType.VARCHAR, max_capacity=256, max_length=512)
    schema.add_field("content_text", DataType.VARCHAR, max_length=4096, enable_analyzer=True)
    schema.add_field("vector", DataType.FLOAT_VECTOR, dim=768)
    schema.add_field("sparse_vector", DataType.SPARSE_FLOAT_VECTOR)
    schema.add_function(
        Function(
            name="issue_bm25",
            function_type=FunctionType.BM25,
            input_field_names=["content_text"],
            output_field_names=["sparse_vector"],
        )
    )
    indexes = client.prepare_index_params()
    indexes.add_index(field_name="vector", index_type="AUTOINDEX", metric_type="COSINE")
    indexes.add_index(field_name="sparse_vector", index_type="SPARSE_INVERTED_INDEX", metric_type="BM25")
    indexes.add_index(field_name="issue_id", index_type="INVERTED")
    client.create_collection(
        collection_name=COLLECTION, schema=schema, index_params=indexes, consistency_level="Strong"
    )


def batches(items):
    for i in range(0, len(items), 64):
        yield items[i : i + 64]


def _verify_collection(client):
    """Refuse to write against an incompatible target. Never rebuild it implicitly."""
    info = client.describe_collection(COLLECTION)
    fields = {f["name"]: f for f in info["fields"]}
    required = {*INT_FIELDS, *TEXT_FIELDS, "id", "issue_labels", "content_text", "vector", "sparse_vector"}
    if (
        not info.get("collection_id")
        or info.get("auto_id")
        or set(fields) != required
        or not fields["id"].get("is_primary")
        or int(fields["vector"]["params"]["dim"]) != 768
    ):
        raise RuntimeError("Incompatible issue collection schema")
    if not {"vector", "sparse_vector", "issue_id"}.issubset(client.list_indexes(COLLECTION)):
        raise RuntimeError("Issue collection missing required indexes")
    return info["collection_id"]


class IssueStore:
    def __init__(self, client, embed):
        self.client = client
        self.embed = embed
        if not client.has_collection(COLLECTION):
            create_collection(client)
        identity = _verify_collection(client)
        client.load_collection(COLLECTION)
        self.name = f"{COLLECTION}:{identity}"

    def _rows(self, expression, fields):
        cursor = self.client.query_iterator(
            collection_name=COLLECTION,
            filter=expression,
            output_fields=fields,
            batch_size=256,
            consistency_level="Strong",
        )
        try:
            while page := cursor.next():
                yield from page
        finally:
            cursor.close()

    def issue_ids(self, repo):
        rows = self._rows(f"repo_name == {json.dumps(repo)}", ["id", "issue_id"])
        return {row["issue_id"] for row in rows}

    def inventory(self, key):
        rows = self._rows(f"issue_id == {int(key)}", ["id", "fingerprint"])
        return {row["id"]: row["fingerprint"] for row in rows}

    def replace(self, key, records, *, partial=False):
        expected = {r["id"]: digest(r) for r in records}
        if not expected or len(expected) != len(records) or any(r["issue_id"] != key for r in records):
            raise ValueError("Invalid issue replacement")
        if partial:
            # Replace the body and visible comments normally, including obsolete
            # chunks of edited text. Absence alone cannot retire unseen comments.
            visible = {r["comment_id"] for r in records}
            before = {}
            for row in self._rows(f"issue_id == {int(key)}", ["id", "comment_id", "fingerprint"]):
                before[row["id"]] = row["fingerprint"]
                if row["comment_id"] not in visible:
                    expected[row["id"]] = row["fingerprint"]
        else:
            before = self.inventory(key)
        if before == expected:
            return digest(expected)
        # Finish embedding before the first write. A later 413 must not leave
        # a partial thread visible alongside its last verified version. Keep
        # vectors compact while staging one issue (768 float32s per chunk).
        changed = [r for r in records if before.get(r["id"]) != expected[r["id"]]]
        staged = {}
        for batch in batches(changed):
            reuse = [r["id"] for r in batch if r["id"] in before]
            vectors = {}
            if reuse:
                stored = self.client.get(
                    collection_name=COLLECTION, ids=reuse, output_fields=["id", "vector"], consistency_level="Strong"
                )
                vectors = {r["id"]: r["vector"] for r in stored}
            fresh = [r for r in batch if r["id"] not in vectors]
            if fresh:
                vectors.update(
                    zip([r["id"] for r in fresh], self.embed([r["content_text"] for r in fresh]), strict=True)
                )
            staged.update((key, array("f", vector)) for key, vector in vectors.items())
        for batch in batches(changed):
            data = [
                dict(
                    r, vector=staged.pop(r["id"]).tolist(), fingerprint=expected[r["id"]], last_updated=int(time.time())
                )
                for r in batch
            ]
            self.client.upsert(collection_name=COLLECTION, data=data)
        verified = self.inventory(key)
        if not expected.items() <= verified.items():
            raise RuntimeError("Incomplete issue write, old chunks retained")
        for stale in batches(sorted(before.keys() - expected.keys())):
            self.client.delete(collection_name=COLLECTION, ids=stale)
        if self.inventory(key) != expected:
            raise RuntimeError("Issue reconciliation failed")
        return digest(expected)
