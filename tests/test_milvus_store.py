"""Unit tests for Milvus store safety and utility helpers."""

import sys
from pathlib import Path

import pytest

PIPELINES_DIR = Path(__file__).parent.parent / "docs-agent-mcp" / "pipelines"
sys.path.insert(0, str(PIPELINES_DIR))
sys.path.insert(0, str(PIPELINES_DIR / "utils"))

import milvus_store as store


class TestTruncateUtf8:
    def test_keeps_string_within_byte_limit(self):
        assert store.truncate_utf8("hello", 10) == "hello"

    def test_truncates_string_to_byte_limit(self):
        assert store.truncate_utf8("hello world", 5) == "hello"

    def test_does_not_break_multibyte_unicode(self):
        result = store.truncate_utf8("こんにちは", 7)
        assert result.encode("utf-8") == "こん".encode("utf-8")

    def test_converts_non_string_values(self):
        assert store.truncate_utf8(12345, 3) == "123"


class TestCollectionNameValidation:
    def test_accepts_approved_collection_name(self):
        store.validate_production_collection_name(
            store.APPROVED_DOCS_COLLECTION
        )

    def test_accepts_approved_name_with_surrounding_whitespace(self):
        store.validate_production_collection_name(
            f"  {store.APPROVED_DOCS_COLLECTION}  "
        )

    def test_rejects_unexpected_collection_name(self):

        with pytest.raises(ValueError):
            store.validate_production_collection_name("test_collection")

    def test_rejects_empty_collection_name(self):

        with pytest.raises(ValueError):
            store.validate_production_collection_name("")


class TestCleanRebuildGates:
    def test_skips_gates_when_clean_rebuild_is_disabled(self):
        store.validate_clean_rebuild_gates(
            clean_rebuild=False,
            clean_rebuild_confirmation="",
            maintenance_lock_token="",
        )

    def test_rejects_incorrect_confirmation(self, monkeypatch):

        monkeypatch.setenv(store.MAINTENANCE_LOCK_ENV, "secret-token")

        with pytest.raises(ValueError):
            store.validate_clean_rebuild_gates(
                clean_rebuild=True,
                clean_rebuild_confirmation="WRONG",
                maintenance_lock_token="secret-token",
            )

    def test_rejects_missing_maintenance_lock(self, monkeypatch):

        monkeypatch.delenv(store.MAINTENANCE_LOCK_ENV, raising=False)

        with pytest.raises(RuntimeError):
            store.validate_clean_rebuild_gates(
                clean_rebuild=True,
                clean_rebuild_confirmation=store.CLEAN_REBUILD_CONFIRMATION,
                maintenance_lock_token="secret-token",
            )

    def test_rejects_mismatched_maintenance_token(self, monkeypatch):

        monkeypatch.setenv(store.MAINTENANCE_LOCK_ENV, "correct-token")

        with pytest.raises(RuntimeError):
            store.validate_clean_rebuild_gates(
                clean_rebuild=True,
                clean_rebuild_confirmation=store.CLEAN_REBUILD_CONFIRMATION,
                maintenance_lock_token="wrong-token",
            )

    def test_accepts_valid_rebuild_confirmation_and_lock(self, monkeypatch):
        monkeypatch.setenv(store.MAINTENANCE_LOCK_ENV, "correct-token")

        store.validate_clean_rebuild_gates(
            clean_rebuild=True,
            clean_rebuild_confirmation=store.CLEAN_REBUILD_CONFIRMATION,
            maintenance_lock_token="correct-token",
        )


class TestMilvusUri:
    def test_builds_uri(self):
        assert store.milvus_uri("localhost", "19530") == "http://localhost:19530"

    def test_strips_whitespace(self):
        assert store.milvus_uri(" localhost ", " 19530 ") == (
            "http://localhost:19530"
        )

    def test_rejects_missing_host(self):

        with pytest.raises(ValueError, match="milvus_host is required"):
            store.milvus_uri("", "19530")

    def test_rejects_missing_port(self):

        with pytest.raises(ValueError, match="milvus_port is required"):
            store.milvus_uri("localhost", "")


class TestMilvusHealth:
    class HealthyClient:
        def get_server_version(self):
            return "2.6.14"

    class EmptyVersionClient:
        def get_server_version(self):
            return ""

    class BrokenClient:
        def get_server_version(self):
            raise ConnectionError("server unavailable")

    def test_accepts_healthy_client(self):
        store.check_milvus_health(self.HealthyClient())

    def test_rejects_empty_server_version(self):

        with pytest.raises(RuntimeError, match="empty server version"):
            store.check_milvus_health(self.EmptyVersionClient())

    def test_wraps_connection_error(self):

        with pytest.raises(RuntimeError, match="server unavailable"):
            store.check_milvus_health(self.BrokenClient())


class TestSchemaVersion:
    def test_matches_v4_schema(self):
        assert store.schema_version_matches(
            "RAG lean hybrid collection (v=4)"
        )

    def test_rejects_different_schema_version(self):
        assert not store.schema_version_matches("RAG collection (v=3)")

    def test_rejects_missing_description(self):
        assert not store.schema_version_matches(None)

    def test_rejects_empty_description(self):
        assert not store.schema_version_matches("")


class TestEmbeddingValidation:
    def test_accepts_correct_dimensions(self):
        store.validate_embedding_vectors(
            [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]],
            dense_dim=3,
        )

    def test_rejects_incorrect_dimensions(self):

        with pytest.raises(ValueError, match="expected 3-dim vector"):
            store.validate_embedding_vectors([[0.1, 0.2]], dense_dim=3)

    def test_rejects_non_sequence_embedding(self):

        with pytest.raises(ValueError, match="is not a sequence"):
            store.validate_embedding_vectors([123], dense_dim=3)

    def test_reports_invalid_vector_index(self):

        with pytest.raises(ValueError, match="index 1"):
            store.validate_embedding_vectors(
                [[0.1, 0.2, 0.3], [0.4]],
                dense_dim=3,
            )


class TestPrepareV4InsertRow:
    def make_record(self):
        return {
            "file_unique_id": "kubeflow/docs/guide",
            "content_text": "Introduction to Kubeflow",
            "embedding": [0.1, 0.2, 0.3],
            "chunk_index": "2",
            "citation_url": "https://example.com/guide",
            "file_path": "content/docs/guide.md",
            "title": "Guide",
            "section_path": "Guide > Introduction",
            "doc_type": "documentation",
            "version": "v1",
        }

    def test_prepares_valid_insert_row(self):
        row = store.prepare_v4_insert_row(self.make_record())

        assert row["document_id"] == "kubeflow/docs/guide"
        assert row["content_text"] == "Introduction to Kubeflow"
        assert row["vector"] == [0.1, 0.2, 0.3]
        assert row["chunk_index"] == 2
        assert row["citation_url"] == "https://example.com/guide"
        assert row["doc_type"] == "documentation"
        assert "release_date" not in row

    def test_uses_document_id_when_file_unique_id_is_missing(self):
        record = self.make_record()
        record.pop("file_unique_id")
        record["document_id"] = "fallback-id"

        row = store.prepare_v4_insert_row(record)

        assert row["document_id"] == "fallback-id"

    def test_includes_release_date_when_present(self):
        record = self.make_record()
        record["release_date"] = "1760000000"

        row = store.prepare_v4_insert_row(record)

        assert row["release_date"] == 1760000000

    def test_rejects_record_without_document_id(self):

        record = self.make_record()
        record.pop("file_unique_id")

        with pytest.raises(ValueError, match="missing file_unique_id/document_id"):
            store.prepare_v4_insert_row(record)


class TestValidationMetrics:
    def calculate(self, records):
        return store.compute_validation_metrics(
            collection_name="kubeflow_docs",
            records=records,
            inserted_count=10,
            entity_count=10,
            dense_ready=True,
            sparse_ready=True,
            clean_rebuild=False,
        )

    def test_calculates_release_date_fill_rate(self):
        records = [
            {"doc_type": "release", "release_date": 1760000000},
            {"doc_type": "release", "release_date": None},
            {"doc_type": "documentation"},
        ]

        metrics = self.calculate(records)

        assert metrics["release_doc_count"] == 2
        assert metrics["release_date_count"] == 1
        assert metrics["release_date_fill_rate"] == 0.5

    def test_returns_zero_fill_rate_without_release_documents(self):
        metrics = self.calculate([{"doc_type": "documentation"}])

        assert metrics["release_doc_count"] == 0
        assert metrics["release_date_count"] == 0
        assert metrics["release_date_fill_rate"] == 0.0

    def test_reports_schema_and_index_readiness(self):
        metrics = self.calculate([])

        assert metrics["schema_version"] == store.SCHEMA_VERSION
        assert metrics["collection_name"] == "kubeflow_docs"
        assert metrics["dense_dim"] == 768
        assert metrics["dense_index_ready"] is True
        assert metrics["sparse_index_ready"] is True
        assert metrics["bm25_index_ready"] is True
        assert metrics["clean_rebuild"] is False

    def test_reports_record_and_insert_counts(self):
        metrics = self.calculate([{"doc_type": "documentation"}])

        assert metrics["record_count"] == 1
        assert metrics["inserted_count"] == 10
        assert metrics["entity_count"] == 10


class TestChunkGithubJsonl:
    def test_chunks_real_markdown_jsonl_record(self, tmp_path):
        import json

        dataset = tmp_path / "github_data.jsonl"
        file_data = {
            "path": "content/en/docs/guide.md",
            "content": "# Guide\n\nThis is a Kubeflow documentation guide.",
        }
        dataset.write_text(json.dumps(file_data) + "\n", encoding="utf-8")

        records = store.chunk_github_jsonl(
            str(dataset),
            repo_name="kubeflow",
            base_url="https://www.kubeflow.org/docs",
        )

        assert records
        assert all("content_text" in record for record in records)

    def test_skips_blank_lines(self, tmp_path):
        import json

        dataset = tmp_path / "github_data.jsonl"
        file_data = {
            "path": "content/en/docs/guide.md",
            "content": "# Guide\n\nSome documentation text.",
        }
        dataset.write_text(
            "\n" + json.dumps(file_data) + "\n\n",
            encoding="utf-8",
        )

        records = store.chunk_github_jsonl(
            str(dataset),
            repo_name="kubeflow",
            base_url="https://www.kubeflow.org/docs",
        )

        assert records

    def test_rejects_invalid_json(self, tmp_path):

        dataset = tmp_path / "invalid.jsonl"
        dataset.write_text("{invalid json}\n", encoding="utf-8")

        with pytest.raises(ValueError):
            store.chunk_github_jsonl(
                str(dataset),
                repo_name="kubeflow",
                base_url="https://www.kubeflow.org/docs",
            )

    def test_rejects_empty_dataset(self, tmp_path):

        dataset = tmp_path / "empty.jsonl"
        dataset.write_text("\n  \n", encoding="utf-8")

        with pytest.raises(ValueError, match="No chunk records produced"):
            store.chunk_github_jsonl(
                str(dataset),
                repo_name="kubeflow",
                base_url="https://www.kubeflow.org/docs",
            )


class TestEmbedChunkRecords:
    def test_returns_empty_records_without_calling_embedding_service(
        self, monkeypatch
    ):
        def unexpected_call(*args, **kwargs):
            raise AssertionError("Embedding service should not be called")

        monkeypatch.setattr(store, "embed_texts", unexpected_call)

        records = []
        result = store.embed_chunk_records(
            records,
            embeddings_service_url="http://localhost:8080",
        )

        assert result is records
        assert result == []

    def test_embeds_records_and_attaches_vectors(self, monkeypatch):
        records = [
            {"content_text": "First document chunk"},
            {"content_text": "Second document chunk"},
        ]
        vectors = [[0.1] * store.DENSE_DIM, [0.2] * store.DENSE_DIM]
        calls = {}

        monkeypatch.setattr(
            store,
            "truncate_for_tei",
            lambda text: f"prepared: {text}",
        )

        def fake_embed_texts(texts, url, *, batch_size):
            calls["texts"] = texts
            calls["url"] = url
            calls["batch_size"] = batch_size
            return vectors

        monkeypatch.setattr(store, "embed_texts", fake_embed_texts)

        result = store.embed_chunk_records(
            records,
            embeddings_service_url="http://tei:8080",
            embedding_batch_size=4,
        )

        assert result is records
        assert calls["texts"] == [
            "prepared: First document chunk",
            "prepared: Second document chunk",
        ]
        assert calls["url"] == "http://tei:8080"
        assert calls["batch_size"] == 4
        assert records[0]["embedding"] == vectors[0]
        assert records[1]["embedding"] == vectors[1]

    def test_clamps_embedding_batch_size_to_at_least_one(self, monkeypatch):
        records = [{"content_text": "A chunk"}]
        calls = {}

        monkeypatch.setattr(store, "truncate_for_tei", lambda text: text)

        def fake_embed_texts(texts, url, *, batch_size):
            calls["batch_size"] = batch_size
            return [[0.1] * store.DENSE_DIM]

        monkeypatch.setattr(store, "embed_texts", fake_embed_texts)

        store.embed_chunk_records(
            records,
            embeddings_service_url="http://tei:8080",
            embedding_batch_size=0,
        )

        assert calls["batch_size"] == 1

    def test_rejects_invalid_embedding_dimensions(self, monkeypatch):

        records = [{"content_text": "A chunk"}]
        monkeypatch.setattr(store, "truncate_for_tei", lambda text: text)
        monkeypatch.setattr(
            store,
            "embed_texts",
            lambda texts, url, *, batch_size: [[0.1, 0.2]],
        )

        with pytest.raises(ValueError, match="expected 768-dim vector"):
            store.embed_chunk_records(
                records,
                embeddings_service_url="http://tei:8080",
            )


class TestV4Schema:
    def test_builds_schema_with_expected_fields(self):
        from pymilvus import DataType

        schema = store.build_lean_v4_schema()
        fields = {field.name: field for field in schema.fields}

        assert schema.description == store.SCHEMA_DESCRIPTION
        assert schema.auto_id is True
        assert set(fields) == {
            "id", "document_id", "content_text", "vector",
            "sparse_vector", "chunk_index", "citation_url",
            "file_path", "title", "section_path", "doc_type",
            "version", "release_date",
        }
        assert fields["id"].dtype == DataType.INT64
        assert fields["id"].is_primary is True
        assert fields["id"].auto_id is True
        assert fields["vector"].dtype == DataType.FLOAT_VECTOR
        assert fields["vector"].params["dim"] == 768
        assert fields["sparse_vector"].dtype == DataType.SPARSE_FLOAT_VECTOR

    def test_configures_content_text_analyzer(self):
        import json

        schema = store.build_lean_v4_schema()
        fields = {field.name: field for field in schema.fields}
        content = fields["content_text"]

        assert content.params["max_length"] == 2000
        assert content.params["enable_analyzer"] is True
        assert content.params["enable_match"] is True
        analyzer = json.loads(content.params["analyzer_params"])
        assert analyzer["tokenizer"] == "standard"
        assert analyzer["filter"] == ["lowercase"]

    def test_release_date_is_nullable(self):
        schema = store.build_lean_v4_schema()
        fields = {field.name: field for field in schema.fields}

        assert fields["release_date"].nullable is True

    def test_configures_bm25_function(self):
        schema = store.build_lean_v4_schema()

        assert len(schema.functions) == 1
        function = schema.functions[0]
        assert function.name == "content_text_bm25"
        assert function.input_field_names == ["content_text"]
        assert function.output_field_names == ["sparse_vector"]


class TestV4IndexParams:
    def test_builds_dense_and_sparse_indexes(self):
        params = store.build_v4_index_params()

        indexes = {
            item.field_name: item.to_dict()
            for item in params
        }

        assert set(indexes) == {"vector", "sparse_vector"}
        assert indexes["vector"]["index_type"] == "FLAT"
        assert indexes["vector"]["metric_type"] == "COSINE"
        assert indexes["sparse_vector"]["index_type"] == "SPARSE_INVERTED_INDEX"
        assert indexes["sparse_vector"]["metric_type"] == "BM25"


class FakeMilvusClient:
    """In-memory client for testing store orchestration without a server."""

    def __init__(self, *, collection_exists=False, description=None):
        self.collection_exists = collection_exists
        self.description = description or store.SCHEMA_DESCRIPTION
        self.calls = []
        self.inserted_rows = []
        self.deleted_filters = []

    def get_server_version(self):
        self.calls.append("health")
        return "2.6.0"

    def has_collection(self, collection_name):
        self.calls.append(("has_collection", collection_name))
        return self.collection_exists

    def describe_collection(self, collection_name):
        self.calls.append(("describe_collection", collection_name))
        return {"description": self.description}

    def create_collection(self, **kwargs):
        self.calls.append(("create_collection", kwargs["collection_name"]))
        self.collection_exists = True

    def drop_collection(self, collection_name):
        self.calls.append(("drop_collection", collection_name))
        self.collection_exists = False

    def delete(self, *, collection_name, filter):
        self.calls.append(("delete", collection_name))
        self.deleted_filters.append(filter)
        return {"delete_count": 2}

    def insert(self, *, collection_name, data):
        self.calls.append(("insert", collection_name, len(data)))
        self.inserted_rows.extend(data)
        return {"insert_count": len(data)}

    def flush(self, collection_name):
        self.calls.append(("flush", collection_name))

    def load_collection(self, collection_name):
        self.calls.append(("load_collection", collection_name))

    def get_collection_stats(self, collection_name):
        self.calls.append(("get_collection_stats", collection_name))
        return {"row_count": len(self.inserted_rows)}

    def list_indexes(self, *, collection_name):
        self.calls.append(("list_indexes", collection_name))
        return [
            {"index_name": "vector"},
            {"index_name": "sparse_vector"},
        ]


def _valid_embedded_record(document_id="doc-1"):
    return {
        "file_unique_id": document_id,
        "content_text": "Example documentation content",
        "embedding": [0.1] * store.DENSE_DIM,
        "chunk_index": 0,
        "citation_url": "https://example.com/docs",
        "file_path": "docs/example.md",
        "title": "Example",
        "section_path": "Introduction",
        "doc_type": "guide",
        "version": "v1",
    }


def _write_embedded_jsonl(tmp_path, records):
    import json

    path = tmp_path / "embedded.jsonl"
    path.write_text(
        "".join(json.dumps(record) + "\n" for record in records),
        encoding="utf-8",
    )
    return str(path)


class TestStoreEmbeddedRecords:
    def test_creates_collection_inserts_records_and_returns_metrics(self, tmp_path):
        client = FakeMilvusClient()
        path = _write_embedded_jsonl(
            tmp_path, [_valid_embedded_record()]
        )

        metrics = store.store_embedded_records(
            path,
            milvus_host="localhost",
            milvus_port="19530",
            collection_name=store.APPROVED_DOCS_COLLECTION,
            clean_rebuild=False,
            clean_rebuild_confirmation="",
            maintenance_lock_token="",
            client=client,
        )

        assert client.collection_exists is True
        assert len(client.inserted_rows) == 1
        assert ("create_collection", store.APPROVED_DOCS_COLLECTION) in client.calls
        assert ("insert", store.APPROVED_DOCS_COLLECTION, 1) in client.calls
        assert ("flush", store.APPROVED_DOCS_COLLECTION) in client.calls
        assert ("load_collection", store.APPROVED_DOCS_COLLECTION) in client.calls
        assert metrics["inserted_count"] == 1
        assert metrics["dense_index_ready"] is True
        assert metrics["sparse_index_ready"] is True


    def test_updates_existing_collection_by_deleting_old_document_chunks(self, tmp_path):
        client = FakeMilvusClient(collection_exists=True)
        path = _write_embedded_jsonl(
            tmp_path,
            [
                _valid_embedded_record("doc-1"),
                _valid_embedded_record("doc-2"),
            ],
        )

        metrics = store.store_embedded_records(
            path,
            milvus_host="localhost",
            milvus_port="19530",
            collection_name=store.APPROVED_DOCS_COLLECTION,
            clean_rebuild=False,
            clean_rebuild_confirmation="",
            maintenance_lock_token="",
            client=client,
        )

        assert ("describe_collection", store.APPROVED_DOCS_COLLECTION) in client.calls
        assert len(client.deleted_filters) == 1
        assert "doc-1" in client.deleted_filters[0]
        assert "doc-2" in client.deleted_filters[0]
        assert len(client.inserted_rows) == 2
        assert not any(call[0] == "create_collection" for call in client.calls if isinstance(call, tuple))
        assert metrics["inserted_count"] == 2


    def test_rejects_unapproved_collection_before_client_calls(self, tmp_path):

        client = FakeMilvusClient()
        path = _write_embedded_jsonl(
            tmp_path, [_valid_embedded_record()]
        )

        with pytest.raises(ValueError):
            store.store_embedded_records(
                path,
                milvus_host="localhost",
                milvus_port="19530",
                collection_name="wrong_collection",
                clean_rebuild=False,
                clean_rebuild_confirmation="",
                maintenance_lock_token="",
                client=client,
            )

        assert client.calls == []

    def test_rejects_record_without_embedding(self, tmp_path):

        client = FakeMilvusClient()
        record = _valid_embedded_record()
        del record["embedding"]
        path = _write_embedded_jsonl(tmp_path, [record])

        with pytest.raises(ValueError, match="missing embedding"):
            store.store_embedded_records(
                path,
                milvus_host="localhost",
                milvus_port="19530",
                collection_name=store.APPROVED_DOCS_COLLECTION,
                clean_rebuild=False,
                clean_rebuild_confirmation="",
                maintenance_lock_token="",
                client=client,
            )

        assert not client.collection_exists

    def test_rejects_invalid_embedding_dimension(self, tmp_path):

        client = FakeMilvusClient()
        record = _valid_embedded_record()
        record["embedding"] = [0.1] * 10
        path = _write_embedded_jsonl(tmp_path, [record])

        with pytest.raises(ValueError):
            store.store_embedded_records(
                path,
                milvus_host="localhost",
                milvus_port="19530",
                collection_name=store.APPROVED_DOCS_COLLECTION,
                clean_rebuild=False,
                clean_rebuild_confirmation="",
                maintenance_lock_token="",
                client=client,
            )

        assert not client.collection_exists


    def test_rejects_existing_collection_with_incompatible_schema(self, tmp_path):

        client = FakeMilvusClient(
            collection_exists=True,
            description="Old documentation collection (v=3)",
        )
        path = _write_embedded_jsonl(
            tmp_path, [_valid_embedded_record()]
        )

        with pytest.raises(RuntimeError, match="incompatible schema"):
            store.store_embedded_records(
                path,
                milvus_host="localhost",
                milvus_port="19530",
                collection_name=store.APPROVED_DOCS_COLLECTION,
                clean_rebuild=False,
                clean_rebuild_confirmation="",
                maintenance_lock_token="",
                client=client,
            )

        assert not client.inserted_rows
        assert not any(
            isinstance(call, tuple) and call[0] == "insert"
            for call in client.calls
        )

    def test_rejects_empty_embedded_dataset(self, tmp_path):

        client = FakeMilvusClient()
        path = tmp_path / "empty.jsonl"
        path.write_text("\n  \n", encoding="utf-8")

        with pytest.raises(ValueError, match="No embedded records found"):
            store.store_embedded_records(
                str(path),
                milvus_host="localhost",
                milvus_port="19530",
                collection_name=store.APPROVED_DOCS_COLLECTION,
                clean_rebuild=False,
                clean_rebuild_confirmation="",
                maintenance_lock_token="",
                client=client,
            )

        assert not client.collection_exists


    def test_clean_rebuild_drops_and_recreates_collection(self, tmp_path, monkeypatch):
        client = FakeMilvusClient(collection_exists=True)
        path = _write_embedded_jsonl(
            tmp_path, [_valid_embedded_record()]
        )
        monkeypatch.setenv(store.MAINTENANCE_LOCK_ENV, "test-maintenance-token")

        metrics = store.store_embedded_records(
            path,
            milvus_host="localhost",
            milvus_port="19530",
            collection_name=store.APPROVED_DOCS_COLLECTION,
            clean_rebuild=True,
            clean_rebuild_confirmation=store.CLEAN_REBUILD_CONFIRMATION,
            maintenance_lock_token="test-maintenance-token",
            client=client,
        )

        assert ("drop_collection", store.APPROVED_DOCS_COLLECTION) in client.calls
        assert ("create_collection", store.APPROVED_DOCS_COLLECTION) in client.calls
        assert not client.deleted_filters
        assert len(client.inserted_rows) == 1
        assert metrics["clean_rebuild"] is True

    def test_clean_rebuild_rejects_missing_confirmation(self, tmp_path, monkeypatch):

        client = FakeMilvusClient(collection_exists=True)
        path = _write_embedded_jsonl(
            tmp_path, [_valid_embedded_record()]
        )
        monkeypatch.setenv(store.MAINTENANCE_LOCK_ENV, "test-maintenance-token")

        with pytest.raises(ValueError):
            store.store_embedded_records(
                path,
                milvus_host="localhost",
                milvus_port="19530",
                collection_name=store.APPROVED_DOCS_COLLECTION,
                clean_rebuild=True,
                clean_rebuild_confirmation="WRONG",
                maintenance_lock_token="test-maintenance-token",
                client=client,
            )

        assert not any(
            isinstance(call, tuple) and call[0] == "drop_collection"
            for call in client.calls
        )
