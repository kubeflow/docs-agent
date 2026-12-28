"""Replace a document's chunks without a window where they are missing."""

QUERY_LIMIT = 16384


def _quoted(values):
    return ", ".join(f'"{v}"' for v in values)


def _chunks(items, size):
    for start in range(0, len(items), size):
        yield items[start : start + size]


def find_chunk_ids(collection, document_ids, field, batch_size=100):
    ids = []
    for batch in _chunks(document_ids, batch_size):
        hits = collection.query(
            expr=f"{field} in [{_quoted(batch)}]",
            output_fields=["id"],
            limit=QUERY_LIMIT,
        )
        if len(hits) >= QUERY_LIMIT:
            raise RuntimeError(f"too many chunks for {len(batch)} documents; refusing partial replace")
        ids.extend(hit["id"] for hit in hits)
    return ids


def replace_chunks(collection, records, field, insert_batch=1000, delete_batch=100):
    """Insert new chunks first, then delete only the old ones.

    A failure before the delete keeps the old chunks searchable. A failure
    after the insert leaves duplicates that the next run removes, because
    it finds them under the same document id.
    """
    document_ids = sorted({record[field] for record in records})
    old_ids = find_chunk_ids(collection, document_ids, field)

    for batch in _chunks(records, insert_batch):
        collection.insert(batch)
    collection.flush()

    for batch in _chunks(old_ids, delete_batch):
        collection.delete(f"id in [{', '.join(str(i) for i in batch)}]")
    collection.flush()
    return len(old_ids)
