"""Persistent ChromaDB storage for report chunks and their embeddings."""

from functools import lru_cache
from typing import Any, Sequence

import chromadb

from config import CHROMA_COLLECTION_NAME, CHROMA_DB_PATH


@lru_cache(maxsize=1)
def _get_client() -> chromadb.ClientAPI:
    CHROMA_DB_PATH.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(CHROMA_DB_PATH))


@lru_cache(maxsize=1)
def get_collection() -> chromadb.Collection:
    """Get or create the persistent annual-report collection."""
    return _get_client().get_or_create_collection(
        name=CHROMA_COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def _metadata_for_chunk(chunk: dict[str, Any]) -> dict[str, Any]:
    metadata: dict[str, Any] = {}
    for key in ("page_number", "section", "content_type", "table_type", "table_index"):
        value = chunk.get(key)
        if value is not None:
            metadata[key] = value

    bounding_box = chunk.get("bounding_box")
    if bounding_box is not None:
        metadata["bounding_box"] = [float(value) for value in bounding_box]

    return metadata


def store_chunks(
    chunks: Sequence[dict[str, Any]],
    embeddings: Sequence[Sequence[float]],
    batch_size: int = 256,
) -> int:
    """Store chunks, skipping IDs already present in the collection."""
    if len(chunks) != len(embeddings):
        raise ValueError("Each chunk must have exactly one embedding.")
    if batch_size < 1:
        raise ValueError("batch_size must be greater than zero.")

    records: list[tuple[str, str, dict[str, Any], list[float]]] = []
    seen_ids: set[str] = set()
    for chunk, embedding in zip(chunks, embeddings):
        chunk_id = str(chunk.get("chunk_id", "")).strip()
        if not chunk_id:
            raise ValueError("Every chunk must include a non-empty chunk_id.")
        if chunk_id in seen_ids:
            continue
        seen_ids.add(chunk_id)

        content = chunk.get("content")
        if not isinstance(content, str):
            raise TypeError(f"Chunk {chunk_id} must have string content.")
        records.append(
            (
                chunk_id,
                content,
                _metadata_for_chunk(chunk),
                [float(value) for value in embedding],
            )
        )

    collection = get_collection()
    inserted_count = 0
    for start in range(0, len(records), batch_size):
        batch = records[start:start + batch_size]
        batch_ids = [record[0] for record in batch]
        existing_ids = set(
            collection.get(ids=batch_ids, include=["metadatas"])["ids"]
        )
        new_records = [
            record for record in batch if record[0] not in existing_ids
        ]
        if not new_records:
            continue

        collection.add(
            ids=[record[0] for record in new_records],
            documents=[record[1] for record in new_records],
            metadatas=[record[2] for record in new_records],
            embeddings=[record[3] for record in new_records],
        )
        inserted_count += len(new_records)

    return inserted_count


def count_chunks() -> int:
    """Return the number of records in the persistent collection."""
    return get_collection().count()


def query_chunks(
    query_embedding: Sequence[float],
    n_results: int = 5,
) -> list[dict[str, Any]]:
    """Return nearest chunks, including their document text and metadata."""
    if n_results < 1:
        raise ValueError("n_results must be greater than zero.")

    collection = get_collection()
    total = collection.count()
    if total == 0:
        return []

    result = collection.query(
        query_embeddings=[[float(value) for value in query_embedding]],
        n_results=min(n_results, total),
        include=["documents", "metadatas", "distances"],
    )
    return [
        {
            "chunk_id": chunk_id,
            "content": content,
            "metadata": metadata or {},
            "distance": float(distance),
        }
        for chunk_id, content, metadata, distance in zip(
            result["ids"][0],
            result["documents"][0],
            result["metadatas"][0],
            result["distances"][0],
        )
    ]