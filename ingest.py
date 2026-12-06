"""Extract, chunk, embed, and persist the annual report."""

import hashlib

from config import PDF_PATH
from app.chunker import chunk_extracted_content
from app.embeddings import generate_embeddings
from app.pdf_extractor import extract_pdf
from app.vector_store import count_chunks, query_chunks, store_chunks


def _assign_persistent_chunk_ids(chunks: list[dict], source_digest: str) -> None:
    """Keep IDs stable across repeated ingestion of the same PDF."""
    for index, chunk in enumerate(chunks):
        identity = f"{source_digest}:{index}:{chunk['content']}"
        chunk["chunk_id"] = hashlib.sha256(identity.encode("utf-8")).hexdigest()


def run_ingestion() -> None:
    if not PDF_PATH.is_file():
        raise FileNotFoundError(f"Annual report PDF not found: {PDF_PATH}")

    print(f"Reading PDF: {PDF_PATH}")
    source_digest = hashlib.sha256(PDF_PATH.read_bytes()).hexdigest()
    pages = extract_pdf(PDF_PATH)
    print(f"Extracted {len(pages)} pages.")

    chunks = chunk_extracted_content(pages)
    if not chunks:
        raise ValueError("PDF extraction produced no chunks to store.")
    _assign_persistent_chunk_ids(chunks, source_digest)
    print(f"Created {len(chunks)} chunks.")

    print("Generating embeddings with Sentence Transformers...")
    embeddings = generate_embeddings(
        [chunk["content"] for chunk in chunks]
    )
    print(f"Generated {len(embeddings)} embeddings.")

    print("Storing chunks in persistent ChromaDB...")
    inserted_count = store_chunks(chunks, embeddings)
    total_count = count_chunks()
    print(f"New chunks stored: {inserted_count}")
    print(f"Total chunks in ChromaDB: {total_count}")

    query = (
        "Consolidated Balance Sheet assets and liabilities for March 31, "
        "2025 and 2024, including property, plant and equipment"
    )
    print(f'Semantic verification query: "{query}"')
    query_embedding = generate_embeddings([query])[0]
    results = query_chunks(query_embedding, n_results=20)
    if not results:
        raise RuntimeError("Semantic verification returned no ChromaDB results.")

    print(f"Retrieved {len(results)} similar chunks.")
    for rank, result in enumerate(results[:5], start=1):
        metadata = result["metadata"]
        excerpt = result["content"].replace("\n", " ")[:220]
        print(
            f"Result {rank}: page={metadata.get('page_number')}, "
            f"type={metadata.get('content_type')}, "
            f"distance={result['distance']:.4f}, content={excerpt}"
        )

    table_result = next(
        (
            result
            for result in results
            if result["metadata"].get("content_type") == "table"
            and result["metadata"].get("page_number") is not None
            and "As at March 31, 2025" in result["content"]
            and "As at March 31, 2024" in result["content"]
        ),
        None,
    )
    if table_result is None:
        raise RuntimeError(
            "Semantic verification did not retrieve a Balance Sheet table "
            "chunk with page metadata."
        )

    table_metadata = table_result["metadata"]
    print(
        "Balance Sheet table verification: PASS "
        f"(page={table_metadata['page_number']}, "
        f"type={table_metadata['content_type']})"
    )
    print(
        "Retrieved financial table excerpt: "
        f"{table_result['content'].replace(chr(10), ' ')[:500]}"
    )


if __name__ == "__main__":
    try:
        run_ingestion()
    except FileNotFoundError as error:
        raise SystemExit(f"Error: {error}") from error