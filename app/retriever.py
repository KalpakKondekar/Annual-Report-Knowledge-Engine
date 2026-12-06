"""Hybrid semantic and local keyword retrieval for report chunks."""

import math
import re
from collections import Counter
from typing import Any

from app.embeddings import generate_embeddings
from app.vector_store import get_collection, query_chunks


_TOKEN_PATTERN = re.compile(r"\w+", re.UNICODE)
_STOPWORDS = {
    "a",
    "an",
    "are",
    "do",
    "does",
    "for",
    "give",
    "how",
    "in",
    "is",
    "me",
    "of",
    "please",
    "the",
    "to",
    "what",
    "which",
    "who",
    "why",
}
_SEMANTIC_CANDIDATE_COUNT = 10
_RRF_CONSTANT = 60


def _tokens(text: str) -> list[str]:
    return _TOKEN_PATTERN.findall(text.casefold())


def _keyword_search(query: str, limit: int) -> list[dict[str, Any]]:
    query_tokens = [
        token for token in _tokens(query) if token not in _STOPWORDS
    ]
    if not query_tokens:
        return []

    collection_data = get_collection().get(
        include=["documents", "metadatas"]
    )
    ids = collection_data["ids"]
    documents = collection_data["documents"] or []
    metadatas = collection_data["metadatas"] or []
    search_texts = [
        f"{document or ''} {(metadata or {}).get('section', '')}"
        for document, metadata in zip(documents, metadatas)
    ]
    document_tokens = [_tokens(text) for text in search_texts]
    document_frequency: Counter[str] = Counter(
        token
        for tokens in document_tokens
        for token in set(tokens)
    )
    total_documents = len(ids)
    if total_documents == 0:
        return []

    term_weights = {
        token: math.log1p(
            (total_documents - document_frequency[token] + 0.5)
            / (document_frequency[token] + 0.5)
        )
        for token in set(query_tokens)
    }
    total_weight = sum(term_weights.values())
    query_phrases = [
        " ".join(query_tokens[start:start + size])
        for size in range(2, min(len(query_tokens), 6) + 1)
        for start in range(len(query_tokens) - size + 1)
    ]
    if "total" in query_tokens and "revenue" in query_tokens:
        query_phrases.append("revenue from operations")

    matches: list[dict[str, Any]] = []
    for chunk_id, document, metadata, tokens in zip(
        ids,
        documents,
        metadatas,
        document_tokens,
    ):
        metadata = metadata or {}
        token_set = set(tokens)
        matched_tokens = token_set.intersection(term_weights)
        if not matched_tokens:
            continue

        normalized_document = " ".join(tokens)
        longest_phrase = max(
            (
                len(phrase.split())
                for phrase in query_phrases
                if f" {phrase} " in f" {normalized_document} "
            ),
            default=0,
        )
        row_phrase_length = max(
            (
                len(phrase.split())
                for phrase in query_phrases
                if any(
                    " ".join(_tokens(line)).startswith(f"{phrase} ")
                    and any(token.isdigit() for token in _tokens(line))
                    for line in (document or "").splitlines()
                )
            ),
            default=0,
        )
        coverage = (
            sum(term_weights[token] for token in matched_tokens) / total_weight
            if total_weight
            else 0.0
        )
        year_or_figure_matches = sum(
            token.isdigit() and token in token_set
            for token in set(query_tokens)
        )
        score = (
            coverage
            + (1.0 + 0.25 * longest_phrase if longest_phrase else 0.0)
            + (0.5 if metadata.get("content_type") == "table" and longest_phrase else 0.0)
            + (0.75 if row_phrase_length else 0.0)
            + (0.25 if metadata.get("table_type") and longest_phrase else 0.0)
            + 0.15 * year_or_figure_matches
        )
        if score <= 0:
            continue

        matches.append(
            {
                "chunk_id": chunk_id,
                "content": document,
                "metadata": metadata,
                "keyword_score": score,
            }
        )

    matches.sort(key=lambda result: result["keyword_score"], reverse=True)
    return matches[:limit]


def retrieve_relevant_chunks(
    query: str,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Combine semantic and keyword rankings, deduplicating by chunk ID."""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string.")
    if top_k < 1:
        raise ValueError("top_k must be greater than zero.")

    query_embedding = generate_embeddings([query])[0]
    semantic_results = query_chunks(
        query_embedding,
        n_results=_SEMANTIC_CANDIDATE_COUNT,
    )
    keyword_results = _keyword_search(query, limit=max(top_k, 10))

    combined: dict[str, dict[str, Any]] = {}
    for result_set, rank_key in (
        (semantic_results, "semantic_rank"),
        (keyword_results, "keyword_rank"),
    ):
        for rank, result in enumerate(result_set, start=1):
            chunk_id = result["chunk_id"]
            combined_result = combined.setdefault(
                chunk_id,
                {
                    "chunk_id": chunk_id,
                    "content": result["content"],
                    "metadata": dict(result["metadata"]),
                    "hybrid_score": 0.0,
                    "semantic_rank": None,
                    "keyword_rank": None,
                },
            )
            combined_result[rank_key] = rank
            weight = (
                1.25
                if rank_key == "keyword_rank"
                and result["metadata"].get("content_type") == "table"
                else 1.0
            )
            combined_result["hybrid_score"] += 1.0 / (
                _RRF_CONSTANT + rank
            ) * weight
            if "distance" in result:
                combined_result["distance"] = result["distance"]
            if "keyword_score" in result:
                combined_result["keyword_score"] = result["keyword_score"]

    ranked_results = sorted(
        combined.values(),
        key=lambda result: result["hybrid_score"],
        reverse=True,
    )
    return ranked_results[:top_k]