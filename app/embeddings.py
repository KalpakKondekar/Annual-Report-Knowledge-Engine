"""Sentence Transformer embeddings for extracted report chunks."""

from functools import lru_cache
from typing import Sequence

from sentence_transformers import SentenceTransformer

from config import EMBEDDING_MODEL_NAME


@lru_cache(maxsize=1)
def _load_model() -> SentenceTransformer:
    """Load the embedding model once per process."""
    return SentenceTransformer(EMBEDDING_MODEL_NAME)


def generate_embeddings(texts: Sequence[str]) -> list[list[float]]:
    """Generate normalized embeddings for a sequence of text chunks."""
    if not texts:
        return []

    encoded = _load_model().encode(
        list(texts),
        batch_size=64,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=len(texts) >= 100,
    )
    return [[float(value) for value in embedding] for embedding in encoded]