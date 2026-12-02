"""Sentence Transformer embeddings shared by documents and questions."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from sentence_transformers import SentenceTransformer

MODEL_NAME = "all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def _load_model() -> SentenceTransformer:
    return SentenceTransformer(MODEL_NAME)


def encode_texts(texts: list[str]) -> np.ndarray:
    """Encode text into normalized vectors using the shared embedding model."""
    if not texts or any(not text.strip() for text in texts):
        raise ValueError("Provide one or more non-empty texts to embed.")

    vectors = _load_model().encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return np.asarray(vectors, dtype=np.float32)
