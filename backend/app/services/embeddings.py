"""Module 2: Hugging Face sentence-transformer embeddings (lazy-loaded)."""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import Sequence

from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)


class Embedder:
    """Wraps a SentenceTransformer model for batch text and query embeddings."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        logger.info("Loading embedding model: %s", model_name)
        self._model = SentenceTransformer(model_name)

    @property
    def dimension(self) -> int:
        dim = self._model.get_sentence_embedding_dimension()
        return int(dim) if dim else 0

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a batch of texts as L2-normalized vectors (cosine-ready)."""
        if not texts:
            return []
        vectors = self._model.encode(
            list(texts),
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return [vector.tolist() for vector in vectors]

    def embed_query(self, query: str) -> list[float]:
        """Embed a single query string."""
        return self.embed_texts([query])[0]


@lru_cache
def get_embedder(model_name: str) -> Embedder:
    """Cached embedder factory (the model is heavy; load it once)."""
    return Embedder(model_name)
