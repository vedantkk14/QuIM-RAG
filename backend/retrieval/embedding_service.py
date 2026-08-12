"""
Embedding Service — Singleton wrapper around sentence-transformers.

Provides a unified interface for generating text embeddings used by
the FAISS vector index and query pipeline.
"""

import logging
import numpy as np
from typing import Optional

from django.conf import settings

logger = logging.getLogger(__name__)


class EmbeddingService:
    """
    Lazy-loading singleton for sentence-transformers embedding model.

    Usage:
        service = EmbeddingService()
        vec = service.embed("some text")           # single text
        vecs = service.embed_batch(["a", "b"])      # batch
    """

    _instance: Optional["EmbeddingService"] = None
    _model = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    @property
    def model_name(self) -> str:
        return getattr(settings, "EMBEDDING_MODEL", "all-MiniLM-L6-v2")

    @property
    def model(self):
        """Lazy-load the SentenceTransformer model."""
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            logger.info(f"Loading embedding model: {self.model_name}")
            self._model = SentenceTransformer(self.model_name)
            logger.info(
                f"Embedding model loaded — dimension: {self.dimension}"
            )
        return self._model

    @property
    def dimension(self) -> int:
        """Return the embedding vector dimension."""
        if hasattr(self.model, "get_embedding_dimension"):
            return self.model.get_embedding_dimension()
        return self.model.get_sentence_embedding_dimension()

    def embed(self, text: str) -> np.ndarray:
        """
        Generate a single normalized embedding vector.

        Returns:
            1-D numpy array of shape (dimension,), L2-normalized.
        """
        vec = self.model.encode(
            text, show_progress_bar=False, normalize_embeddings=True
        )
        return np.array(vec, dtype=np.float32)

    def embed_batch(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        """
        Generate normalized embeddings for a list of texts.

        Returns:
            2-D numpy array of shape (len(texts), dimension), L2-normalized.
        """
        vecs = self.model.encode(
            texts,
            show_progress_bar=True,
            normalize_embeddings=True,
            batch_size=batch_size,
        )
        return np.array(vecs, dtype=np.float32)
