"""
FAISS Vector Index Manager.

Handles building, persisting, loading, and querying the FAISS index
that maps document chunks to dense embedding vectors.
"""

import json
import logging
import time
from pathlib import Path

import faiss
import numpy as np
from django.conf import settings

from documents.models import Document, DocumentChunk
from .embedding_service import EmbeddingService

logger = logging.getLogger(__name__)


class VectorIndex:
    """
    Manages a FAISS flat inner-product index over document chunk embeddings.

    The index is persisted as two files:
        - faiss_index.bin  — the FAISS binary index
        - chunk_map.json   — maps vector position → chunk metadata
    """

    def __init__(self):
        self.embedding_service = EmbeddingService()
        self.index: faiss.IndexFlatIP | None = None
        self.chunk_map: list[dict] = []

        self.index_path = Path(
            getattr(settings, "FAISS_INDEX_PATH",
                    settings.DATA_DIR / "indexes" / "faiss_index.bin")
        )
        self.map_path = Path(
            getattr(settings, "FAISS_CHUNK_MAP_PATH",
                    settings.DATA_DIR / "indexes" / "chunk_map.json")
        )

    # ── Build ──────────────────────────────────────────────────────

    def build(self) -> dict:
        """
        Build the FAISS index from all processed document chunks.

        Steps:
            1. Fetch all chunks from processed documents
            2. Generate embeddings in batch
            3. Store embeddings in DocumentChunk.embedding field
            4. Build FAISS IndexFlatIP
            5. Persist index + chunk map to disk

        Returns:
            dict with build stats (total_chunks, dimension, duration_seconds).
        """
        start = time.time()

        # Fetch chunks from processed documents only
        chunks = list(
            DocumentChunk.objects.filter(
                document__status="processed"
            ).select_related("document").order_by("id")
        )

        if not chunks:
            raise ValueError(
                "No processed document chunks found. "
                "Upload and process documents first."
            )

        logger.info(f"Building FAISS index from {len(chunks)} chunks...")

        # Extract text content
        texts = [c.content for c in chunks]

        # Generate embeddings
        embeddings = self.embedding_service.embed_batch(texts)
        dimension = embeddings.shape[1]

        logger.info(
            f"Generated {len(embeddings)} embeddings "
            f"(dim={dimension})"
        )

        # Store embeddings back into DB
        for i, chunk in enumerate(chunks):
            chunk.embedding = embeddings[i].tobytes()
        DocumentChunk.objects.bulk_update(chunks, ["embedding"], batch_size=200)
        logger.info("Stored embeddings in DocumentChunk.embedding field")

        # Build FAISS index (inner product on L2-normalized vectors = cosine sim)
        self.index = faiss.IndexFlatIP(dimension)
        self.index.add(embeddings)

        # Build chunk map: position → metadata
        self.chunk_map = []
        for i, chunk in enumerate(chunks):
            self.chunk_map.append({
                "chunk_id": chunk.id,
                "document_id": chunk.document_id,
                "document_title": chunk.document.title,
                "chunk_index": chunk.chunk_index,
                "start_page": chunk.start_page,
                "end_page": chunk.end_page,
                "section_heading": chunk.section_heading,
            })

        # Persist
        self._save()

        duration = round(time.time() - start, 2)
        stats = {
            "total_chunks": len(chunks),
            "dimension": dimension,
            "duration_seconds": duration,
        }
        logger.info(f"FAISS index built: {stats}")
        return stats

    # ── Load ───────────────────────────────────────────────────────

    def load(self) -> bool:
        """
        Load a previously persisted FAISS index from disk.

        Returns:
            True if loaded successfully, False if index files don't exist.
        """
        if not self.index_path.exists() or not self.map_path.exists():
            logger.warning("FAISS index files not found on disk.")
            return False

        self.index = faiss.read_index(str(self.index_path))
        with open(self.map_path, "r", encoding="utf-8") as f:
            self.chunk_map = json.load(f)

        logger.info(
            f"FAISS index loaded: {self.index.ntotal} vectors, "
            f"{len(self.chunk_map)} chunk mappings"
        )
        return True

    def ensure_loaded(self):
        """Load the index if not already in memory."""
        if self.index is None:
            if not self.load():
                raise FileNotFoundError(
                    "FAISS index not found. "
                    "Run 'python manage.py build_vector_index' first."
                )

    # ── Search ─────────────────────────────────────────────────────

    def search(
        self, query_embedding: np.ndarray, top_k: int = 5
    ) -> list[dict]:
        """
        Search the FAISS index for the most similar chunks.

        Args:
            query_embedding: 1-D numpy array (normalized).
            top_k: Number of results to return.

        Returns:
            List of dicts with chunk metadata + similarity score.
        """
        self.ensure_loaded()

        # Reshape for FAISS (expects 2D)
        query_vec = query_embedding.reshape(1, -1).astype(np.float32)
        top_k = min(top_k, self.index.ntotal)

        scores, indices = self.index.search(query_vec, top_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self.chunk_map):
                continue
            entry = self.chunk_map[idx].copy()
            entry["similarity_score"] = round(float(score), 4)
            results.append(entry)

        return results

    # ── Status ─────────────────────────────────────────────────────

    def get_status(self) -> dict:
        """Return index metadata for the status endpoint."""
        exists = self.index_path.exists() and self.map_path.exists()
        status = {"index_exists": exists}

        if exists:
            import os
            stat = os.stat(self.index_path)
            status["index_size_bytes"] = stat.st_size
            status["last_built"] = stat.st_mtime

            # Load map to get chunk count without loading full index
            try:
                with open(self.map_path, "r", encoding="utf-8") as f:
                    chunk_map = json.load(f)
                status["total_vectors"] = len(chunk_map)
            except Exception:
                status["total_vectors"] = None

        return status

    # ── Persistence ────────────────────────────────────────────────

    def _save(self):
        """Write FAISS index and chunk map to disk."""
        self.index_path.parent.mkdir(parents=True, exist_ok=True)

        faiss.write_index(self.index, str(self.index_path))
        with open(self.map_path, "w", encoding="utf-8") as f:
            json.dump(self.chunk_map, f, indent=2)

        logger.info(f"FAISS index persisted to {self.index_path}")
