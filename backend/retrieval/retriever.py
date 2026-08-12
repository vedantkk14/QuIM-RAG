"""
Retriever — Embeds a user query and retrieves relevant chunks from FAISS.

Bridges the embedding service, vector index, and the database to produce
fully hydrated retrieval results with chunk text and metadata.
"""

import logging
from dataclasses import dataclass, field

from documents.models import DocumentChunk
from .embedding_service import EmbeddingService
from .vector_index import VectorIndex

logger = logging.getLogger(__name__)


@dataclass
class RetrievedChunk:
    """A single retrieval result with full context."""
    chunk_id: int
    document_id: int
    document_title: str
    chunk_index: int
    content: str
    similarity_score: float
    start_page: int | None = None
    end_page: int | None = None
    section_heading: str = ""
    token_count: int = 0
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "document_title": self.document_title,
            "chunk_index": self.chunk_index,
            "content": self.content,
            "similarity_score": self.similarity_score,
            "start_page": self.start_page,
            "end_page": self.end_page,
            "section_heading": self.section_heading,
            "token_count": self.token_count,
        }


class Retriever:
    """
    Accepts a user query, embeds it, searches FAISS, and returns
    fully hydrated RetrievedChunk objects.
    """

    def __init__(self):
        self.embedding_service = EmbeddingService()
        self.vector_index = VectorIndex()

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        """
        Retrieve the top-k most relevant chunks for a query.

        Args:
            query: The user's natural language question.
            top_k: Number of chunks to retrieve.

        Returns:
            List of RetrievedChunk objects sorted by relevance (descending).
        """
        # 1. Embed the query
        query_embedding = self.embedding_service.embed(query)

        # 2. Search FAISS
        search_results = self.vector_index.search(query_embedding, top_k)

        if not search_results:
            logger.info("FAISS search returned no results.")
            return []

        # 3. Fetch full chunk records from DB
        chunk_ids = [r["chunk_id"] for r in search_results]
        db_chunks = {
            c.id: c
            for c in DocumentChunk.objects.filter(id__in=chunk_ids)
        }

        # 4. Assemble results, preserving FAISS ranking order
        results = []
        for entry in search_results:
            chunk = db_chunks.get(entry["chunk_id"])
            if chunk is None:
                logger.warning(
                    f"Chunk {entry['chunk_id']} in FAISS map but not in DB. "
                    "Index may be stale."
                )
                continue

            results.append(RetrievedChunk(
                chunk_id=chunk.id,
                document_id=entry["document_id"],
                document_title=entry["document_title"],
                chunk_index=entry["chunk_index"],
                content=chunk.content,
                similarity_score=entry["similarity_score"],
                start_page=chunk.start_page,
                end_page=chunk.end_page,
                section_heading=chunk.section_heading,
                token_count=chunk.token_count,
                metadata=chunk.metadata or {},
            ))

        logger.info(
            f"Retrieved {len(results)} chunks for query: "
            f"'{query[:60]}...'" if len(query) > 60 else
            f"Retrieved {len(results)} chunks for query: '{query}'"
        )
        return results
