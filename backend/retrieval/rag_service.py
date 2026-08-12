"""
RAG Service — Top-level orchestrator for the baseline RAG pipeline.

Pipeline:
    User Query → Embedding → FAISS Retrieval → Context Assembly → LLM → Answer

This module is the single entry point called by Django views.
All error handling is centralized here.
"""

import logging

from django.conf import settings

from .retriever import Retriever
from .context_builder import build_context
from .llm_client import LLMClient

logger = logging.getLogger(__name__)


class RAGService:
    """
    Orchestrates the full baseline RAG pipeline.

    Usage:
        service = RAGService()
        result = service.query("What is X?")
        # result = {"answer": "...", "sources": [...], "retrieved_chunks": [...]}
    """

    def __init__(self):
        self.retriever = Retriever()
        self.llm_client = LLMClient()
        self.default_top_k = getattr(settings, "RAG_TOP_K", 5)
        self.max_context_tokens = getattr(
            settings, "RAG_MAX_CONTEXT_TOKENS", 3000
        )

    def query(self, user_query: str, top_k: int | None = None) -> dict:
        """
        Execute the full RAG pipeline for a user question.

        Args:
            user_query: The user's natural language question.
            top_k: Override for number of chunks to retrieve.

        Returns:
            dict with keys: answer, sources, retrieved_chunks, metadata.

        Raises:
            ValueError: If query is empty.
            FileNotFoundError: If FAISS index not built.
            RuntimeError: If LLM call fails (answer still returned as fallback).
        """
        if not user_query or not user_query.strip():
            raise ValueError("Query cannot be empty.")

        top_k = top_k or self.default_top_k
        query_text = user_query.strip()

        logger.info(f"RAG query: '{query_text[:80]}' (top_k={top_k})")

        # ── Step 1: Retrieve relevant chunks ──────────────────────
        retrieved = self.retriever.retrieve(query_text, top_k=top_k)

        retrieved_dicts = [chunk.to_dict() for chunk in retrieved]

        if not retrieved:
            return {
                "answer": (
                    "No relevant documents were found for your question. "
                    "Please ensure documents have been uploaded, processed, "
                    "and the vector index has been built."
                ),
                "sources": [],
                "retrieved_chunks": [],
                "metadata": {"top_k": top_k, "chunks_found": 0},
            }

        # ── Step 2: Build context ─────────────────────────────────
        context, sources = build_context(
            retrieved, max_context_tokens=self.max_context_tokens
        )

        # ── Step 3: Generate answer via LLM ───────────────────────
        try:
            answer = self.llm_client.generate(query_text, context)
        except RuntimeError as e:
            logger.error(f"LLM generation failed: {e}")
            # Fallback: return retrieved chunks without LLM answer
            answer = (
                "The language model is currently unavailable. "
                "Below are the most relevant document excerpts found "
                "for your query:\n\n"
            )
            for i, chunk in enumerate(retrieved, 1):
                answer += (
                    f"**[Source {i}] {chunk.document_title}**\n"
                    f"{chunk.content[:300]}...\n\n"
                )

        return {
            "answer": answer,
            "sources": sources,
            "retrieved_chunks": retrieved_dicts,
            "metadata": {
                "top_k": top_k,
                "chunks_found": len(retrieved),
                "sources_used": len(sources),
            },
        }
