"""
Question Service — Batch processing orchestrator for hypothetical question generation.

Ties together:
    - QuestionGenerator (LLM calls)
    - validate_questions (deterministic validation)
    - HypotheticalQuestion model (persistence)

Handles per-chunk error isolation, idempotency, and progress reporting.
"""

import logging
import time

from django.db import transaction

from documents.models import Document, DocumentChunk
from .models import HypotheticalQuestion
from .question_generator import QuestionGenerator
from .question_validator import validate_questions

logger = logging.getLogger(__name__)


class QuestionService:
    """
    Orchestrates hypothetical question generation for document chunks.

    Usage:
        service = QuestionService()
        stats = service.process_all_chunks()
        # stats = {
        #     "chunks_processed": 250,
        #     "questions_generated": 1186,
        #     "questions_accepted": 1142,
        #     "questions_rejected": 44,
        #     "failed_chunks": 3,
        #     "skipped_chunks": 0,
        # }
    """

    def __init__(self):
        self.generator = QuestionGenerator()

    def process_all_chunks(
        self,
        force: bool = False,
        document_id: int | None = None,
        progress_callback=None,
    ) -> dict:
        """
        Generate questions for all valid chunks.

        Args:
            force: If True, delete existing questions and regenerate.
            document_id: If set, only process chunks from this document.
            progress_callback: Optional callable(chunk_index, total, chunk) for progress.

        Returns:
            Summary statistics dict.
        """
        start_time = time.time()

        # ── Fetch valid chunks ────────────────────────────────
        chunks_qs = DocumentChunk.objects.select_related("document").filter(
            document__status="processed",
        )

        if document_id is not None:
            chunks_qs = chunks_qs.filter(document_id=document_id)

        chunks = list(chunks_qs.order_by("document_id", "chunk_index"))

        if not chunks:
            logger.warning("No valid chunks found for question generation.")
            return self._empty_stats()

        stats = {
            "chunks_total": len(chunks),
            "chunks_processed": 0,
            "chunks_skipped": 0,
            "chunks_failed": 0,
            "questions_generated": 0,
            "questions_accepted": 0,
            "questions_rejected": 0,
            "failed_chunk_ids": [],
            "duration_seconds": 0,
        }

        for i, chunk in enumerate(chunks):
            if progress_callback:
                progress_callback(i, len(chunks), chunk)

            try:
                chunk_result = self.process_chunk(chunk, force=force)

                if chunk_result["skipped"]:
                    stats["chunks_skipped"] += 1
                else:
                    stats["chunks_processed"] += 1
                    stats["questions_generated"] += chunk_result["generated"]
                    stats["questions_accepted"] += chunk_result["accepted"]
                    stats["questions_rejected"] += chunk_result["rejected"]

            except Exception as e:
                stats["chunks_failed"] += 1
                stats["failed_chunk_ids"].append(chunk.id)
                logger.error(
                    f"Failed to generate questions for chunk {chunk.id} "
                    f"(doc: {chunk.document.title}): {e}"
                )

        stats["duration_seconds"] = round(time.time() - start_time, 2)
        logger.info(
            f"Question generation complete: "
            f"{stats['chunks_processed']} processed, "
            f"{stats['questions_accepted']} accepted, "
            f"{stats['chunks_failed']} failed "
            f"in {stats['duration_seconds']}s"
        )
        return stats

    def process_chunk(self, chunk: DocumentChunk, force: bool = False) -> dict:
        """
        Generate and persist questions for a single chunk.

        Args:
            chunk: The DocumentChunk to process.
            force: If True, delete existing questions first.

        Returns:
            Dict with keys: skipped, generated, accepted, rejected.
        """
        existing = HypotheticalQuestion.objects.filter(
            chunk=chunk, validation_status="accepted"
        )

        # ── Idempotency check ─────────────────────────────────
        if not force and existing.exists():
            logger.debug(
                f"Chunk {chunk.id} already has {existing.count()} questions, skipping"
            )
            return {"skipped": True, "generated": 0, "accepted": 0, "rejected": 0}

        # ── Force: clear existing questions ───────────────────
        if force:
            deleted_count, _ = HypotheticalQuestion.objects.filter(chunk=chunk).delete()
            if deleted_count:
                logger.debug(f"Deleted {deleted_count} existing questions for chunk {chunk.id}")

        # ── Skip chunks with too little content ───────────────
        if not chunk.content or len(chunk.content.strip()) < 50:
            logger.debug(f"Chunk {chunk.id} content too short, skipping")
            return {"skipped": True, "generated": 0, "accepted": 0, "rejected": 0}

        # ── Generate questions via LLM ────────────────────────
        raw_questions = self.generator.generate_for_chunk(chunk)

        # ── Validate ──────────────────────────────────────────
        accepted, rejected = validate_questions(raw_questions)

        # ── Persist ───────────────────────────────────────────
        model_name = self.generator.llm_client.model_name

        with transaction.atomic():
            # Persist accepted questions
            for q in accepted:
                HypotheticalQuestion.objects.create(
                    chunk=chunk,
                    question=q,
                    generation_model=model_name,
                    validation_status="accepted",
                )

            # Persist rejected questions (for audit)
            for r in rejected:
                HypotheticalQuestion.objects.create(
                    chunk=chunk,
                    question=r["question"],
                    generation_model=model_name,
                    validation_status="rejected",
                    rejection_reason=r["reason"],
                )

        logger.info(
            f"Chunk {chunk.id} ({chunk.document.title}): "
            f"{len(raw_questions)} generated, "
            f"{len(accepted)} accepted, {len(rejected)} rejected"
        )

        return {
            "skipped": False,
            "generated": len(raw_questions),
            "accepted": len(accepted),
            "rejected": len(rejected),
        }

    @staticmethod
    def _empty_stats() -> dict:
        return {
            "chunks_total": 0,
            "chunks_processed": 0,
            "chunks_skipped": 0,
            "chunks_failed": 0,
            "questions_generated": 0,
            "questions_accepted": 0,
            "questions_rejected": 0,
            "failed_chunk_ids": [],
            "duration_seconds": 0,
        }
