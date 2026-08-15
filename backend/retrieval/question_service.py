"""
Question Service — Batch processing orchestrator for hypothetical question generation.

Ties together:
    - QuestionGenerator (LLM calls)
    - validate_questions (deterministic validation)
    - HypotheticalQuestion model (persistence)

Handles per-chunk error isolation, strict idempotency (skips already-processed chunks),
and progress reporting.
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

    Incremental and idempotent: skips chunks that already have generated questions.

    Usage:
        service = QuestionService()
        stats = service.process_all_chunks()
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
        Generate questions for unprocessed document chunks.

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

        # ── Find chunks that already have generated questions ──
        existing_chunk_ids = set()
        if not force:
            existing_chunk_ids = set(
                HypotheticalQuestion.objects.filter(
                    chunk_id__in=[c.id for c in chunks]
                ).values_list("chunk_id", flat=True).distinct()
            )

        already_processed = len(existing_chunk_ids)
        new_chunks_count = len(chunks) - already_processed if not force else len(chunks)

        stats = {
            "chunks_total": len(chunks),
            "chunks_already_processed": already_processed,
            "chunks_new": new_chunks_count,
            "chunks_processed": 0,
            "chunks_skipped": already_processed,
            "chunks_failed": 0,
            "questions_generated": 0,
            "questions_created": 0,
            "questions_accepted": 0,
            "questions_rejected": 0,
            "failed_chunk_ids": [],
            "duration_seconds": 0,
        }

        # If no new chunks need processing and not force mode, return early
        if not force and new_chunks_count == 0:
            stats["duration_seconds"] = round(time.time() - start_time, 2)
            logger.info("All chunks already have generated questions. Skipping generation.")
            return stats

        for i, chunk in enumerate(chunks):
            # Skip chunks that already have questions (when not in force mode)
            if not force and chunk.id in existing_chunk_ids:
                continue

            if progress_callback:
                progress_callback(i, len(chunks), chunk)

            try:
                chunk_result = self.process_chunk(chunk, force=force)

                if chunk_result["skipped"]:
                    pass  # already counted
                else:
                    stats["chunks_processed"] += 1
                    stats["questions_generated"] += chunk_result["generated"]
                    stats["questions_created"] += chunk_result["accepted"]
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
            f"{stats['questions_created']} created, "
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
        # ── Idempotency check ─────────────────────────────────
        if not force and HypotheticalQuestion.objects.filter(chunk=chunk).exists():
            logger.debug(
                f"Chunk {chunk.id} already has questions, skipping"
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
            # Persist accepted / valid questions
            for q in accepted:
                HypotheticalQuestion.objects.create(
                    chunk=chunk,
                    question=q,
                    generation_model=model_name,
                    validation_status="VALID",
                    validation_reason="Passed basic validation",
                )

            # Persist rejected questions (for audit)
            for r in rejected:
                HypotheticalQuestion.objects.create(
                    chunk=chunk,
                    question=r["question"],
                    generation_model=model_name,
                    validation_status="REJECTED",
                    validation_reason=r["reason"],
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
            "chunks_already_processed": 0,
            "chunks_new": 0,
            "chunks_processed": 0,
            "chunks_skipped": 0,
            "chunks_failed": 0,
            "questions_generated": 0,
            "questions_created": 0,
            "questions_accepted": 0,
            "questions_rejected": 0,
            "failed_chunk_ids": [],
            "duration_seconds": 0,
        }
