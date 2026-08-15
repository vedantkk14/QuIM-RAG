"""
Django management command to validate hypothetical questions.

Phase 4: Basic Hypothetical Question Validation.

Usage:
    python manage.py validate_questions              # validate unvalidated or all questions
    python manage.py validate_questions --force       # re-run validation on all questions
    python manage.py validate_questions --doc-id 5    # specific document
"""

import time
from collections import defaultdict

from django.core.management.base import BaseCommand
from django.db import transaction

from documents.models import DocumentChunk
from retrieval.models import HypotheticalQuestion
from retrieval.question_validator import QuestionValidator


class Command(BaseCommand):
    help = (
        "Validate generated hypothetical questions using deterministic quality checks. "
        "Updates validation status (VALID/REJECTED) and stores validation reason."
    )

    def add_arguments(self, parser):
        parser.add_argument(
            "--force",
            action="store_true",
            default=False,
            help="Re-evaluate validation on all questions even if previously evaluated.",
        )
        parser.add_argument(
            "--doc-id",
            type=int,
            default=None,
            help="Only validate questions for chunks from this document ID.",
        )

    def handle(self, *args, **options):
        force = options["force"]
        doc_id = options["doc_id"]

        self.stdout.write(self.style.NOTICE(
            "\n+==============================================+\n"
            "|   QuIM-RAG - Hypothetical Question Validator |\n"
            "+==============================================+\n"
        ))

        if force:
            self.stdout.write(self.style.WARNING(
                "[!] Force mode: re-evaluating validation on all questions.\n"
            ))

        if doc_id:
            self.stdout.write(f"  Filtering to document ID: {doc_id}\n")

        start_time = time.time()
        validator = QuestionValidator()

        # ── Fetch questions ───────────────────────────────────────
        questions_qs = HypotheticalQuestion.objects.select_related(
            "chunk", "chunk__document"
        ).order_by("chunk_id", "id")

        if doc_id is not None:
            questions_qs = questions_qs.filter(chunk__document_id=doc_id)

        questions = list(questions_qs)

        if not questions:
            self.stdout.write(self.style.WARNING(
                "\nNo hypothetical questions found to validate. "
                "Run `python manage.py generate_questions` first.\n"
            ))
            return

        # ── Group questions by chunk for chunk-scoped deduplication ──
        chunk_map = defaultdict(list)
        for q in questions:
            chunk_map[q.chunk_id].append(q)

        stats = {
            "questions_processed": 0,
            "questions_valid": 0,
            "questions_rejected": 0,
            "chunks_processed": len(chunk_map),
            "chunks_zero_valid": 0,
            "rejection_breakdown": defaultdict(int),
        }

        updated_records = []

        for chunk_id, chunk_questions in chunk_map.items():
            seen_normalized: set[str] = set()
            chunk_valid_count = 0

            for q in chunk_questions:
                res = validator.validate(
                    q.question,
                    chunk=q.chunk,
                    seen_normalized=seen_normalized,
                )

                stats["questions_processed"] += 1

                new_status = "VALID" if res["is_valid"] else "REJECTED"
                new_reason = res["reason"]

                if res["is_valid"]:
                    stats["questions_valid"] += 1
                    chunk_valid_count += 1
                else:
                    stats["questions_rejected"] += 1
                    stats["rejection_breakdown"][new_reason] += 1

                # Update in-memory and queue for bulk update
                q.validation_status = new_status
                q.validation_reason = new_reason
                if not res["is_valid"]:
                    q.rejection_reason = new_reason
                else:
                    q.rejection_reason = ""

                updated_records.append(q)

            if chunk_valid_count == 0:
                stats["chunks_zero_valid"] += 1

        # ── Persist updates atomically ────────────────────────────
        with transaction.atomic():
            HypotheticalQuestion.objects.bulk_update(
                updated_records,
                ["validation_status", "validation_reason", "rejection_reason"],
                batch_size=500,
            )

        duration = round(time.time() - start_time, 2)

        self.stdout.write(self.style.SUCCESS(
            f"\n[OK] Question validation complete!\n"
            f"\n"
            f"  +-----------------------------------------+\n"
            f"  | Questions processed:         {stats['questions_processed']:>8,}   |\n"
            f"  | Questions valid:             {stats['questions_valid']:>8,}   |\n"
            f"  | Questions rejected:          {stats['questions_rejected']:>8,}   |\n"
            f"  |                                         |\n"
            f"  | Chunks processed:            {stats['chunks_processed']:>8,}   |\n"
            f"  | Chunks with 0 valid questions: {stats['chunks_zero_valid']:>6,}   |\n"
            f"  |                                         |\n"
            f"  | Duration:                    {duration:>7.2f}s   |\n"
            f"  +-----------------------------------------+\n"
        ))

        if stats["questions_rejected"] > 0:
            self.stdout.write(self.style.NOTICE("  Rejection breakdown:"))
            for reason, count in sorted(
                stats["rejection_breakdown"].items(), key=lambda x: -x[1]
            ):
                self.stdout.write(f"    * {reason}: {count}")
            self.stdout.write("")
