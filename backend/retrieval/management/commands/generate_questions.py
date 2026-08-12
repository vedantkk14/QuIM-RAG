"""
Django management command to generate hypothetical questions from chunks.

Usage:
    python manage.py generate_questions              # skip existing
    python manage.py generate_questions --force       # regenerate all
    python manage.py generate_questions --doc-id 5    # specific document
"""

from django.core.management.base import BaseCommand

from retrieval.question_service import QuestionService


class Command(BaseCommand):
    help = (
        "Generate hypothetical questions for all processed document chunks "
        "using the configured LLM. Questions are validated and persisted."
    )

    def add_arguments(self, parser):
        parser.add_argument(
            "--force",
            action="store_true",
            default=False,
            help="Delete existing questions and regenerate for all chunks.",
        )
        parser.add_argument(
            "--doc-id",
            type=int,
            default=None,
            help="Only process chunks from this document ID.",
        )

    def handle(self, *args, **options):
        force = options["force"]
        doc_id = options["doc_id"]

        self.stdout.write(self.style.NOTICE(
            "\n╔══════════════════════════════════════════════╗\n"
            "║   QuIM-RAG — Hypothetical Question Generator ║\n"
            "╚══════════════════════════════════════════════╝\n"
        ))

        if force:
            self.stdout.write(self.style.WARNING(
                "⚠  Force mode: existing questions will be regenerated.\n"
            ))

        if doc_id:
            self.stdout.write(f"  Filtering to document ID: {doc_id}\n")

        def progress(idx, total, chunk):
            pct = ((idx + 1) / total) * 100
            self.stdout.write(
                f"  [{idx + 1}/{total}] ({pct:.0f}%) "
                f"Processing chunk {chunk.id} "
                f"— {chunk.document.title} (idx {chunk.chunk_index})",
                ending="\r",
            )
            self.stdout.flush()

        try:
            service = QuestionService()
            stats = service.process_all_chunks(
                force=force,
                document_id=doc_id,
                progress_callback=progress,
            )

            # Clear the progress line
            self.stdout.write(" " * 120, ending="\r")

            self.stdout.write(self.style.SUCCESS(
                f"\n✓ Question generation complete!\n"
                f"\n"
                f"  ┌─────────────────────────────────────┐\n"
                f"  │ Chunks total:        {stats['chunks_total']:>8,}       │\n"
                f"  │ Chunks processed:    {stats['chunks_processed']:>8,}       │\n"
                f"  │ Chunks skipped:      {stats['chunks_skipped']:>8,}       │\n"
                f"  │ Chunks failed:       {stats['chunks_failed']:>8,}       │\n"
                f"  │                                     │\n"
                f"  │ Questions generated: {stats['questions_generated']:>8,}       │\n"
                f"  │ Questions accepted:  {stats['questions_accepted']:>8,}       │\n"
                f"  │ Questions rejected:  {stats['questions_rejected']:>8,}       │\n"
                f"  │                                     │\n"
                f"  │ Duration:            {stats['duration_seconds']:>7.1f}s       │\n"
                f"  └─────────────────────────────────────┘\n"
            ))

            if stats["failed_chunk_ids"]:
                self.stderr.write(self.style.ERROR(
                    f"\n  Failed chunk IDs: {stats['failed_chunk_ids']}\n"
                ))

        except Exception as e:
            self.stderr.write(self.style.ERROR(
                f"\n✗ Question generation failed: {e}\n"
            ))
            raise
