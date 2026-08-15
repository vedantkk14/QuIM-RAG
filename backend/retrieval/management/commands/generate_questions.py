"""
Django management command to generate hypothetical questions from chunks.

Usage:
    python manage.py generate_questions              # incremental / skip existing
    python manage.py generate_questions --force       # regenerate all
    python manage.py generate_questions --doc-id 5    # specific document
"""

from django.core.management.base import BaseCommand

from retrieval.question_service import QuestionService


class Command(BaseCommand):
    help = (
        "Generate hypothetical questions for document chunks using the configured LLM. "
        "Incremental & idempotent: skips chunks that already have generated questions."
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
            "\n+==============================================+\n"
            "|   QuIM-RAG - Hypothetical Question Generator |\n"
            "+==============================================+\n"
        ))

        if force:
            self.stdout.write(self.style.WARNING(
                "[!] Force mode: existing questions will be regenerated.\n"
            ))

        if doc_id:
            self.stdout.write(f"  Filtering to document ID: {doc_id}\n")

        def progress(idx, total, chunk):
            pct = ((idx + 1) / total) * 100
            self.stdout.write(
                f"  [{idx + 1}/{total}] ({pct:.0f}%) "
                f"Generating for chunk {chunk.id} "
                f"(doc: {chunk.document.title}, idx: {chunk.chunk_index})",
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

            # Clear progress line if any
            self.stdout.write(" " * 120, ending="\r")

            if stats["chunks_new"] == 0 and not force:
                self.stdout.write(self.style.SUCCESS(
                    f"\nTotal chunks: {stats['chunks_total']}\n"
                    f"Already processed: {stats['chunks_already_processed']}\n"
                    f"New chunks: 0\n\n"
                    f"No new chunks require question generation.\n"
                ))
                return

            self.stdout.write(self.style.SUCCESS(
                f"\nTotal chunks: {stats['chunks_total']}\n"
                f"Already processed: {stats['chunks_already_processed']}\n"
                f"New chunks: {stats['chunks_new']}\n"
                f"Generated: {stats['chunks_processed']}\n"
                f"Questions created: {stats['questions_created']}\n"
                f"Failures: {stats['chunks_failed']}\n"
            ))

            if stats["failed_chunk_ids"]:
                self.stderr.write(self.style.ERROR(
                    f"Failed chunk IDs: {stats['failed_chunk_ids']}\n"
                ))

        except Exception as e:
            self.stderr.write(self.style.ERROR(
                f"\n[ERROR] Question generation failed: {e}\n"
            ))
            raise
