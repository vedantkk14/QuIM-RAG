"""
Django management command to build the FAISS vector index.

Usage:
    python manage.py build_vector_index
"""

from django.core.management.base import BaseCommand

from retrieval.vector_index import VectorIndex


class Command(BaseCommand):
    help = (
        "Build the FAISS vector index from all processed document chunks. "
        "This generates embeddings and persists the index to disk."
    )

    def handle(self, *args, **options):
        self.stdout.write(self.style.NOTICE(
            "\n╔══════════════════════════════════════════╗\n"
            "║   QuIM-RAG — Building Vector Index       ║\n"
            "╚══════════════════════════════════════════╝\n"
        ))

        try:
            vi = VectorIndex()
            stats = vi.build()

            self.stdout.write(self.style.SUCCESS(
                f"\n✓ Index built successfully!\n"
                f"  • Total chunks indexed: {stats['total_chunks']}\n"
                f"  • Embedding dimension:  {stats['dimension']}\n"
                f"  • Time taken:           {stats['duration_seconds']}s\n"
            ))

        except ValueError as e:
            self.stderr.write(self.style.ERROR(f"\n✗ {e}\n"))

        except Exception as e:
            self.stderr.write(self.style.ERROR(
                f"\n✗ Index build failed: {e}\n"
            ))
            raise
