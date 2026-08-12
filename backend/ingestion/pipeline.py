"""
Document ingestion pipeline orchestrator.
Coordinates parsing → cleaning → chunking → metadata extraction → storage.
"""

import logging
import time
import traceback

from django.conf import settings
from django.utils import timezone

from documents.models import Document, DocumentChunk, ProcessingLog
from .parsers import get_parser
from .cleaners import TextCleaner
from .chunkers import SemanticChunker
from .metadata import MetadataExtractor

logger = logging.getLogger(__name__)


class DocumentPipeline:
    """
    Orchestrates the full document ingestion pipeline.

    Pipeline stages:
    1. PARSING   — Extract raw text and structure from the file
    2. CLEANING  — Normalize, deduplicate, remove artifacts
    3. CHUNKING  — Split into semantic chunks
    4. METADATA  — Extract document-level and chunk-level metadata
    5. STORAGE   — Save chunks and metadata to the database
    """

    def __init__(self):
        self.cleaner = TextCleaner()
        self.chunker = SemanticChunker()
        self.metadata_extractor = MetadataExtractor()

    def run(self, document_id: int) -> bool:
        """
        Run the full pipeline for a given document.
        Returns True on success, False on failure.
        """
        try:
            doc = Document.objects.get(id=document_id)
        except Document.DoesNotExist:
            logger.error(f"Document {document_id} not found")
            return False

        logger.info(f"Starting pipeline for document: {doc.title} (id={doc.id})")
        doc.status = "processing"
        doc.save(update_fields=["status"])

        try:
            # ── Stage 1: Parsing ──────────────────────────────
            parse_result = self._run_stage(
                doc, "parsing", self._parse, doc
            )
            if parse_result is None:
                return False

            pages, parser_metadata, page_count = parse_result

            # ── Stage 2: Cleaning ─────────────────────────────
            cleaned_text = self._run_stage(
                doc, "cleaning", self._clean, pages
            )
            if cleaned_text is None:
                return False

            # ── Stage 3: Chunking ─────────────────────────────
            chunks = self._run_stage(
                doc, "chunking", self._chunk, cleaned_text
            )
            if chunks is None:
                return False

            # ── Stage 4: Metadata + Storage ───────────────────
            self._run_stage(
                doc, "metadata", self._extract_and_store,
                doc, chunks, pages, parser_metadata, cleaned_text, page_count,
            )

            # ── Mark complete ─────────────────────────────────
            doc.status = "processed"
            doc.processed_at = timezone.now()
            doc.chunk_count = len(chunks)
            doc.page_count = page_count
            doc.word_count = len(cleaned_text.split())
            doc.error_message = ""
            doc.save()

            logger.info(
                f"Pipeline complete for '{doc.title}': "
                f"{len(chunks)} chunks, {doc.word_count} words"
            )
            return True

        except Exception as e:
            doc.status = "failed"
            doc.error_message = str(e)
            doc.save()
            logger.exception(f"Pipeline failed for document {doc.id}")
            return False

    def _run_stage(self, doc, stage_name, func, *args, **kwargs):
        """Run a pipeline stage with timing and logging."""
        log = ProcessingLog.objects.create(
            document=doc, stage=stage_name, status="started",
            message=f"Starting {stage_name}...",
        )
        start_time = time.time()

        try:
            result = func(*args, **kwargs)
            duration = time.time() - start_time
            log.status = "completed"
            log.duration_seconds = round(duration, 3)
            log.message = f"{stage_name.capitalize()} completed in {duration:.2f}s"
            log.save()
            return result

        except Exception as e:
            duration = time.time() - start_time
            log.status = "failed"
            log.duration_seconds = round(duration, 3)
            log.message = f"{stage_name.capitalize()} failed: {traceback.format_exc()}"
            log.save()

            doc.status = "failed"
            doc.error_message = f"{stage_name} error: {str(e)}"
            doc.save()

            logger.exception(f"Stage '{stage_name}' failed for document {doc.id}")
            raise

    # ── Stage Implementations ──────────────────────────────────

    def _parse(self, doc: Document) -> tuple:
        """Parse the document file."""
        file_path = doc.file.path
        parser = get_parser(file_path)
        logger.info(f"Using parser: {parser.__class__.__name__}")

        result = parser.parse(file_path)
        return result.pages, result.metadata, result.page_count

    def _clean(self, pages: list[dict]) -> str:
        """Clean the parsed text."""
        return self.cleaner.clean(pages)

    def _chunk(self, cleaned_text: str) -> list:
        """Chunk the cleaned text."""
        return self.chunker.chunk(cleaned_text)

    def _extract_and_store(
        self,
        doc: Document,
        chunks: list,
        pages: list[dict],
        parser_metadata: dict,
        cleaned_text: str,
        page_count: int,
    ):
        """Extract metadata and store chunks in the database."""
        file_path = doc.file.path

        # Extract document-level metadata
        doc_metadata = self.metadata_extractor.extract_document_metadata(
            file_path, parser_metadata, cleaned_text, page_count,
        )

        # Update document with extracted metadata
        doc.author = doc_metadata.get("author", "")[:255]
        doc.language = doc_metadata.get("language", "en")[:10]
        doc.extra_metadata = doc_metadata

        # Parse and set dates if available
        if doc_metadata.get("creation_date"):
            try:
                from datetime import datetime
                doc.creation_date = datetime.fromisoformat(
                    doc_metadata["creation_date"]
                )
            except (ValueError, TypeError):
                pass

        doc.save()

        # Delete any existing chunks (in case of reprocessing)
        doc.chunks.all().delete()

        # Create chunks with metadata
        chunk_objects = []
        for i, chunk in enumerate(chunks):
            # Extract chunk-level metadata
            chunk_meta = self.metadata_extractor.extract_chunk_metadata(
                chunk_content=chunk.content,
                chunk_index=i,
                total_chunks=len(chunks),
                pages=pages,
                start_sentence=chunk.start_sentence,
                end_sentence=chunk.end_sentence,
            )

            chunk_objects.append(DocumentChunk(
                document=doc,
                chunk_index=i,
                content=chunk.content,
                token_count=chunk.token_count,
                char_count=chunk.char_count,
                start_page=chunk_meta.get("start_page"),
                end_page=chunk_meta.get("end_page"),
                section_heading=chunk_meta.get("section_heading", "")[:500],
                metadata=chunk_meta,
            ))

        # Bulk create for efficiency
        DocumentChunk.objects.bulk_create(chunk_objects)
        logger.info(f"Stored {len(chunk_objects)} chunks for document {doc.id}")
