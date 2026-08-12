import hashlib
from django.db import models


class Document(models.Model):
    """Represents an uploaded document in the system."""

    SOURCE_TYPES = [
        ("pdf", "PDF"),
        ("txt", "Plain Text"),
        ("html", "HTML / Web"),
        ("docx", "Word Document"),
        ("md", "Markdown"),
    ]

    STATUS_CHOICES = [
        ("uploaded", "Uploaded"),
        ("processing", "Processing"),
        ("processed", "Processed"),
        ("failed", "Failed"),
    ]

    title = models.CharField(max_length=500)
    file = models.FileField(upload_to="raw/")
    source_type = models.CharField(max_length=10, choices=SOURCE_TYPES)
    file_hash = models.CharField(max_length=64, unique=True, db_index=True)
    status = models.CharField(
        max_length=20, choices=STATUS_CHOICES, default="uploaded"
    )

    # Document stats
    page_count = models.IntegerField(null=True, blank=True)
    word_count = models.IntegerField(null=True, blank=True)
    chunk_count = models.IntegerField(default=0)
    file_size = models.BigIntegerField(help_text="File size in bytes")

    # Extracted metadata
    author = models.CharField(max_length=255, blank=True, default="")
    language = models.CharField(max_length=10, default="en")
    description = models.TextField(blank=True, default="")
    source_url = models.URLField(blank=True, default="")
    creation_date = models.DateTimeField(null=True, blank=True)
    modification_date = models.DateTimeField(null=True, blank=True)
    extra_metadata = models.JSONField(default=dict, blank=True)

    # Timestamps
    uploaded_at = models.DateTimeField(auto_now_add=True)
    processed_at = models.DateTimeField(null=True, blank=True)

    # Error tracking
    error_message = models.TextField(blank=True, default="")

    class Meta:
        ordering = ["-uploaded_at"]
        indexes = [
            models.Index(fields=["status"]),
            models.Index(fields=["source_type"]),
        ]

    def __str__(self):
        return self.title

    @staticmethod
    def compute_file_hash(file_obj):
        """Compute SHA-256 hash of a file."""
        sha256 = hashlib.sha256()
        file_obj.seek(0)
        for chunk in iter(lambda: file_obj.read(8192), b""):
            sha256.update(chunk)
        file_obj.seek(0)
        return sha256.hexdigest()


class DocumentChunk(models.Model):
    """A semantic chunk extracted from a Document."""

    document = models.ForeignKey(
        Document, on_delete=models.CASCADE, related_name="chunks"
    )
    chunk_index = models.IntegerField()
    content = models.TextField()
    token_count = models.IntegerField(default=0)
    char_count = models.IntegerField(default=0)

    # Positional info
    start_page = models.IntegerField(null=True, blank=True)
    end_page = models.IntegerField(null=True, blank=True)
    section_heading = models.CharField(max_length=500, blank=True, default="")

    # Rich metadata as JSON
    metadata = models.JSONField(default=dict, blank=True)

    # Embedding stored as binary blob (for later retrieval use)
    embedding = models.BinaryField(null=True, blank=True)

    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["document", "chunk_index"]
        unique_together = ["document", "chunk_index"]
        indexes = [
            models.Index(fields=["document", "chunk_index"]),
        ]

    def __str__(self):
        return f"{self.document.title} — Chunk {self.chunk_index}"


class ProcessingLog(models.Model):
    """Tracks each stage of the ingestion pipeline for audit/debug."""

    STAGES = [
        ("upload", "Upload"),
        ("parsing", "Parsing"),
        ("cleaning", "Cleaning"),
        ("chunking", "Chunking"),
        ("metadata", "Metadata Extraction"),
        ("embedding", "Embedding Generation"),
    ]

    STATUS_CHOICES = [
        ("started", "Started"),
        ("completed", "Completed"),
        ("failed", "Failed"),
    ]

    document = models.ForeignKey(
        Document, on_delete=models.CASCADE, related_name="processing_logs"
    )
    stage = models.CharField(max_length=20, choices=STAGES)
    status = models.CharField(max_length=20, choices=STATUS_CHOICES)
    message = models.TextField(blank=True, default="")
    items_processed = models.IntegerField(default=0)
    duration_seconds = models.FloatField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["created_at"]

    def __str__(self):
        return f"{self.document.title} — {self.stage} — {self.status}"
