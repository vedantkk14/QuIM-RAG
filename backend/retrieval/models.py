"""
Retrieval app models.

Phase 3: HypotheticalQuestion — stores LLM-generated questions mapped to chunks.
Phase 4: Basic Hypothetical Question Validation — validation status & reason tracking.
"""

from django.db import models

from documents.models import DocumentChunk


class HypotheticalQuestion(models.Model):
    """
    A hypothetical question generated from a DocumentChunk.

    Relationship: HypotheticalQuestion → DocumentChunk → Document
    """

    VALIDATION_CHOICES = [
        ("VALID", "Valid"),
        ("REJECTED", "Rejected"),
        ("accepted", "Accepted"),
        ("rejected", "Rejected"),
    ]

    chunk = models.ForeignKey(
        DocumentChunk,
        on_delete=models.CASCADE,
        related_name="hypothetical_questions",
    )
    question = models.TextField()
    generation_model = models.CharField(
        max_length=100,
        help_text="LLM model used to generate this question.",
    )
    validation_status = models.CharField(
        max_length=10,
        choices=VALIDATION_CHOICES,
        default="VALID",
        db_index=True,
    )
    validation_reason = models.CharField(
        max_length=255,
        blank=True,
        default="",
        help_text="Reason for validation result (passed or rejected).",
    )
    rejection_reason = models.CharField(
        max_length=255,
        blank=True,
        default="",
        help_text="Reason for rejection, if validation_status is 'rejected' or 'REJECTED'.",
    )
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["chunk", "id"]
        indexes = [
            models.Index(fields=["chunk"]),
            models.Index(fields=["validation_status"]),
            models.Index(fields=["generation_model"]),
        ]

    def __str__(self):
        preview = self.question[:80] + ("..." if len(self.question) > 80 else "")
        return f"[{self.validation_status}] {preview}"

    @property
    def document(self):
        """Convenience accessor for the parent document."""
        return self.chunk.document

    @property
    def is_valid(self) -> bool:
        """Return True if question passed validation."""
        return self.validation_status in ("VALID", "accepted")
