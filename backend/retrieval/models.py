"""
Retrieval app models.

Phase 3: HypotheticalQuestion — stores LLM-generated questions mapped to chunks.
"""

from django.db import models

from documents.models import DocumentChunk


class HypotheticalQuestion(models.Model):
    """
    A hypothetical question generated from a DocumentChunk.

    Relationship: HypotheticalQuestion → DocumentChunk → Document
    """

    VALIDATION_CHOICES = [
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
        default="accepted",
        db_index=True,
    )
    rejection_reason = models.CharField(
        max_length=255,
        blank=True,
        default="",
        help_text="Reason for rejection, if validation_status is 'rejected'.",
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
