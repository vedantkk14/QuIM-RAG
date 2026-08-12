from django.contrib import admin
from .models import HypotheticalQuestion


@admin.register(HypotheticalQuestion)
class HypotheticalQuestionAdmin(admin.ModelAdmin):
    list_display = [
        "id",
        "chunk",
        "question_preview",
        "generation_model",
        "validation_status",
        "rejection_reason",
        "created_at",
    ]
    list_filter = ["validation_status", "generation_model"]
    search_fields = ["question"]
    raw_id_fields = ["chunk"]
    readonly_fields = ["created_at"]

    def question_preview(self, obj):
        return obj.question[:100] + ("..." if len(obj.question) > 100 else "")
    question_preview.short_description = "Question"
