from django.contrib import admin
from .models import Document, DocumentChunk, ProcessingLog


@admin.register(Document)
class DocumentAdmin(admin.ModelAdmin):
    list_display = ["title", "source_type", "status", "file_size", "chunk_count", "uploaded_at"]
    list_filter = ["status", "source_type"]
    search_fields = ["title", "author"]
    readonly_fields = ["file_hash", "uploaded_at", "processed_at"]


@admin.register(DocumentChunk)
class DocumentChunkAdmin(admin.ModelAdmin):
    list_display = ["document", "chunk_index", "token_count", "start_page", "end_page"]
    list_filter = ["document"]
    search_fields = ["content"]


@admin.register(ProcessingLog)
class ProcessingLogAdmin(admin.ModelAdmin):
    list_display = ["document", "stage", "status", "duration_seconds", "created_at"]
    list_filter = ["stage", "status"]
