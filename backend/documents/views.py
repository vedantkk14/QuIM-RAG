import json
import traceback

from django.http import JsonResponse
from django.shortcuts import render, get_object_or_404
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_http_methods
from django.utils import timezone
from django.db.models import Count, Sum, Q

from .models import Document, DocumentChunk, ProcessingLog


def dashboard_view(request):
    """Render the dashboard page with stats."""
    total_docs = Document.objects.count()
    processed_docs = Document.objects.filter(status="processed").count()
    failed_docs = Document.objects.filter(status="failed").count()
    processing_docs = Document.objects.filter(status="processing").count()
    total_chunks = DocumentChunk.objects.count()
    total_tokens = DocumentChunk.objects.aggregate(
        total=Sum("token_count")
    )["total"] or 0

    # Source type breakdown
    source_breakdown = (
        Document.objects.values("source_type")
        .annotate(count=Count("id"))
        .order_by("-count")
    )

    # Recent activity (last 20 logs)
    recent_logs = (
        ProcessingLog.objects.select_related("document")
        .order_by("-created_at")[:20]
    )

    context = {
        "total_docs": total_docs,
        "processed_docs": processed_docs,
        "failed_docs": failed_docs,
        "processing_docs": processing_docs,
        "total_chunks": total_chunks,
        "total_tokens": total_tokens,
        "source_breakdown": list(source_breakdown),
        "recent_logs": recent_logs,
    }
    return render(request, "dashboard.html", context)


def documents_view(request):
    """Render the documents management page."""
    documents = Document.objects.all()
    context = {"documents": documents}
    return render(request, "documents.html", context)


def chat_view(request):
    """Render the chat placeholder page."""
    return render(request, "chat.html")


# ── API Endpoints ──────────────────────────────────────────────


@csrf_exempt
@require_http_methods(["POST"])
def upload_document(request):
    """Handle document upload and trigger the ingestion pipeline."""
    if "file" not in request.FILES:
        return JsonResponse({"error": "No file provided"}, status=400)

    uploaded_file = request.FILES["file"]
    file_name = uploaded_file.name
    file_size = uploaded_file.size

    # Determine source type from extension
    ext = file_name.rsplit(".", 1)[-1].lower() if "." in file_name else ""
    source_type_map = {
        "pdf": "pdf",
        "txt": "txt",
        "text": "txt",
        "html": "html",
        "htm": "html",
        "docx": "docx",
        "md": "md",
        "markdown": "md",
    }
    source_type = source_type_map.get(ext, "txt")

    # Compute file hash for dedup
    file_hash = Document.compute_file_hash(uploaded_file)

    # Check for duplicate
    existing = Document.objects.filter(file_hash=file_hash).first()
    if existing:
        return JsonResponse(
            {
                "error": f"Duplicate file. Already uploaded as '{existing.title}'",
                "document_id": existing.id,
            },
            status=409,
        )

    # Create document record
    doc = Document.objects.create(
        title=file_name.rsplit(".", 1)[0] if "." in file_name else file_name,
        file=uploaded_file,
        source_type=source_type,
        file_hash=file_hash,
        file_size=file_size,
        status="uploaded",
    )

    ProcessingLog.objects.create(
        document=doc, stage="upload", status="completed",
        message=f"File uploaded: {file_name} ({file_size} bytes)",
    )

    # Trigger the ingestion pipeline synchronously
    try:
        from ingestion.pipeline import DocumentPipeline

        pipeline = DocumentPipeline()
        pipeline.run(doc.id)
    except Exception as e:
        doc.status = "failed"
        doc.error_message = str(e)
        doc.save()
        ProcessingLog.objects.create(
            document=doc, stage="parsing", status="failed",
            message=f"Pipeline error: {traceback.format_exc()}",
        )

    # Reload to get updated status
    doc.refresh_from_db()

    return JsonResponse({
        "id": doc.id,
        "title": doc.title,
        "status": doc.status,
        "source_type": doc.source_type,
        "file_size": doc.file_size,
        "chunk_count": doc.chunk_count,
        "error_message": doc.error_message,
    }, status=201)


@require_http_methods(["GET"])
def document_list_api(request):
    """Return all documents as JSON."""
    docs = Document.objects.all()
    data = [
        {
            "id": d.id,
            "title": d.title,
            "source_type": d.get_source_type_display(),
            "status": d.status,
            "file_size": d.file_size,
            "page_count": d.page_count,
            "word_count": d.word_count,
            "chunk_count": d.chunk_count,
            "uploaded_at": d.uploaded_at.isoformat(),
            "processed_at": d.processed_at.isoformat() if d.processed_at else None,
            "error_message": d.error_message,
        }
        for d in docs
    ]
    return JsonResponse({"documents": data})


@require_http_methods(["GET"])
def document_detail_api(request, doc_id):
    """Return document details with its chunks and generated hypothetical questions."""
    doc = get_object_or_404(Document, id=doc_id)
    chunks = doc.chunks.prefetch_related("hypothetical_questions").all()

    data = {
        "id": doc.id,
        "title": doc.title,
        "source_type": doc.get_source_type_display(),
        "status": doc.status,
        "file_size": doc.file_size,
        "page_count": doc.page_count,
        "word_count": doc.word_count,
        "chunk_count": doc.chunk_count,
        "author": doc.author,
        "language": doc.language,
        "description": doc.description,
        "uploaded_at": doc.uploaded_at.isoformat(),
        "processed_at": doc.processed_at.isoformat() if doc.processed_at else None,
        "extra_metadata": doc.extra_metadata,
        "chunks": [
            {
                "id": c.id,
                "chunk_index": c.chunk_index,
                "content": c.content,
                "token_count": c.token_count,
                "char_count": c.char_count,
                "start_page": c.start_page,
                "end_page": c.end_page,
                "section_heading": c.section_heading,
                "metadata": c.metadata,
                "hypothetical_questions": [
                    {
                        "id": q.id,
                        "question": q.question,
                        "status": q.validation_status,
                        "validation_reason": q.validation_reason or q.rejection_reason or ("Passed basic validation" if q.is_valid else ""),
                        "rejection_reason": q.rejection_reason,
                        "model": q.generation_model,
                    }
                    for q in c.hypothetical_questions.all()
                ],
            }
            for c in chunks
        ],
    }
    return JsonResponse(data)


@csrf_exempt
@require_http_methods(["DELETE"])
def delete_document(request, doc_id):
    """Delete a document and all its chunks."""
    doc = get_object_or_404(Document, id=doc_id)
    title = doc.title
    # Delete the actual file
    if doc.file:
        doc.file.delete(save=False)
    doc.delete()
    return JsonResponse({"message": f"Document '{title}' deleted"})


@csrf_exempt
@require_http_methods(["POST"])
def reprocess_document(request, doc_id):
    """Re-trigger the ingestion pipeline for a document."""
    doc = get_object_or_404(Document, id=doc_id)

    # Clear old chunks and logs
    doc.chunks.all().delete()
    doc.processing_logs.all().delete()
    doc.status = "uploaded"
    doc.chunk_count = 0
    doc.error_message = ""
    doc.processed_at = None
    doc.save()

    try:
        from ingestion.pipeline import DocumentPipeline

        pipeline = DocumentPipeline()
        pipeline.run(doc.id)
    except Exception as e:
        doc.status = "failed"
        doc.error_message = str(e)
        doc.save()

    doc.refresh_from_db()
    return JsonResponse({
        "id": doc.id,
        "title": doc.title,
        "status": doc.status,
        "chunk_count": doc.chunk_count,
    })


@require_http_methods(["GET"])
def dashboard_stats_api(request):
    """Return dashboard statistics as JSON."""
    total_docs = Document.objects.count()
    processed = Document.objects.filter(status="processed").count()
    failed = Document.objects.filter(status="failed").count()
    processing = Document.objects.filter(status="processing").count()
    total_chunks = DocumentChunk.objects.count()
    total_tokens = DocumentChunk.objects.aggregate(
        total=Sum("token_count")
    )["total"] or 0

    return JsonResponse({
        "total_documents": total_docs,
        "processed": processed,
        "failed": failed,
        "processing": processing,
        "total_chunks": total_chunks,
        "total_tokens": total_tokens,
    })
