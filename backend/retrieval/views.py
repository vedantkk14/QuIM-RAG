"""
Retrieval API views.

Endpoints:
    POST /api/rag/query/         — Ask a question, get a RAG-grounded answer (sync)
    POST /api/rag/query/stream/  — Ask a question, get a streaming RAG answer (SSE)
    GET  /api/rag/index/status/  — Check FAISS index status
"""

import json
import traceback

from django.http import JsonResponse, StreamingHttpResponse
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_http_methods


@csrf_exempt
@require_http_methods(["POST"])
def rag_query_view(request):
    """
    Handle a RAG query synchronously.

    Expects JSON body: {"query": "...", "top_k": 5}
    Returns: {"answer": "...", "sources": [...], "retrieved_chunks": [...]}
    """
    try:
        body = json.loads(request.body)
    except (json.JSONDecodeError, ValueError):
        return JsonResponse(
            {"error": "Invalid JSON body."}, status=400
        )

    query = body.get("query", "").strip()
    if not query:
        return JsonResponse(
            {"error": "The 'query' field is required and cannot be empty."},
            status=400,
        )

    top_k = body.get("top_k", None)
    if top_k is not None:
        try:
            top_k = int(top_k)
        except (ValueError, TypeError):
            top_k = None

    try:
        from .rag_service import RAGService

        service = RAGService()
        result = service.query(query, top_k=top_k)
        return JsonResponse(result)

    except FileNotFoundError as e:
        return JsonResponse(
            {
                "error": str(e),
                "hint": "Run: python manage.py build_vector_index",
            },
            status=503,
        )

    except Exception as e:
        return JsonResponse(
            {
                "error": f"RAG query failed: {str(e)}",
                "detail": traceback.format_exc(),
            },
            status=500,
        )


@csrf_exempt
@require_http_methods(["POST"])
def rag_query_stream_view(request):
    """
    Handle a RAG query with Server-Sent Events (SSE) streaming.

    Expects JSON body: {"query": "...", "top_k": 5}
    Returns: StreamingHttpResponse with text/event-stream content.
    """
    try:
        body = json.loads(request.body)
    except (json.JSONDecodeError, ValueError):
        return JsonResponse({"error": "Invalid JSON body."}, status=400)

    query = body.get("query", "").strip()
    if not query:
        return JsonResponse(
            {"error": "The 'query' field is required and cannot be empty."},
            status=400,
        )

    top_k = body.get("top_k", None)
    if top_k is not None:
        try:
            top_k = int(top_k)
        except (ValueError, TypeError):
            top_k = None

    from .rag_service import RAGService

    def event_stream():
        try:
            service = RAGService()
            for event in service.query_stream(query, top_k=top_k):
                yield f"data: {json.dumps(event)}\n\n"
        except FileNotFoundError as e:
            err_evt = {
                "type": "error",
                "error": str(e),
                "hint": "Run: python manage.py build_vector_index",
            }
            yield f"data: {json.dumps(err_evt)}\n\n"
        except Exception as e:
            err_evt = {"type": "error", "error": f"Streaming error: {str(e)}"}
            yield f"data: {json.dumps(err_evt)}\n\n"

    response = StreamingHttpResponse(
        event_stream(), content_type="text/event-stream"
    )
    response["Cache-Control"] = "no-cache"
    response["X-Accel-Buffering"] = "no"
    return response


@require_http_methods(["GET"])
def index_status_view(request):
    """Return the current FAISS index status."""
    try:
        from .vector_index import VectorIndex

        vi = VectorIndex()
        status = vi.get_status()
        return JsonResponse(status)

    except Exception as e:
        return JsonResponse(
            {"error": f"Could not check index status: {str(e)}"},
            status=500,
        )
