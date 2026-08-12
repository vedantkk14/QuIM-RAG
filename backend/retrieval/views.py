"""
Retrieval API views.

Endpoints:
    POST /api/rag/query/         — Ask a question, get a RAG-grounded answer
    GET  /api/rag/index/status/  — Check FAISS index status
"""

import json
import traceback

from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_http_methods


@csrf_exempt
@require_http_methods(["POST"])
def rag_query_view(request):
    """
    Handle a RAG query.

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
