from django.urls import path
from . import views

app_name = "retrieval"

urlpatterns = [
    path("api/rag/query/", views.rag_query_view, name="rag_query"),
    path("api/rag/query/stream/", views.rag_query_stream_view, name="rag_query_stream"),
    path("api/rag/index/status/", views.index_status_view, name="index_status"),
]
