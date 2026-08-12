from django.urls import path
from . import views

app_name = "documents"

urlpatterns = [
    # API endpoints
    path("api/documents/", views.document_list_api, name="api_list"),
    path("api/documents/upload/", views.upload_document, name="api_upload"),
    path("api/documents/<int:doc_id>/", views.document_detail_api, name="api_detail"),
    path("api/documents/<int:doc_id>/delete/", views.delete_document, name="api_delete"),
    path("api/documents/<int:doc_id>/reprocess/", views.reprocess_document, name="api_reprocess"),
    path("api/dashboard/stats/", views.dashboard_stats_api, name="api_stats"),
]
