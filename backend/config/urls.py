"""
URL configuration for the QuIM-RAG project.
"""

from django.contrib import admin
from django.urls import path, include
from django.conf import settings
from django.conf.urls.static import static

from documents.views import dashboard_view, documents_view, chat_view

urlpatterns = [
    path("admin/", admin.site.urls),

    # Frontend pages
    path("", dashboard_view, name="dashboard"),
    path("documents/", documents_view, name="documents"),
    path("chat/", chat_view, name="chat"),

    # API
    path("", include("documents.urls")),
    path("", include("retrieval.urls")),
]

# Serve media files in development
if settings.DEBUG:
    urlpatterns += static(settings.MEDIA_URL, document_root=settings.MEDIA_ROOT)
