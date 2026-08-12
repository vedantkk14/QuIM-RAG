"""
Unit and Integration Tests for Retrieval App / Phase 2 Baseline RAG Pipeline.
"""

from unittest.mock import patch, MagicMock
from django.test import TestCase, Client
from django.urls import reverse

from documents.models import Document, DocumentChunk
from retrieval.embedding_service import EmbeddingService
from retrieval.context_builder import build_context, RetrievedChunk
from retrieval.llm_client import LLMClient
from retrieval.rag_service import RAGService


class EmbeddingServiceTest(TestCase):
    def test_singleton(self):
        s1 = EmbeddingService()
        s2 = EmbeddingService()
        self.assertIs(s1, s2)

    def test_dimension(self):
        service = EmbeddingService()
        # all-MiniLM-L6-v2 dimension is 384
        self.assertEqual(service.dimension, 384)

    def test_embed_single(self):
        service = EmbeddingService()
        vec = service.embed("Test query sentence")
        self.assertEqual(vec.shape, (384,))


class ContextBuilderTest(TestCase):
    def test_build_context_formatting(self):
        chunks = [
            RetrievedChunk(
                chunk_id=1,
                document_id=10,
                document_title="Sample Doc.pdf",
                chunk_index=0,
                content="This is chunk content for testing context builder.",
                similarity_score=0.88,
                start_page=1,
                end_page=2,
                section_heading="Introduction",
                token_count=10,
            )
        ]
        context, sources = build_context(chunks)

        self.assertIn("[Source 1]", context)
        self.assertIn("Document: Sample Doc.pdf", context)
        self.assertIn("Page 1–2", context)
        self.assertIn("Section: Introduction", context)
        self.assertIn("This is chunk content", context)

        self.assertEqual(len(sources), 1)
        self.assertEqual(sources[0]["label"], "[Source 1]")
        self.assertEqual(sources[0]["similarity_score"], 0.88)


class LLMClientTest(TestCase):
    @patch("google.genai.Client")
    def test_call_gemini_success(self, mock_genai_client):
        mock_response = MagicMock()
        mock_response.text = "This is the generated answer [Source 1]."

        mock_instance = MagicMock()
        mock_instance.models.generate_content.return_value = mock_response
        mock_genai_client.return_value = mock_instance

        with patch.dict("os.environ", {"GEMINI_API_KEY": "test_key", "LLM_PROVIDER": "gemini"}):
            client = LLMClient()
            ans = client.generate("What is X?", "CONTEXT: [Source 1] Content")
            self.assertIn("generated answer", ans)

    @patch("requests.post")
    def test_call_ollama_success(self, mock_post):
        mock_resp = MagicMock()
        mock_resp.json.return_value = {
            "message": {"content": "Ollama answer based on [Source 1]"}
        }
        mock_resp.raise_for_status = MagicMock()
        mock_post.return_value = mock_resp

        with patch.dict("os.environ", {"LLM_PROVIDER": "ollama", "LLM_MODEL": "qwen3:8b"}):
            client = LLMClient()
            ans = client.generate("What is X?", "CONTEXT: [Source 1] Content")
            self.assertIn("Ollama answer", ans)


class RAGQueryAPITest(TestCase):
    def setUp(self):
        self.client = Client()
        # Create processed document and chunks
        self.doc = Document.objects.create(
            title="Test Doc",
            file_hash="hash123",
            file_size=1024,
            status="processed",
            source_type="pdf",
        )
        self.chunk = DocumentChunk.objects.create(
            document=self.doc,
            chunk_index=0,
            content="Django framework enables clean model view design.",
            token_count=8,
            char_count=50,
            start_page=1,
            end_page=1,
        )

    def test_empty_query_validation(self):
        response = self.client.post(
            reverse("retrieval:rag_query"),
            data='{"query": ""}',
            content_type="application/json",
        )
        self.assertEqual(response.status_code, 400)

    def test_invalid_json(self):
        response = self.client.post(
            reverse("retrieval:rag_query"),
            data="invalid json",
            content_type="application/json",
        )
        self.assertEqual(response.status_code, 400)
