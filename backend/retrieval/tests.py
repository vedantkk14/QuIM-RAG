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

    @patch("groq.Groq")
    def test_call_groq_success(self, mock_groq_class):
        mock_completion = MagicMock()
        mock_completion.choices = [
            MagicMock(message=MagicMock(content="Groq answer [Source 1]"))
        ]
        mock_client = MagicMock()
        mock_client.chat.completions.create.return_value = mock_completion
        mock_groq_class.return_value = mock_client

        with patch.dict("os.environ", {"GROQ_API_KEY": "gsk_test_key", "LLM_PROVIDER": "groq", "LLM_MODEL": "llama-3.3-70b-versatile"}):
            client = LLMClient()
            ans = client.generate("What is X?", "CONTEXT: [Source 1] Content")
            self.assertIn("Groq answer", ans)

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

    def test_empty_query_stream_validation(self):
        response = self.client.post(
            reverse("retrieval:rag_query_stream"),
            data='{"query": ""}',
            content_type="application/json",
        )
        self.assertEqual(response.status_code, 400)


# ═══════════════════════════════════════════════════════════════════
# Phase 3 — Hypothetical Question Generation Tests
# ═══════════════════════════════════════════════════════════════════

import json
from retrieval.question_validator import validate_questions
from retrieval.question_generator import QuestionGenerator
from retrieval.question_service import QuestionService
from retrieval.models import HypotheticalQuestion


class QuestionValidatorTest(TestCase):
    """Tests for the deterministic question validation pipeline."""

    def test_valid_questions_accepted(self):
        questions = [
            "What is a primary key?",
            "Why are databases useful?",
        ]
        accepted, rejected = validate_questions(questions)
        self.assertEqual(len(accepted), 2)
        self.assertEqual(len(rejected), 0)

    def test_empty_questions_rejected(self):
        questions = ["", "   ", "What is X?"]
        accepted, rejected = validate_questions(questions)
        self.assertEqual(len(accepted), 1)
        self.assertEqual(len(rejected), 2)
        self.assertTrue(all(r["reason"] == "empty" for r in rejected))

    def test_short_questions_rejected(self):
        questions = ["Why?", "What is a primary key?"]
        accepted, rejected = validate_questions(questions)
        self.assertEqual(len(accepted), 1)
        self.assertEqual(accepted[0], "What is a primary key?")
        self.assertEqual(rejected[0]["reason"], "too_short (<10 chars)")

    def test_long_questions_rejected(self):
        long_q = "What is " + "x" * 500 + "?"
        questions = [long_q, "What is a primary key?"]
        accepted, rejected = validate_questions(questions)
        self.assertEqual(len(accepted), 1)
        self.assertIn("too_long", rejected[0]["reason"])

    def test_no_question_mark_rejected(self):
        questions = [
            "This is a statement about databases",
            "What is a primary key?",
        ]
        accepted, rejected = validate_questions(questions)
        self.assertEqual(len(accepted), 1)
        self.assertEqual(rejected[0]["reason"], "no_question_mark")

    def test_duplicate_questions_rejected(self):
        questions = [
            "What is a primary key?",
            "what is a primary key?",  # case-insensitive duplicate
            "Why are databases useful?",
        ]
        accepted, rejected = validate_questions(questions)
        self.assertEqual(len(accepted), 2)
        self.assertEqual(len(rejected), 1)
        self.assertEqual(rejected[0]["reason"], "duplicate")

    def test_max_count_cap(self):
        questions = [f"Question number {i}?" for i in range(15)]
        accepted, rejected = validate_questions(questions)
        self.assertEqual(len(accepted), 10)
        self.assertTrue(
            any(r["reason"].startswith("exceeded_max") for r in rejected)
        )

    def test_whitespace_normalized(self):
        questions = ["What   is  a   primary   key?"]
        accepted, rejected = validate_questions(questions)
        self.assertEqual(accepted[0], "What is a primary key?")


class QuestionGeneratorTest(TestCase):
    """Tests for LLM-based question generation with mocked responses."""

    def setUp(self):
        self.doc = Document.objects.create(
            title="Test Doc",
            file_hash="qgen_hash1",
            file_size=1024,
            status="processed",
            source_type="pdf",
        )
        self.chunk = DocumentChunk.objects.create(
            document=self.doc,
            chunk_index=0,
            content="A primary key uniquely identifies each record in a relational database. "
                    "It ensures that no two rows have the same identifier.",
            token_count=25,
            char_count=120,
            start_page=1,
            end_page=1,
        )
        self.generator = QuestionGenerator()

    def test_valid_json_response(self):
        valid_json = json.dumps({
            "questions": [
                "What is a primary key?",
                "Why is a primary key important?",
                "How does a primary key identify records?",
            ]
        })
        questions = self.generator._parse_llm_response(valid_json)
        self.assertEqual(len(questions), 3)
        self.assertIn("What is a primary key?", questions)

    def test_json_in_code_block(self):
        response = '```json\n{"questions": ["What is X?", "How does Y work?"]}\n```'
        questions = self.generator._parse_llm_response(response)
        self.assertEqual(len(questions), 2)

    def test_malformed_json_with_numbered_list_fallback(self):
        response = (
            "Here are some questions:\n"
            "1. What is a primary key?\n"
            "2. Why are databases useful?\n"
            "3. How does indexing work?\n"
        )
        questions = self.generator._parse_llm_response(response)
        self.assertEqual(len(questions), 3)

    def test_empty_response_raises(self):
        with self.assertRaises(ValueError):
            self.generator._parse_llm_response("")

    def test_completely_unparseable_response_raises(self):
        with self.assertRaises(ValueError):
            self.generator._parse_llm_response("This has no questions at all.")

    def test_fewer_than_min_raises(self):
        valid_json = json.dumps({"questions": ["What is X?"]})
        # _parse_llm_response returns 1 question, but generate_for_chunk
        # enforces min_questions >= 2
        with patch.object(self.generator, "_call_llm", return_value=valid_json):
            with self.assertRaises(ValueError) as ctx:
                self.generator.generate_for_chunk(self.chunk)
            self.assertIn("minimum", str(ctx.exception))

    def test_more_than_max_still_returned(self):
        """Parser returns all questions; validator caps at max."""
        qs = [f"Question {i}?" for i in range(15)]
        valid_json = json.dumps({"questions": qs})
        questions = self.generator._parse_llm_response(valid_json)
        self.assertEqual(len(questions), 15)  # Parser doesn't cap
        # Validator caps
        accepted, _ = validate_questions(questions)
        self.assertEqual(len(accepted), 10)


class QuestionPersistenceTest(TestCase):
    """Tests for question persistence and idempotency."""

    def setUp(self):
        self.doc = Document.objects.create(
            title="Persist Doc",
            file_hash="persist_hash1",
            file_size=2048,
            status="processed",
            source_type="pdf",
        )
        self.chunk = DocumentChunk.objects.create(
            document=self.doc,
            chunk_index=0,
            content="Machine learning models learn patterns from data to make predictions. "
                    "They require training data and evaluation metrics to measure performance.",
            token_count=22,
            char_count=130,
            start_page=1,
            end_page=1,
        )

    def _mock_generate(self, chunk):
        return [
            "What is machine learning?",
            "How do ML models make predictions?",
            "What is required to train a model?",
        ]

    @patch.object(QuestionGenerator, "generate_for_chunk")
    def test_questions_stored_with_correct_fk(self, mock_gen):
        mock_gen.side_effect = self._mock_generate
        service = QuestionService()
        service.process_chunk(self.chunk)

        qs = HypotheticalQuestion.objects.filter(chunk=self.chunk, validation_status="accepted")
        self.assertEqual(qs.count(), 3)
        for q in qs:
            self.assertEqual(q.chunk_id, self.chunk.id)
            self.assertEqual(q.document.id, self.doc.id)

    @patch.object(QuestionGenerator, "generate_for_chunk")
    def test_idempotency_no_duplicates(self, mock_gen):
        mock_gen.side_effect = self._mock_generate
        service = QuestionService()

        # Run twice without force
        service.process_chunk(self.chunk)
        result = service.process_chunk(self.chunk)

        self.assertTrue(result["skipped"])
        # Should still only have 3 questions
        count = HypotheticalQuestion.objects.filter(
            chunk=self.chunk, validation_status="accepted"
        ).count()
        self.assertEqual(count, 3)

    @patch.object(QuestionGenerator, "generate_for_chunk")
    def test_force_regeneration(self, mock_gen):
        mock_gen.side_effect = self._mock_generate
        service = QuestionService()

        # First run
        service.process_chunk(self.chunk)
        self.assertEqual(
            HypotheticalQuestion.objects.filter(chunk=self.chunk).count(), 3
        )

        # Force regeneration
        service.process_chunk(self.chunk, force=True)
        # Old ones deleted, new ones created
        self.assertEqual(
            HypotheticalQuestion.objects.filter(
                chunk=self.chunk, validation_status="accepted"
            ).count(),
            3,
        )


class QuestionServiceIntegrationTest(TestCase):
    """End-to-end integration test: chunk → generate → validate → DB."""

    def setUp(self):
        self.doc = Document.objects.create(
            title="Integration Doc",
            file_hash="integ_hash1",
            file_size=4096,
            status="processed",
            source_type="pdf",
        )
        self.chunk1 = DocumentChunk.objects.create(
            document=self.doc,
            chunk_index=0,
            content="Neural networks are computational models inspired by biological neurons. "
                    "They consist of layers of interconnected nodes that process information.",
            token_count=25,
            char_count=140,
            start_page=1,
            end_page=1,
        )
        self.chunk2 = DocumentChunk.objects.create(
            document=self.doc,
            chunk_index=1,
            content="Gradient descent is an optimization algorithm used to minimize the loss function. "
                    "It iteratively adjusts model parameters in the direction of steepest descent.",
            token_count=27,
            char_count=150,
            start_page=2,
            end_page=2,
        )

    @patch.object(QuestionGenerator, "generate_for_chunk")
    def test_full_pipeline(self, mock_gen):
        def mock_generate(chunk):
            if chunk.chunk_index == 0:
                return [
                    "What are neural networks?",
                    "How are neural networks structured?",
                    "What inspires neural network design?",
                ]
            else:
                return [
                    "What is gradient descent?",
                    "How does gradient descent optimize models?",
                ]

        mock_gen.side_effect = mock_generate

        service = QuestionService()
        stats = service.process_all_chunks()

        self.assertEqual(stats["chunks_processed"], 2)
        self.assertEqual(stats["questions_accepted"], 5)
        self.assertEqual(stats["chunks_failed"], 0)

        # Verify DB state
        total = HypotheticalQuestion.objects.filter(
            validation_status="accepted"
        ).count()
        self.assertEqual(total, 5)

    @patch.object(QuestionGenerator, "generate_for_chunk")
    def test_per_chunk_error_isolation(self, mock_gen):
        """One chunk fails, the other still gets processed."""
        def mock_generate(chunk):
            if chunk.chunk_index == 0:
                raise RuntimeError("LLM API error")
            return [
                "What is gradient descent?",
                "How does gradient descent work?",
            ]

        mock_gen.side_effect = mock_generate

        service = QuestionService()
        stats = service.process_all_chunks()

        self.assertEqual(stats["chunks_processed"], 1)
        self.assertEqual(stats["chunks_failed"], 1)
        self.assertEqual(stats["questions_accepted"], 2)
        self.assertIn(self.chunk1.id, stats["failed_chunk_ids"])

