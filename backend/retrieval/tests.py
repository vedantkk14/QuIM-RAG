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

        qs = HypotheticalQuestion.objects.filter(chunk=self.chunk)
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
            chunk=self.chunk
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
            HypotheticalQuestion.objects.filter(chunk=self.chunk).count(),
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
        self.assertEqual(stats["questions_created"], 5)
        self.assertEqual(stats["chunks_failed"], 0)

        # Verify DB state
        total = HypotheticalQuestion.objects.count()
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
        self.assertEqual(stats["questions_created"], 2)
        self.assertIn(self.chunk1.id, stats["failed_chunk_ids"])


class IncrementalQuestionGenerationTest(TestCase):
    """Tests for incremental, chunk-level idempotent question generation."""

    def setUp(self):
        self.doc = Document.objects.create(
            title="Incremental Test Doc",
            file_hash="inc_doc_hash_1",
            file_size=3000,
            status="processed",
            source_type="pdf",
        )
        self.chunk1 = DocumentChunk.objects.create(
            document=self.doc,
            chunk_index=0,
            content="First chunk content discussing database indexing and B-trees in depth.",
            token_count=20,
            char_count=100,
        )
        self.chunk2 = DocumentChunk.objects.create(
            document=self.doc,
            chunk_index=1,
            content="Second chunk content discussing query optimization and hash joins.",
            token_count=20,
            char_count=100,
        )
        self.chunk3 = DocumentChunk.objects.create(
            document=self.doc,
            chunk_index=2,
            content="Third chunk content discussing ACID transactions and WAL logging.",
            token_count=20,
            char_count=100,
        )

    @patch.object(QuestionGenerator, "generate_for_chunk")
    def test_mixed_processed_unprocessed_chunks(self, mock_gen):
        # Chunk 1 already has questions
        HypotheticalQuestion.objects.create(
            chunk=self.chunk1,
            question="What is a B-tree index?",
            generation_model="test-model",
            validation_status="VALID",
        )

        mock_gen.return_value = [
            "What is a hash join?",
            "How does query optimization work?",
        ]

        service = QuestionService()
        stats = service.process_all_chunks()

        self.assertEqual(stats["chunks_total"], 3)
        self.assertEqual(stats["chunks_already_processed"], 1)
        self.assertEqual(stats["chunks_new"], 2)
        self.assertEqual(stats["chunks_processed"], 2)

        # Ensure chunk 1 was never passed to LLM
        called_chunks = [call[0][0].id for call in mock_gen.call_args_list]
        self.assertNotIn(self.chunk1.id, called_chunks)
        self.assertIn(self.chunk2.id, called_chunks)
        self.assertIn(self.chunk3.id, called_chunks)

    @patch.object(QuestionGenerator, "generate_for_chunk")
    def test_second_execution_creates_zero_duplicates(self, mock_gen):
        mock_gen.return_value = [
            "Sample question one?",
            "Sample question two?",
        ]

        service = QuestionService()

        # First run: generates for all 3 chunks
        stats1 = service.process_all_chunks()
        self.assertEqual(stats1["chunks_processed"], 3)
        self.assertEqual(stats1["questions_created"], 6)

        initial_count = HypotheticalQuestion.objects.count()
        self.assertEqual(initial_count, 6)

        # Reset mock call count
        mock_gen.reset_mock()

        # Second run: must do 0 calls and create 0 questions
        stats2 = service.process_all_chunks()
        self.assertEqual(stats2["chunks_already_processed"], 3)
        self.assertEqual(stats2["chunks_new"], 0)
        self.assertEqual(stats2["chunks_processed"], 0)
        self.assertEqual(stats2["questions_created"], 0)
        mock_gen.assert_not_called()

        # Count in DB remains exactly 6
        self.assertEqual(HypotheticalQuestion.objects.count(), initial_count)

    @patch.object(QuestionGenerator, "generate_for_chunk")
    def test_command_output_formatting(self, mock_gen):
        mock_gen.return_value = [
            "What is indexing?",
            "How do B-trees work?",
        ]

        out = StringIO()
        call_command("generate_questions", stdout=out)
        output = out.getvalue()

        self.assertIn("Total chunks: 3", output)
        self.assertIn("Already processed: 0", output)
        self.assertIn("New chunks: 3", output)
        self.assertIn("Generated: 3", output)

        # Re-run: alias command generate_question
        out2 = StringIO()
        call_command("generate_question", stdout=out2)
        output2 = out2.getvalue()

        self.assertIn("Already processed: 3", output2)
        self.assertIn("New chunks: 0", output2)
        self.assertIn("No new chunks require question generation", output2)


# ═══════════════════════════════════════════════════════════════════
# Phase 4 — Basic Hypothetical Question Validation Tests
# ═══════════════════════════════════════════════════════════════════

from io import StringIO
from django.core.management import call_command
from retrieval.question_validator import QuestionValidator


class Phase4QuestionValidationTests(TestCase):
    """Unit and integration tests for Phase 4 Basic Question Validation."""

    def setUp(self):
        self.validator = QuestionValidator()
        self.doc = Document.objects.create(
            title="Phase 4 Test Doc",
            file_hash="phase4_hash1",
            file_size=2048,
            status="processed",
            source_type="pdf",
        )
        self.chunk = DocumentChunk.objects.create(
            document=self.doc,
            chunk_index=0,
            content="Relational databases use structured query language to manage data efficiently. "
                    "Primary keys enforce uniqueness across table records.",
            token_count=20,
            char_count=130,
            start_page=1,
            end_page=1,
        )

    def test_valid_questions_pass(self):
        valid_samples = [
            "What is a primary key?",
            "How does TCP establish a connection?",
            "Why do relational databases use SQL?",
            "Can primary keys enforce uniqueness in records?",
            "Explain how indexing accelerates search queries?",
        ]
        for q in valid_samples:
            res = self.validator.validate(q)
            self.assertTrue(res["is_valid"], f"Failed for valid question: {q}")
            self.assertEqual(res["reason"], "Passed basic validation")

    def test_empty_and_whitespace_rejected(self):
        invalid_samples = ["", "   ", "\n\t", None, 12345]
        for q in invalid_samples:
            res = self.validator.validate(q)
            self.assertFalse(res["is_valid"])
            self.assertEqual(res["reason"], "Empty or invalid question")

    def test_short_and_long_length_rejected(self):
        # Too short (<10 chars)
        res_short = self.validator.validate("Why?")
        self.assertFalse(res_short["is_valid"])
        self.assertIn("Too short", res_short["reason"])

        # Too long (>500 chars)
        long_q = "What is the reason why " + ("long text " * 60) + "?"
        res_long = self.validator.validate(long_q)
        self.assertFalse(res_long["is_valid"])
        self.assertIn("Too long", res_long["reason"])

    def test_duplicate_normalization_in_chunk(self):
        seen: set[str] = set()
        q1 = "What is RAG?"
        q2 = " what is rag? "
        q3 = "WHAT IS RAG?"
        q4 = "What is RAG??"

        # First instance passes
        res1 = self.validator.validate(q1, seen_normalized=seen)
        self.assertTrue(res1["is_valid"])

        # All variations are recognized as duplicates
        for q in [q2, q3, q4]:
            res = self.validator.validate(q, seen_normalized=seen)
            self.assertFalse(res["is_valid"], f"Should have failed as duplicate: {q}")
            self.assertEqual(res["reason"], "Duplicate question in chunk")

    def test_question_starter_without_question_mark_accepted(self):
        # A statement starting with question word or directive passes format check
        q = "Explain the primary difference between TCP and UDP"
        res = self.validator.validate(q)
        self.assertTrue(res["is_valid"])

    def test_invalid_format_rejected(self):
        # Statement without '?' and not starting with a question word
        statement = "The quick brown fox jumps over the lazy dog."
        res = self.validator.validate(statement)
        self.assertFalse(res["is_valid"])
        self.assertIn("Does not follow question format", res["reason"])

    def test_gibberish_and_low_quality_rejected(self):
        gibberish_samples = [
            "???",
            "!@#$%^&*()?",
            "aaaaaaaaaa?",
            "zzzzzzzzzz?",
            "qwrtypsdfghjkl?",  # long word without vowels
        ]
        for g in gibberish_samples:
            res = self.validator.validate(g)
            self.assertFalse(res["is_valid"], f"Should have failed as gibberish: {g}")
            self.assertIn("Low quality", res["reason"])

    def test_database_persistence_and_reason_update(self):
        # Create unvalidated/raw questions in DB
        q_valid = HypotheticalQuestion.objects.create(
            chunk=self.chunk,
            question="What is a primary key?",
            generation_model="test-model",
            validation_status="accepted",
        )
        q_short = HypotheticalQuestion.objects.create(
            chunk=self.chunk,
            question="Short?",
            generation_model="test-model",
            validation_status="accepted",
        )
        q_dup = HypotheticalQuestion.objects.create(
            chunk=self.chunk,
            question=" what is a primary key? ",
            generation_model="test-model",
            validation_status="accepted",
        )

        out = StringIO()
        call_command("validate_questions", force=True, stdout=out)

        q_valid.refresh_from_db()
        q_short.refresh_from_db()
        q_dup.refresh_from_db()

        self.assertEqual(q_valid.validation_status, "VALID")
        self.assertEqual(q_valid.validation_reason, "Passed basic validation")
        self.assertTrue(q_valid.is_valid)

        self.assertEqual(q_short.validation_status, "REJECTED")
        self.assertIn("Too short", q_short.validation_reason)
        self.assertFalse(q_short.is_valid)

        self.assertEqual(q_dup.validation_status, "REJECTED")
        self.assertEqual(q_dup.validation_reason, "Duplicate question in chunk")
        self.assertFalse(q_dup.is_valid)

    def test_validate_questions_management_command_output(self):
        HypotheticalQuestion.objects.create(
            chunk=self.chunk,
            question="How does SQL process relational data?",
            generation_model="test-model",
            validation_status="accepted",
        )
        out = StringIO()
        call_command("validate_questions", stdout=out)
        output = out.getvalue()
        self.assertIn("Question validation complete", output)
        self.assertIn("Questions processed", output)
        self.assertIn("Questions valid", output)

    def test_validate_questions_with_doc_id_filter(self):
        other_doc = Document.objects.create(
            title="Other Doc",
            file_hash="other_doc_hash",
            file_size=1024,
            status="processed",
            source_type="pdf",
        )
        other_chunk = DocumentChunk.objects.create(
            document=other_doc,
            chunk_index=0,
            content="Other content for doc 2.",
            token_count=10,
            char_count=50,
        )
        HypotheticalQuestion.objects.create(
            chunk=self.chunk,
            question="What is a primary key in database tables?",
            generation_model="test-model",
        )
        HypotheticalQuestion.objects.create(
            chunk=other_chunk,
            question="What is other content in document two?",
            generation_model="test-model",
        )

        out = StringIO()
        call_command("validate_questions", doc_id=self.doc.id, stdout=out)
        output = out.getvalue()
        self.assertIn(f"Filtering to document ID: {self.doc.id}", output)
        self.assertIn("Questions processed:                1", output)


