"""
Question Generator — LLM-based hypothetical question generation for chunks.

Reuses the existing Phase-2 LLMClient with a dedicated prompt for
generating structured JSON question output.
"""

import json
import logging
import re

from django.conf import settings

from documents.models import DocumentChunk
from .llm_client import LLMClient

logger = logging.getLogger(__name__)


# ── Dedicated Prompt ──────────────────────────────────────────────

QUESTION_GEN_SYSTEM_PROMPT = """You are a question generation assistant.

Your task is to generate hypothetical questions that can be answered COMPLETELY and DIRECTLY from the provided text chunk. Do not use outside knowledge.

STRICT RULES:
1. Generate between 2 and 10 high-quality questions.
2. Each question must be answerable using ONLY the information in the chunk.
3. Questions must represent different ways a user might naturally ask about the information.
4. Avoid duplicate, trivial, vague, or unrelated questions.
5. Do NOT generate questions that require information absent from the chunk.
6. Every question MUST end with a question mark (?).
7. Return your answer as valid JSON with a single key "questions" containing an array of strings.

Example output:
{"questions": ["What is a primary key?", "Why is a primary key used in a database?"]}"""


# ── Question Generator ────────────────────────────────────────────

class QuestionGenerator:
    """
    Generates hypothetical questions from document chunks using the LLM.

    Reuses the existing LLMClient from Phase 2.
    """

    def __init__(self):
        self.llm_client = LLMClient()
        self.min_questions = getattr(settings, "QUESTION_GEN_MIN", 2)
        self.max_questions = getattr(settings, "QUESTION_GEN_MAX", 10)

    def generate_for_chunk(self, chunk: DocumentChunk) -> list[str]:
        """
        Generate hypothetical questions for a single chunk.

        Args:
            chunk: A DocumentChunk instance with content.

        Returns:
            List of raw question strings (not yet validated).

        Raises:
            RuntimeError: If LLM call fails entirely.
            ValueError: If LLM response cannot be parsed into questions.
        """
        prompt = self._build_prompt(chunk)
        raw_response = self._call_llm(prompt)
        questions = self._parse_llm_response(raw_response)

        if len(questions) < self.min_questions:
            raise ValueError(
                f"LLM returned {len(questions)} questions "
                f"(minimum {self.min_questions} required)"
            )

        return questions

    def _build_prompt(self, chunk: DocumentChunk) -> str:
        """Build the user prompt with chunk context."""
        doc_title = chunk.document.title if chunk.document else "Unknown"
        section = chunk.section_heading or "N/A"
        page_info = ""
        if chunk.start_page:
            page_info = f"Page: {chunk.start_page}"
            if chunk.end_page and chunk.end_page != chunk.start_page:
                page_info += f"–{chunk.end_page}"

        return (
            f"Generate hypothetical questions for the following text chunk.\n\n"
            f"Document: {doc_title}\n"
            f"Section: {section}\n"
            f"{page_info}\n"
            f"Token count: {chunk.token_count}\n\n"
            f"--- CHUNK START ---\n"
            f"{chunk.content}\n"
            f"--- CHUNK END ---\n\n"
            f"Return a JSON object with a 'questions' array containing "
            f"{self.min_questions}–{self.max_questions} hypothetical questions."
        )

    def _call_llm(self, user_prompt: str) -> str:
        """
        Call the LLM using the existing LLMClient infrastructure.

        Temporarily overrides the system prompt for question generation.
        """
        # Use the LLMClient's underlying provider-specific method directly
        # by constructing a custom generate call
        provider = self.llm_client.provider
        model = self.llm_client.model_name

        logger.debug(f"Calling {provider}/{model} for question generation...")

        if provider == "groq":
            return self._call_groq_raw(user_prompt)
        elif provider == "ollama":
            return self._call_ollama_raw(user_prompt)
        elif provider == "gemini":
            return self._call_gemini_raw(user_prompt)
        else:
            raise ValueError(f"Unsupported LLM provider: {provider}")

    def _call_groq_raw(self, user_prompt: str) -> str:
        """Call Groq with question generation system prompt."""
        import os
        from groq import Groq

        api_key = os.environ.get("GROQ_API_KEY", "")
        if not api_key or api_key == "your_groq_api_key_here":
            raise RuntimeError("GROQ_API_KEY not set or invalid.")

        client = Groq(api_key=api_key)
        completion = client.chat.completions.create(
            messages=[
                {"role": "system", "content": QUESTION_GEN_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            model=self.llm_client.model_name,
            temperature=0.5,
            max_tokens=1000,
            response_format={"type": "json_object"},
        )
        return completion.choices[0].message.content.strip()

    def _call_ollama_raw(self, user_prompt: str) -> str:
        """Call Ollama with question generation system prompt."""
        import requests

        url = f"{self.llm_client.ollama_base_url.rstrip('/')}/api/chat"
        payload = {
            "model": self.llm_client.model_name,
            "messages": [
                {"role": "system", "content": QUESTION_GEN_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.5},
        }
        response = requests.post(url, json=payload, timeout=120)
        response.raise_for_status()
        data = response.json()
        return data.get("message", {}).get("content", "").strip()

    def _call_gemini_raw(self, user_prompt: str) -> str:
        """Call Gemini with question generation system prompt."""
        import os
        from google import genai

        api_key = os.environ.get("GEMINI_API_KEY", "")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY not set.")

        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=self.llm_client.model_name,
            contents=user_prompt,
            config=genai.types.GenerateContentConfig(
                system_instruction=QUESTION_GEN_SYSTEM_PROMPT,
                temperature=0.5,
                max_output_tokens=1000,
                response_mime_type="application/json",
            ),
        )
        return response.text

    def _parse_llm_response(self, raw: str) -> list[str]:
        """
        Parse LLM response into a list of question strings.

        Handles:
            - Valid JSON with "questions" key
            - JSON embedded in markdown code blocks
            - Fallback: numbered list parsing
        """
        if not raw or not raw.strip():
            raise ValueError("LLM returned empty response")

        text = raw.strip()

        # ── Try direct JSON parse ─────────────────────────────
        try:
            data = json.loads(text)
            if isinstance(data, dict) and "questions" in data:
                qs = data["questions"]
                if isinstance(qs, list):
                    return [str(q).strip() for q in qs if q]
        except json.JSONDecodeError:
            pass

        # ── Try extracting JSON from markdown code block ──────
        json_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
        if json_match:
            try:
                data = json.loads(json_match.group(1))
                if isinstance(data, dict) and "questions" in data:
                    qs = data["questions"]
                    if isinstance(qs, list):
                        return [str(q).strip() for q in qs if q]
            except json.JSONDecodeError:
                pass

        # ── Try extracting JSON object anywhere in text ───────
        json_obj_match = re.search(r"\{[^{}]*\"questions\"\s*:\s*\[.*?\]\s*\}", text, re.DOTALL)
        if json_obj_match:
            try:
                data = json.loads(json_obj_match.group(0))
                if isinstance(data, dict) and "questions" in data:
                    qs = data["questions"]
                    if isinstance(qs, list):
                        return [str(q).strip() for q in qs if q]
            except json.JSONDecodeError:
                pass

        # ── Fallback: numbered list parsing ───────────────────
        lines = text.split("\n")
        questions = []
        for line in lines:
            # Match lines like "1. What is X?" or "- What is X?"
            match = re.match(r"^\s*(?:\d+[\.\)]\s*|-\s*)(.*\?)\s*$", line)
            if match:
                q = match.group(1).strip()
                if q:
                    questions.append(q)

        if questions:
            return questions

        raise ValueError(
            f"Could not parse LLM response into questions. "
            f"Raw response: {text[:200]}..."
        )
