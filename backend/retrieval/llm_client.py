"""
LLM Client — Pluggable interface for language model generation.

Supports Google Gemini and local Ollama models (e.g. qwen3:8b).
Designed to be easily swapped for OpenAI, Groq, or other providers.
"""

import logging
import os

from django.conf import settings

logger = logging.getLogger(__name__)


# ── System Prompt ──────────────────────────────────────────────────

SYSTEM_PROMPT = """You are an expert research assistant for the QuIM-RAG platform.

STRICT RULES:
1. Answer ONLY using the provided context. Do not use outside knowledge.
2. If the context does not contain enough information to answer, say: "The provided documents do not contain sufficient information to answer this question."
3. When referencing information, cite the source using the format [Source N] where N is the source number.
4. Be precise, factual, and concise.
5. If multiple sources support a claim, cite all of them.
6. Never fabricate or invent information not present in the context."""


# ── LLM Client Interface ──────────────────────────────────────────

class LLMClient:
    """
    Wrapper for LLM API calls.

    Supported Providers:
        - ollama (local Ollama server, default model qwen3:8b)
        - gemini (Google Gemini API)
    """

    def __init__(self):
        self.provider = os.environ.get(
            "LLM_PROVIDER", getattr(settings, "LLM_PROVIDER", "ollama")
        )
        self.model_name = os.environ.get(
            "LLM_MODEL", getattr(settings, "LLM_MODEL", "qwen3:8b")
        )
        self.ollama_base_url = os.environ.get(
            "OLLAMA_BASE_URL",
            getattr(settings, "OLLAMA_BASE_URL", "http://localhost:11434"),
        )

    def generate(self, query: str, context: str) -> str:
        """
        Generate an answer given the user query and retrieved context.

        Args:
            query: The user's question.
            context: Formatted context string from context_builder.

        Returns:
            The LLM's response text.

        Raises:
            RuntimeError: If the LLM call fails.
        """
        if self.provider == "ollama":
            return self._call_ollama(query, context)
        elif self.provider == "gemini":
            return self._call_gemini(query, context)
        else:
            raise ValueError(f"Unsupported LLM provider: {self.provider}")

    def _call_ollama(self, query: str, context: str) -> str:
        """Call local Ollama server via HTTP POST /api/chat."""
        import requests

        url = f"{self.ollama_base_url.rstrip('/')}/api/chat"
        user_prompt = (
            f"CONTEXT:\n{context}\n\n"
            f"QUESTION:\n{query}\n\n"
            f"Provide a comprehensive answer based solely on the context above. "
            f"Cite sources using [Source N] notation."
        )

        payload = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "options": {
                "temperature": 0.3,
            },
        }

        try:
            logger.info(
                f"Calling Ollama model '{self.model_name}' at {url}..."
            )
            response = requests.post(url, json=payload, timeout=120)
            response.raise_for_status()
            data = response.json()
            answer = data.get("message", {}).get("content", "").strip()
            if not answer:
                answer = data.get("response", "").strip()
            logger.info(f"Ollama response generated ({len(answer)} chars)")
            return answer

        except requests.exceptions.ConnectionError as e:
            logger.exception("Could not connect to Ollama service")
            raise RuntimeError(
                f"Could not connect to Ollama at {self.ollama_base_url}. "
                f"Make sure Ollama is running (`ollama serve`). Error: {e}"
            ) from e
        except Exception as e:
            logger.exception("Ollama API call failed")
            raise RuntimeError(f"Ollama generation failed: {e}") from e

    def _call_gemini(self, query: str, context: str) -> str:
        """Call Google Gemini API via google-genai SDK."""
        api_key = os.environ.get("GEMINI_API_KEY", "")
        if not api_key:
            raise RuntimeError(
                "GEMINI_API_KEY not set. Add it to your .env file."
            )

        from google import genai

        client = genai.Client(api_key=api_key)

        user_prompt = (
            f"CONTEXT:\n{context}\n\n"
            f"QUESTION:\n{query}\n\n"
            f"Provide a comprehensive answer based solely on the context above. "
            f"Cite sources using [Source N] notation."
        )

        try:
            response = client.models.generate_content(
                model=self.model_name,
                contents=user_prompt,
                config=genai.types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    temperature=0.3,
                    max_output_tokens=1500,
                ),
            )
            answer = response.text
            logger.info(
                f"Gemini response generated ({len(answer)} chars)"
            )
            return answer

        except Exception as e:
            logger.exception("Gemini API call failed")
            raise RuntimeError(f"LLM generation failed: {e}") from e
