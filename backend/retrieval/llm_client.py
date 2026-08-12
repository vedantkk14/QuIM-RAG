"""
LLM Client — Pluggable interface for language model generation.

Supports Groq API, Google Gemini, and local Ollama models with
both synchronous and streaming response generation.
"""

import logging
import os
from typing import Generator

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
    Wrapper for LLM API calls with streaming support.

    Supported Providers:
        - groq (Groq API, default model llama-3.3-70b-versatile)
        - ollama (local Ollama server, default model qwen3:8b)
        - gemini (Google Gemini API)
    """

    def __init__(self):
        self.provider = os.environ.get(
            "LLM_PROVIDER", getattr(settings, "LLM_PROVIDER", "groq")
        )
        self.model_name = os.environ.get(
            "LLM_MODEL", getattr(settings, "LLM_MODEL", "llama-3.3-70b-versatile")
        )
        self.ollama_base_url = os.environ.get(
            "OLLAMA_BASE_URL",
            getattr(settings, "OLLAMA_BASE_URL", "http://localhost:11434"),
        )

    def generate(self, query: str, context: str) -> str:
        """Generate full answer synchronously."""
        if self.provider == "groq":
            return self._call_groq(query, context)
        elif self.provider == "ollama":
            return self._call_ollama(query, context)
        elif self.provider == "gemini":
            return self._call_gemini(query, context)
        else:
            raise ValueError(f"Unsupported LLM provider: {self.provider}")

    def generate_stream(self, query: str, context: str) -> Generator[str, None, None]:
        """Generate answer as a token stream generator."""
        if self.provider == "groq":
            yield from self._stream_groq(query, context)
        elif self.provider == "ollama":
            yield from self._stream_ollama(query, context)
        elif self.provider == "gemini":
            yield from self._stream_gemini(query, context)
        else:
            raise ValueError(f"Unsupported LLM provider: {self.provider}")

    # ── Groq ──────────────────────────────────────────────────────

    def _call_groq(self, query: str, context: str) -> str:
        """Call Groq API via groq SDK."""
        api_key = os.environ.get("GROQ_API_KEY", "")
        if not api_key or api_key == "your_groq_api_key_here":
            raise RuntimeError(
                "GROQ_API_KEY not set or invalid. Add your API key to the .env file."
            )

        from groq import Groq

        client = Groq(api_key=api_key)

        user_prompt = (
            f"CONTEXT:\n{context}\n\n"
            f"QUESTION:\n{query}\n\n"
            f"Provide a comprehensive answer based solely on the context above. "
            f"Cite sources using [Source N] notation."
        )

        try:
            logger.info(f"Calling Groq model '{self.model_name}'...")
            chat_completion = client.chat.completions.create(
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                model=self.model_name,
                temperature=0.3,
                max_tokens=1500,
            )
            answer = chat_completion.choices[0].message.content.strip()
            logger.info(f"Groq response generated ({len(answer)} chars)")
            return answer

        except Exception as e:
            logger.exception("Groq API call failed")
            raise RuntimeError(f"Groq generation failed: {e}") from e

    def _stream_groq(self, query: str, context: str) -> Generator[str, None, None]:
        """Stream response from Groq API."""
        api_key = os.environ.get("GROQ_API_KEY", "")
        if not api_key or api_key == "your_groq_api_key_here":
            raise RuntimeError(
                "GROQ_API_KEY not set or invalid. Add your API key to the .env file."
            )

        from groq import Groq

        client = Groq(api_key=api_key)

        user_prompt = (
            f"CONTEXT:\n{context}\n\n"
            f"QUESTION:\n{query}\n\n"
            f"Provide a comprehensive answer based solely on the context above. "
            f"Cite sources using [Source N] notation."
        )

        try:
            logger.info(f"Streaming Groq model '{self.model_name}'...")
            completion = client.chat.completions.create(
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                model=self.model_name,
                temperature=0.3,
                max_tokens=1500,
                stream=True,
            )
            for chunk in completion:
                delta = chunk.choices[0].delta.content or ""
                if delta:
                    yield delta

        except Exception as e:
            logger.exception("Groq streaming API call failed")
            raise RuntimeError(f"Groq streaming failed: {e}") from e

    # ── Ollama ─────────────────────────────────────────────────────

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

    def _stream_ollama(self, query: str, context: str) -> Generator[str, None, None]:
        """Stream response from Ollama server."""
        import json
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
            "stream": True,
            "options": {"temperature": 0.3},
        }

        try:
            logger.info(
                f"Streaming Ollama model '{self.model_name}' at {url}..."
            )
            response = requests.post(url, json=payload, stream=True, timeout=120)
            response.raise_for_status()
            for line in response.iter_lines():
                if line:
                    data = json.loads(line.decode("utf-8"))
                    delta = data.get("message", {}).get("content", "")
                    if delta:
                        yield delta

        except Exception as e:
            logger.exception("Ollama streaming API call failed")
            raise RuntimeError(f"Ollama streaming failed: {e}") from e

    # ── Gemini ─────────────────────────────────────────────────────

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

    def _stream_gemini(self, query: str, context: str) -> Generator[str, None, None]:
        """Stream response from Gemini API."""
        api_key = os.environ.get("GEMINI_API_KEY", "")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY not set. Add it to your .env file.")

        from google import genai

        client = genai.Client(api_key=api_key)

        user_prompt = (
            f"CONTEXT:\n{context}\n\n"
            f"QUESTION:\n{query}\n\n"
            f"Provide a comprehensive answer based solely on the context above. "
            f"Cite sources using [Source N] notation."
        )

        try:
            response = client.models.generate_content_stream(
                model=self.model_name,
                contents=user_prompt,
                config=genai.types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    temperature=0.3,
                    max_output_tokens=1500,
                ),
            )
            for chunk in response:
                if chunk.text:
                    yield chunk.text

        except Exception as e:
            logger.exception("Gemini streaming API call failed")
            raise RuntimeError(f"Gemini streaming failed: {e}") from e
