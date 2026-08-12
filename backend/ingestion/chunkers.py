"""
Semantic chunking engine.
Groups semantically related sentences together using embedding similarity,
rather than naive fixed-size splitting.
"""

import logging
import re
from typing import Optional

import numpy as np
from django.conf import settings

logger = logging.getLogger(__name__)


class ChunkResult:
    """A single chunk with positional metadata."""

    __slots__ = ("content", "token_count", "char_count", "start_sentence", "end_sentence")

    def __init__(self, content: str, token_count: int, char_count: int,
                 start_sentence: int, end_sentence: int):
        self.content = content
        self.token_count = token_count
        self.char_count = char_count
        self.start_sentence = start_sentence
        self.end_sentence = end_sentence


class SemanticChunker:
    """
    Splits text into semantically coherent chunks using sentence embeddings.

    Algorithm:
    1. Split text into sentences
    2. Group consecutive sentences into overlapping windows
    3. Compute embeddings for each window
    4. Calculate cosine similarity between adjacent windows
    5. Identify breakpoints where similarity drops below threshold
    6. Form chunks from breakpoint boundaries
    7. Merge small chunks, split oversized ones
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
        similarity_threshold: Optional[float] = None,
        min_chunk_tokens: Optional[int] = None,
        max_chunk_tokens: Optional[int] = None,
        window_size: int = 3,
    ):
        self.model_name = model_name or getattr(
            settings, "EMBEDDING_MODEL", "all-MiniLM-L6-v2"
        )
        self.similarity_threshold = similarity_threshold or getattr(
            settings, "SEMANTIC_SIMILARITY_THRESHOLD", 0.45
        )
        self.min_chunk_tokens = min_chunk_tokens or getattr(
            settings, "CHUNK_MIN_TOKENS", 100
        )
        self.max_chunk_tokens = max_chunk_tokens or getattr(
            settings, "CHUNK_MAX_TOKENS", 512
        )
        self.window_size = window_size
        self._model = None
        self._tokenizer = None

    @property
    def model(self):
        """Lazy-load the sentence-transformers model."""
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
                logger.info(f"Loading embedding model: {self.model_name}")
                self._model = SentenceTransformer(self.model_name)
            except Exception as e:
                logger.warning(
                    f"Could not load sentence-transformers model: {e}. "
                    "Falling back to fixed-size chunking."
                )
                self._model = False  # Sentinel for fallback
        return self._model

    def count_tokens(self, text: str) -> int:
        """Count tokens using tiktoken (cl100k_base encoding)."""
        if self._tokenizer is None:
            try:
                import tiktoken
                self._tokenizer = tiktoken.get_encoding("cl100k_base")
            except ImportError:
                # Rough estimate: ~4 chars per token
                return len(text) // 4
        return len(self._tokenizer.encode(text))

    def chunk(self, text: str) -> list[ChunkResult]:
        """
        Split text into semantic chunks.
        Falls back to fixed-size chunking if sentence-transformers is unavailable.
        """
        if not text.strip():
            return []

        sentences = self._split_sentences(text)
        if len(sentences) <= 1:
            return [ChunkResult(
                content=text.strip(),
                token_count=self.count_tokens(text),
                char_count=len(text.strip()),
                start_sentence=0,
                end_sentence=0,
            )]

        logger.info(f"Chunking {len(sentences)} sentences")

        # Try semantic chunking, fallback to fixed-size
        if self.model and self.model is not False:
            chunks = self._semantic_chunk(sentences)
        else:
            chunks = self._fixed_chunk(sentences)

        # Post-process: merge small, split large
        chunks = self._merge_small_chunks(chunks)
        chunks = self._split_large_chunks(chunks)

        logger.info(f"Produced {len(chunks)} chunks")
        return chunks

    def _split_sentences(self, text: str) -> list[str]:
        """Split text into sentences using NLTK or regex fallback."""
        try:
            import nltk
            try:
                sentences = nltk.sent_tokenize(text)
            except LookupError:
                nltk.download("punkt_tab", quiet=True)
                sentences = nltk.sent_tokenize(text)
            # Filter empty sentences
            return [s.strip() for s in sentences if s.strip()]
        except ImportError:
            logger.warning("NLTK not available, using regex sentence splitter")
            return self._regex_split_sentences(text)

    def _regex_split_sentences(self, text: str) -> list[str]:
        """Regex-based sentence splitting as NLTK fallback."""
        # Split on sentence-ending punctuation followed by whitespace and uppercase
        splits = re.split(
            r'(?<=[.!?])\s+(?=[A-Z])|(?<=[.!?])\n+', text
        )
        return [s.strip() for s in splits if s.strip()]

    def _semantic_chunk(self, sentences: list[str]) -> list[ChunkResult]:
        """Core semantic chunking using embedding similarity."""
        # Create sentence windows for smoother similarity calculation
        windows = []
        for i in range(len(sentences)):
            start = max(0, i - self.window_size // 2)
            end = min(len(sentences), i + self.window_size // 2 + 1)
            window_text = " ".join(sentences[start:end])
            windows.append(window_text)

        # Compute embeddings
        logger.info("Computing sentence window embeddings...")
        embeddings = self.model.encode(windows, show_progress_bar=False)
        embeddings = np.array(embeddings)

        # Normalize for cosine similarity
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1, norms)
        normalized = embeddings / norms

        # Calculate similarities between consecutive windows
        similarities = []
        for i in range(len(normalized) - 1):
            sim = float(np.dot(normalized[i], normalized[i + 1]))
            similarities.append(sim)

        # Find breakpoints: where similarity drops below threshold
        # Use adaptive threshold: mean - std of similarities
        if similarities:
            mean_sim = np.mean(similarities)
            std_sim = np.std(similarities)
            adaptive_threshold = max(
                self.similarity_threshold,
                mean_sim - std_sim
            )
        else:
            adaptive_threshold = self.similarity_threshold

        breakpoints = [0]  # Always start with 0
        for i, sim in enumerate(similarities):
            if sim < adaptive_threshold:
                breakpoints.append(i + 1)
        breakpoints.append(len(sentences))  # Always end at last sentence

        # Remove duplicate breakpoints and sort
        breakpoints = sorted(set(breakpoints))

        # Form chunks from breakpoints
        chunks = []
        for i in range(len(breakpoints) - 1):
            start_idx = breakpoints[i]
            end_idx = breakpoints[i + 1]
            chunk_sentences = sentences[start_idx:end_idx]
            content = " ".join(chunk_sentences)

            if content.strip():
                chunks.append(ChunkResult(
                    content=content.strip(),
                    token_count=self.count_tokens(content),
                    char_count=len(content.strip()),
                    start_sentence=start_idx,
                    end_sentence=end_idx - 1,
                ))

        return chunks

    def _fixed_chunk(self, sentences: list[str]) -> list[ChunkResult]:
        """Fallback: group sentences by token count."""
        chunks = []
        current_sentences = []
        current_tokens = 0
        start_idx = 0

        for i, sent in enumerate(sentences):
            sent_tokens = self.count_tokens(sent)
            if current_tokens + sent_tokens > self.max_chunk_tokens and current_sentences:
                content = " ".join(current_sentences)
                chunks.append(ChunkResult(
                    content=content.strip(),
                    token_count=current_tokens,
                    char_count=len(content.strip()),
                    start_sentence=start_idx,
                    end_sentence=i - 1,
                ))
                current_sentences = []
                current_tokens = 0
                start_idx = i

            current_sentences.append(sent)
            current_tokens += sent_tokens

        # Flush remaining
        if current_sentences:
            content = " ".join(current_sentences)
            chunks.append(ChunkResult(
                content=content.strip(),
                token_count=current_tokens,
                char_count=len(content.strip()),
                start_sentence=start_idx,
                end_sentence=len(sentences) - 1,
            ))

        return chunks

    def _merge_small_chunks(self, chunks: list[ChunkResult]) -> list[ChunkResult]:
        """Merge chunks that are too small with their neighbors."""
        if len(chunks) <= 1:
            return chunks

        merged = [chunks[0]]
        for chunk in chunks[1:]:
            prev = merged[-1]
            if prev.token_count < self.min_chunk_tokens:
                # Merge with previous
                combined = prev.content + " " + chunk.content
                merged[-1] = ChunkResult(
                    content=combined,
                    token_count=self.count_tokens(combined),
                    char_count=len(combined),
                    start_sentence=prev.start_sentence,
                    end_sentence=chunk.end_sentence,
                )
            else:
                merged.append(chunk)

        # Handle case where last chunk is too small
        if len(merged) > 1 and merged[-1].token_count < self.min_chunk_tokens:
            last = merged.pop()
            prev = merged[-1]
            combined = prev.content + " " + last.content
            merged[-1] = ChunkResult(
                content=combined,
                token_count=self.count_tokens(combined),
                char_count=len(combined),
                start_sentence=prev.start_sentence,
                end_sentence=last.end_sentence,
            )

        return merged

    def _split_large_chunks(self, chunks: list[ChunkResult]) -> list[ChunkResult]:
        """Split chunks that exceed max_chunk_tokens."""
        result = []
        for chunk in chunks:
            if chunk.token_count <= self.max_chunk_tokens * 1.2:
                # Allow 20% overflow to avoid excessive splitting
                result.append(chunk)
            else:
                # Re-split this chunk using fixed-size approach
                sub_sentences = self._split_sentences(chunk.content)
                sub_chunks = self._fixed_chunk(sub_sentences)
                # Adjust sentence indices relative to original
                for sc in sub_chunks:
                    sc.start_sentence += chunk.start_sentence
                    sc.end_sentence += chunk.start_sentence
                result.extend(sub_chunks)
        return result
