"""
Metadata extraction for documents and chunks.
Extracts both document-level and chunk-level metadata fields.
"""

import logging
import re
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


class MetadataExtractor:
    """
    Extracts structured metadata from documents and individual chunks.

    Document-level: title, author, dates, language, word count, page count, etc.
    Chunk-level: section heading, key terms, content type flags, position info.
    """

    def extract_document_metadata(
        self,
        file_path: str,
        parser_metadata: dict,
        cleaned_text: str,
        page_count: int,
    ) -> dict:
        """
        Build comprehensive document-level metadata.
        Merges parser-extracted metadata with computed statistics.
        """
        file_p = Path(file_path)

        # Word count
        words = cleaned_text.split()
        word_count = len(words)

        # Language detection (simple heuristic based on common words)
        language = self._detect_language(cleaned_text)

        # Parse dates from parser metadata
        creation_date = self._parse_pdf_date(
            parser_metadata.get("creation_date", "")
        )
        modification_date = self._parse_pdf_date(
            parser_metadata.get("modification_date", "")
        )

        # Title: prefer parser metadata, fall back to filename
        title = (
            parser_metadata.get("title", "").strip()
            or file_p.stem.replace("_", " ").replace("-", " ").title()
        )

        # Extract key topics from full text
        key_terms = self._extract_key_terms(cleaned_text, top_n=15)

        metadata = {
            "title": title,
            "author": parser_metadata.get("author", ""),
            "subject": parser_metadata.get("subject", ""),
            "keywords": parser_metadata.get("keywords", ""),
            "creator": parser_metadata.get("creator", ""),
            "producer": parser_metadata.get("producer", ""),
            "creation_date": creation_date.isoformat() if creation_date else None,
            "modification_date": modification_date.isoformat() if modification_date else None,
            "language": language,
            "page_count": page_count,
            "word_count": word_count,
            "char_count": len(cleaned_text),
            "source_format": parser_metadata.get("format", file_p.suffix.lstrip(".")),
            "file_name": file_p.name,
            "file_extension": file_p.suffix.lower(),
            "key_terms": key_terms,
        }

        logger.info(
            f"Document metadata: {title}, {word_count} words, "
            f"language={language}, {len(key_terms)} key terms"
        )
        return metadata

    def extract_chunk_metadata(
        self,
        chunk_content: str,
        chunk_index: int,
        total_chunks: int,
        pages: list[dict],
        start_sentence: int,
        end_sentence: int,
    ) -> dict:
        """
        Build chunk-level metadata for a single chunk.
        """
        # Detect content types
        has_code = self._detect_code(chunk_content)
        has_table = self._detect_table(chunk_content)
        has_list = self._detect_list(chunk_content)
        has_math = self._detect_math(chunk_content)
        has_url = bool(re.search(r"https?://\S+", chunk_content))

        # Extract section heading (first line if it looks like a heading)
        section_heading = self._extract_section_heading(chunk_content)

        # Map chunk to page numbers
        start_page, end_page = self._map_to_pages(
            chunk_content, pages
        )

        # Key terms for this chunk
        key_terms = self._extract_key_terms(chunk_content, top_n=8)

        metadata = {
            "chunk_index": chunk_index,
            "total_chunks": total_chunks,
            "position_ratio": round(chunk_index / max(total_chunks, 1), 3),
            "start_page": start_page,
            "end_page": end_page,
            "section_heading": section_heading,
            "has_code": has_code,
            "has_table": has_table,
            "has_list": has_list,
            "has_math": has_math,
            "has_url": has_url,
            "key_terms": key_terms,
            "sentence_range": [start_sentence, end_sentence],
        }

        return metadata

    # ── Language Detection ─────────────────────────────────────

    def _detect_language(self, text: str) -> str:
        """Simple language detection based on common word frequency."""
        sample = text[:5000].lower()
        words = re.findall(r"\b[a-z]+\b", sample)

        en_common = {
            "the", "be", "to", "of", "and", "a", "in", "that", "have",
            "it", "for", "not", "on", "with", "he", "as", "you", "do",
            "at", "this", "but", "his", "by", "from", "they", "we",
            "is", "are", "was", "were", "an", "or", "if", "will", "can",
        }

        if not words:
            return "en"

        en_count = sum(1 for w in words if w in en_common)
        ratio = en_count / len(words)

        return "en" if ratio > 0.05 else "unknown"

    # ── Date Parsing ───────────────────────────────────────────

    def _parse_pdf_date(self, date_str: str) -> Optional[datetime]:
        """Parse PDF date strings (D:YYYYMMDDHHmmSS format)."""
        if not date_str:
            return None

        # Remove 'D:' prefix
        date_str = date_str.replace("D:", "").strip()

        # Try common formats
        formats = [
            "%Y%m%d%H%M%S",
            "%Y%m%d%H%M",
            "%Y%m%d",
            "%Y-%m-%dT%H:%M:%S",
            "%Y-%m-%d",
        ]

        # Strip timezone info for simplicity
        date_str = re.sub(r"[+-]\d{2}'\d{2}'?$", "", date_str)
        date_str = re.sub(r"Z$", "", date_str)

        for fmt in formats:
            try:
                return datetime.strptime(date_str[:len(fmt.replace("%", ""))], fmt)
            except (ValueError, IndexError):
                continue

        return None

    # ── Content Type Detection ─────────────────────────────────

    def _detect_code(self, text: str) -> bool:
        """Detect if chunk contains code snippets."""
        code_indicators = [
            r"```",                      # Fenced code blocks
            r"def\s+\w+\s*\(",           # Python function
            r"class\s+\w+[:\(]",         # Class definition
            r"import\s+\w+",             # Import statement
            r"function\s+\w+\s*\(",      # JS function
            r"const\s+\w+\s*=",          # JS const
            r"if\s*\(.*\)\s*\{",         # C-style if
            r"for\s*\(.*\)\s*\{",        # C-style for
            r"\breturn\b\s+",            # Return statement
            r"#include\s*<",             # C include
        ]
        count = sum(1 for p in code_indicators if re.search(p, text))
        return count >= 2

    def _detect_table(self, text: str) -> bool:
        """Detect if chunk contains tabular data."""
        lines = text.split("\n")
        # Check for markdown table patterns
        pipe_lines = sum(1 for l in lines if l.count("|") >= 2)
        if pipe_lines >= 3:
            return True
        # Check for tab-separated data
        tab_lines = sum(1 for l in lines if l.count("\t") >= 2)
        if tab_lines >= 3:
            return True
        # Check for aligned columns (multiple spaces between words)
        aligned = sum(1 for l in lines if re.search(r"\S\s{3,}\S", l))
        return aligned >= 4

    def _detect_list(self, text: str) -> bool:
        """Detect if chunk contains list structures."""
        list_patterns = [
            r"^\s*[-•▪▸►]\s+",          # Bullet points
            r"^\s*\d+[.)]\s+",           # Numbered list
            r"^\s*[a-z][.)]\s+",         # Lettered list
            r"^\s*\([a-z0-9]+\)\s+",     # Parenthesized
            r"^\s*[ivxIVX]+[.)]\s+",     # Roman numerals
        ]
        lines = text.split("\n")
        list_lines = sum(
            1 for l in lines
            if any(re.match(p, l) for p in list_patterns)
        )
        return list_lines >= 3

    def _detect_math(self, text: str) -> bool:
        """Detect if chunk contains mathematical content."""
        math_indicators = [
            r"\$.*?\$",                   # LaTeX inline math
            r"\\\[.*?\\\]",               # LaTeX display math
            r"\\frac\{",                  # LaTeX fraction
            r"\\sum|\\int|\\prod",        # LaTeX symbols
            r"[∑∫∏∂∇√∞≈≠≤≥]",            # Unicode math symbols
            r"\b[a-z]\s*=\s*[a-z0-9]",    # Simple equations
        ]
        count = sum(1 for p in math_indicators if re.search(p, text))
        return count >= 2

    # ── Section Heading Extraction ─────────────────────────────

    def _extract_section_heading(self, text: str) -> str:
        """Extract the likely section heading from the beginning of a chunk."""
        lines = text.strip().split("\n")
        if not lines:
            return ""

        first_line = lines[0].strip()

        # Markdown headings
        md_match = re.match(r"^#{1,6}\s+(.+)$", first_line)
        if md_match:
            return md_match.group(1).strip()

        # Short, title-case first line (likely a heading)
        if (
            len(first_line) < 120
            and not first_line.endswith((".", ",", ";", ":"))
            and (first_line.istitle() or first_line.isupper())
            and len(lines) > 1
        ):
            return first_line

        # Numbered section heading (e.g., "3.1 Methods")
        numbered = re.match(r"^\d+(\.\d+)*\s+(.+)$", first_line)
        if numbered and len(first_line) < 120:
            return first_line

        return ""

    # ── Page Mapping ───────────────────────────────────────────

    def _map_to_pages(
        self, chunk_content: str, pages: list[dict]
    ) -> tuple[Optional[int], Optional[int]]:
        """Map chunk content back to source page numbers."""
        if not pages:
            return None, None

        # Use first and last 50 chars of chunk to find matching pages
        chunk_start = chunk_content[:80].strip()
        chunk_end = chunk_content[-80:].strip()

        start_page = None
        end_page = None

        for page in pages:
            page_text = page.get("text", "")
            if chunk_start in page_text and start_page is None:
                start_page = page["page_number"]
            if chunk_end in page_text:
                end_page = page["page_number"]

        return start_page, end_page

    # ── Key Term Extraction ────────────────────────────────────

    def _extract_key_terms(self, text: str, top_n: int = 10) -> list[str]:
        """
        Extract key terms using TF-based scoring with stopword removal.
        Simple but effective for single-document term extraction.
        """
        # Tokenize
        words = re.findall(r"\b[a-zA-Z]{3,}\b", text.lower())

        # Extended stopwords
        stopwords = {
            "the", "be", "to", "of", "and", "a", "in", "that", "have",
            "it", "for", "not", "on", "with", "he", "as", "you", "do",
            "at", "this", "but", "his", "by", "from", "they", "we",
            "her", "she", "or", "an", "will", "my", "one", "all",
            "would", "there", "their", "what", "so", "up", "out",
            "if", "about", "who", "get", "which", "go", "me",
            "when", "make", "can", "like", "time", "no", "just",
            "him", "know", "take", "people", "into", "year", "your",
            "good", "some", "could", "them", "see", "other", "than",
            "then", "now", "look", "only", "come", "its", "over",
            "think", "also", "back", "after", "use", "two", "how",
            "our", "work", "first", "well", "way", "even", "new",
            "want", "because", "any", "these", "give", "day", "most",
            "are", "was", "were", "been", "has", "had", "did", "does",
            "being", "having", "may", "might", "shall", "should",
            "must", "need", "used", "using", "such", "each", "more",
            "very", "much", "many", "own", "same", "both", "between",
            "through", "during", "before", "after", "above", "below",
        }

        # Filter
        filtered = [w for w in words if w not in stopwords and len(w) > 2]

        if not filtered:
            return []

        # Count and rank
        counter = Counter(filtered)
        # Boost multi-word terms (bigrams)
        bigrams = []
        for i in range(len(words) - 1):
            if words[i] not in stopwords and words[i + 1] not in stopwords:
                bigram = f"{words[i]} {words[i+1]}"
                bigrams.append(bigram)

        bigram_counter = Counter(bigrams)
        # Only keep bigrams appearing 2+ times
        significant_bigrams = [
            bg for bg, count in bigram_counter.most_common(top_n)
            if count >= 2
        ]

        # Combine: top unigrams + significant bigrams
        top_unigrams = [w for w, _ in counter.most_common(top_n)]
        combined = significant_bigrams + [
            w for w in top_unigrams if w not in " ".join(significant_bigrams)
        ]

        return combined[:top_n]
