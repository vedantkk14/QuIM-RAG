"""
Text cleaning pipeline.
Handles whitespace normalization, header/footer removal, page number stripping,
duplicate detection, web artifact removal, and unicode normalization.
"""

import logging
import re
import unicodedata
from collections import Counter
from difflib import SequenceMatcher

logger = logging.getLogger(__name__)


class TextCleaner:
    """
    Multi-stage text cleaner for parsed documents.
    Operates on page-level data first (for header/footer/page-number removal),
    then on the merged full text (for dedup, whitespace, unicode).
    """

    def __init__(
        self,
        header_footer_threshold: float = 0.5,
        duplicate_similarity_threshold: float = 0.9,
        min_paragraph_length: int = 20,
    ):
        self.header_footer_threshold = header_footer_threshold
        self.duplicate_similarity_threshold = duplicate_similarity_threshold
        self.min_paragraph_length = min_paragraph_length

    def clean(self, pages: list[dict]) -> str:
        """
        Full cleaning pipeline. Accepts pages from parser output.
        Returns a single cleaned text string.
        """
        logger.info(f"Cleaning {len(pages)} pages")

        # ── Stage 1: Page-level cleaning ──
        pages = self._remove_headers_footers(pages)
        pages = self._remove_page_numbers(pages)

        # ── Stage 2: Merge into full text ──
        full_text = "\n\n".join(
            p["text"] for p in pages if p.get("text", "").strip()
        )

        # ── Stage 3: Text-level cleaning ──
        full_text = self._normalize_unicode(full_text)
        full_text = self._clean_web_artifacts(full_text)
        full_text = self._normalize_whitespace(full_text)
        full_text = self._remove_duplicate_paragraphs(full_text)
        full_text = self._remove_boilerplate_lines(full_text)

        logger.info(f"Cleaning complete — {len(full_text)} chars remaining")
        return full_text.strip()

    # ── Page-level cleaners ────────────────────────────────────

    def _remove_headers_footers(self, pages: list[dict]) -> list[dict]:
        """Detect and remove repeated first/last lines across pages."""
        if len(pages) < 3:
            return pages

        first_lines = []
        last_lines = []

        for page in pages:
            lines = [l.strip() for l in page["text"].split("\n") if l.strip()]
            first_lines.append(lines[0] if lines else "")
            last_lines.append(lines[-1] if lines else "")

        threshold = len(pages) * self.header_footer_threshold

        # Count occurrences
        first_counter = Counter(first_lines)
        last_counter = Counter(last_lines)

        header_patterns = {
            line for line, count in first_counter.items()
            if count >= threshold and line and len(line) < 200
        }
        footer_patterns = {
            line for line, count in last_counter.items()
            if count >= threshold and line and len(line) < 200
        }

        if header_patterns:
            logger.info(f"Detected {len(header_patterns)} repeated header(s)")
        if footer_patterns:
            logger.info(f"Detected {len(footer_patterns)} repeated footer(s)")

        # Also catch near-duplicates (e.g., "Chapter 1 - Intro" vs "Chapter 2 - Methods")
        # by checking if the first N chars match across many pages
        for page in pages:
            lines = page["text"].split("\n")
            cleaned = []
            for i, line in enumerate(lines):
                stripped = line.strip()
                # Check first 2 lines for headers
                if i < 2 and stripped in header_patterns:
                    continue
                # Check last 2 lines for footers
                if i >= len(lines) - 2 and stripped in footer_patterns:
                    continue
                cleaned.append(line)
            page["text"] = "\n".join(cleaned)

        return pages

    def _remove_page_numbers(self, pages: list[dict]) -> list[dict]:
        """Remove standalone page numbers in various formats."""
        page_num_patterns = [
            r"^\s*\d{1,4}\s*$",                          # Just a number
            r"^\s*-\s*\d{1,4}\s*-\s*$",                   # -1-
            r"^\s*—\s*\d{1,4}\s*—\s*$",                   # —1—
            r"^\s*Page\s+\d{1,4}\s*(of\s+\d{1,4})?\s*$",  # Page X of Y
            r"^\s*p\.\s*\d{1,4}\s*$",                     # p. 42
            r"^\s*\d{1,4}\s*/\s*\d{1,4}\s*$",             # X/Y
            r"^\s*\[\s*\d{1,4}\s*\]\s*$",                 # [42]
        ]
        combined = re.compile("|".join(page_num_patterns), re.IGNORECASE)

        for page in pages:
            lines = page["text"].split("\n")
            cleaned = [l for l in lines if not combined.match(l)]
            page["text"] = "\n".join(cleaned)

        return pages

    # ── Text-level cleaners ────────────────────────────────────

    def _normalize_whitespace(self, text: str) -> str:
        """Collapse excessive whitespace while preserving paragraph structure."""
        # Replace tabs with spaces
        text = text.replace("\t", " ")
        # Collapse multiple spaces into one (within lines)
        text = re.sub(r"[ ]+", " ", text)
        # Collapse 3+ consecutive newlines into 2
        text = re.sub(r"\n{3,}", "\n\n", text)
        # Strip trailing whitespace from each line
        lines = [line.rstrip() for line in text.split("\n")]
        return "\n".join(lines)

    def _normalize_unicode(self, text: str) -> str:
        """Fix encoding issues, smart quotes, and special characters."""
        # Unicode NFKC normalization (canonical decomposition + compatibility composition)
        text = unicodedata.normalize("NFKC", text)

        # Replace common problematic characters
        replacements = {
            "\u2018": "'",   "\u2019": "'",    # Smart single quotes
            "\u201c": '"',   "\u201d": '"',    # Smart double quotes
            "\u2013": "-",   "\u2014": "--",   # En-dash, em-dash
            "\u2026": "...",                    # Ellipsis
            "\xa0": " ",                        # Non-breaking space
            "\xad": "",                         # Soft hyphen
            "\ufffd": "",                       # Replacement character
            "\u200b": "",                       # Zero-width space
            "\u200c": "",                       # Zero-width non-joiner
            "\u200d": "",                       # Zero-width joiner
            "\ufeff": "",                       # BOM
            "\u2022": "•",                      # Bullet (keep but standardize)
        }
        for old, new in replacements.items():
            text = text.replace(old, new)

        # Remove control characters (except newline, tab, carriage return)
        text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)

        return text

    def _remove_duplicate_paragraphs(self, text: str) -> str:
        """Remove exact and near-duplicate paragraphs."""
        paragraphs = text.split("\n\n")
        seen_normalized: list[str] = []
        unique: list[str] = []

        for para in paragraphs:
            normalized = " ".join(para.lower().split())

            if not normalized or len(normalized) < self.min_paragraph_length:
                # Keep short/empty paragraphs as-is (might be structural)
                unique.append(para)
                continue

            # Check exact duplicate
            is_dup = False
            for seen in seen_normalized:
                if normalized == seen:
                    is_dup = True
                    break
                # Check fuzzy duplicate (for paragraphs with minor variations)
                if len(normalized) > 50 and len(seen) > 50:
                    ratio = SequenceMatcher(None, normalized, seen).ratio()
                    if ratio >= self.duplicate_similarity_threshold:
                        is_dup = True
                        break

            if not is_dup:
                seen_normalized.append(normalized)
                unique.append(para)
            else:
                logger.debug(f"Removed duplicate paragraph: {normalized[:80]}...")

        return "\n\n".join(unique)

    def _clean_web_artifacts(self, text: str) -> str:
        """Remove common web scraping artifacts and boilerplate."""
        patterns = [
            r"Cookie\s*(Policy|Settings|Preferences|Notice).*?\n",
            r"(Accept|Reject)\s+(All\s+)?Cookies.*?\n",
            r"We\s+use\s+cookies.*?\n",
            r"Subscribe\s+to\s+our\s+newsletter.*?\n",
            r"Sign\s+up\s+for\s+.*?newsletter.*?\n",
            r"Share\s+(this\s+)?(on|via)\s+(Twitter|Facebook|LinkedIn|X|Email).*?\n",
            r"Follow\s+us\s+on\s+.*?\n",
            r"©\s*\d{4}.*?All\s+[Rr]ights\s+[Rr]eserved.*?\n",
            r"Privacy\s+Policy\s*[\|\-•]\s*Terms\s+(of\s+)?(Service|Use).*?\n",
            r"Click\s+here\s+to\s+.*?\n",
            r"Loading\.{3,}",
            r"\[advertisement\]",
            r"Sponsored\s+Content.*?\n",
            r"Read\s+more\s+at\s+.*?\n",
            r"Comments?\s+\(\d+\).*?\n",
        ]
        for pattern in patterns:
            text = re.sub(pattern, "", text, flags=re.IGNORECASE)

        return text

    def _remove_boilerplate_lines(self, text: str) -> str:
        """Remove very short, meaningless lines that are likely artifacts."""
        lines = text.split("\n")
        cleaned = []
        for line in lines:
            stripped = line.strip()
            # Remove lines that are just punctuation or single characters
            if stripped and len(stripped) <= 2 and not stripped[0].isalnum():
                continue
            # Remove lines that are just URLs on their own (likely navigation)
            if re.match(r"^https?://\S+$", stripped):
                continue
            cleaned.append(line)
        return "\n".join(cleaned)
