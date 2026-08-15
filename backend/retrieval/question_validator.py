"""
Question Validator — Deterministic validation pipeline for hypothetical questions.

Phase 4: Basic Hypothetical Question Validation.
Validates questions using rule-based checks:
  1. Empty / Non-string validation
  2. Length boundaries (min/max characters)
  3. Chunk-level duplicate detection (case & whitespace insensitive)
  4. Question format checks (interrogative words or question mark)
  5. Low-quality / gibberish detection
"""

import logging
import re
from typing import Any, TypedDict

from django.conf import settings

logger = logging.getLogger(__name__)

# Common question starters (case-insensitive)
COMMON_QUESTION_STARTERS = (
    "what", "why", "how", "when", "where", "which", "who", "whom", "whose",
    "can", "could", "is", "are", "was", "were", "does", "do", "did",
    "should", "would", "will", "shall", "may", "might", "must",
    "has", "have", "had", "in what", "to what", "under what", "for what",
    "explain", "describe", "define", "identify", "list", "summarize",
    "compare", "calculate", "discuss", "outline", "state", "name",
    "give", "illustrate", "elaborate", "tell",
)


class ValidationResult(TypedDict):
    is_valid: bool
    reason: str


class RejectedQuestion(TypedDict):
    question: str
    reason: str


class QuestionValidator:
    """
    Deterministic rule-based validator for hypothetical questions.

    Usage:
        validator = QuestionValidator()
        result = validator.validate("What is a primary key?")
        # result = {"is_valid": True, "reason": "Passed basic validation"}
    """

    def __init__(
        self,
        min_length: int | None = None,
        max_length: int | None = None,
        max_questions_per_chunk: int | None = None,
    ):
        self.min_length = min_length or getattr(
            settings, "QUESTION_MIN_LENGTH", 10
        )
        self.max_length = max_length or getattr(
            settings, "QUESTION_MAX_LENGTH", 500
        )
        self.max_questions_per_chunk = max_questions_per_chunk or getattr(
            settings, "QUESTION_GEN_MAX", 10
        )

    @staticmethod
    def clean_text(text: Any) -> str:
        """Normalize whitespace and strip leading/trailing spaces."""
        if not isinstance(text, str):
            return ""
        return re.sub(r"\s+", " ", text).strip()

    @staticmethod
    def normalize_for_dedup(text: str) -> str:
        """
        Normalize text for chunk-level duplicate detection.
        Lowercases, normalizes whitespace, and strips trailing punctuation.
        """
        cleaned = re.sub(r"\s+", " ", str(text)).strip().lower()
        return cleaned.rstrip("?!.,:; ")

    def is_gibberish_or_low_quality(self, text: str) -> bool:
        """
        Detect obvious gibberish, keyboard mashing, or symbol spam.
        """
        cleaned = text.strip()
        # Extract alphanumeric characters
        alpha_chars = [c for c in cleaned if c.isalnum()]
        if not alpha_chars or len(alpha_chars) < 3:
            return True

        # Check for repeated single character (e.g., "aaaaaaaaa?")
        if len(alpha_chars) >= 4:
            most_common_freq = max(alpha_chars.count(c) for c in set(alpha_chars))
            if most_common_freq / len(alpha_chars) > 0.75:
                return True

        # Check for keyboard mashing (single word >= 8 chars with zero or abnormal vowel ratio)
        words = re.findall(r"[a-zA-Z]+", cleaned)
        for w in words:
            if len(w) >= 8:
                vowels = [c for c in w.lower() if c in "aeiou"]
                if len(vowels) == 0 or (len(w) >= 10 and len(vowels) / len(w) < 0.12):
                    return True

        return False

    def validate(
        self,
        question: Any,
        chunk: Any = None,
        seen_normalized: set[str] | None = None,
    ) -> ValidationResult:
        """
        Validate a single hypothetical question.

        Args:
            question: The question string to validate.
            chunk: Optional DocumentChunk context (unused for rule logic, kept for API).
            seen_normalized: Optional set of normalized questions in the current chunk for dedup.

        Returns:
            ValidationResult with 'is_valid' and 'reason'.
        """
        # ── 1. Empty / Non-string check ──────────────────────────────
        if question is None or not isinstance(question, str):
            return {
                "is_valid": False,
                "reason": "Empty or invalid question",
            }

        cleaned = self.clean_text(question)
        if not cleaned:
            return {
                "is_valid": False,
                "reason": "Empty or invalid question",
            }

        # ── 2. Obvious Low Quality / Gibberish (before length if symbols) ──
        if self.is_gibberish_or_low_quality(cleaned):
            return {
                "is_valid": False,
                "reason": "Low quality / meaningless text",
            }

        # ── 3. Length checks ─────────────────────────────────────────
        if len(cleaned) < self.min_length:
            return {
                "is_valid": False,
                "reason": f"Too short (<{self.min_length} chars)",
            }

        if len(cleaned) > self.max_length:
            return {
                "is_valid": False,
                "reason": f"Too long (>{self.max_length} chars)",
            }

        # ── 4. Question Format Check ─────────────────────────────────
        has_question_mark = "?" in cleaned
        lower_cleaned = cleaned.lower()
        starts_with_question_word = any(
            lower_cleaned.startswith(starter + " ") or lower_cleaned == starter
            for starter in COMMON_QUESTION_STARTERS
        )

        if not has_question_mark and not starts_with_question_word:
            return {
                "is_valid": False,
                "reason": "Does not follow question format (missing '?' or question starter)",
            }

        # ── 5. Duplicate Check ───────────────────────────────────────
        if seen_normalized is not None:
            norm = self.normalize_for_dedup(cleaned)
            if norm in seen_normalized:
                return {
                    "is_valid": False,
                    "reason": "Duplicate question in chunk",
                }
            seen_normalized.add(norm)

        return {
            "is_valid": True,
            "reason": "Passed basic validation",
        }

    def validate_chunk_batch(
        self,
        questions: list[Any],
    ) -> list[ValidationResult]:
        """
        Validate a list of questions belonging to the same chunk.
        Deduplicates questions within the chunk.
        """
        results = []
        seen_normalized: set[str] = set()
        for q in questions:
            res = self.validate(q, seen_normalized=seen_normalized)
            results.append(res)
        return results


def validate_questions(
    questions: list[str],
) -> tuple[list[str], list[RejectedQuestion]]:
    """
    Validation pipeline for raw questions generated in Phase 3.
    Deterministic rule-based checks returning (accepted, rejected).
    """
    min_len = getattr(settings, "QUESTION_MIN_LENGTH", 10)
    max_len = getattr(settings, "QUESTION_MAX_LENGTH", 500)
    max_count = getattr(settings, "QUESTION_GEN_MAX", 10)

    accepted: list[str] = []
    rejected: list[RejectedQuestion] = []
    seen_normalized: set[str] = set()

    for raw_q in questions:
        # ── Normalize whitespace ──────────────────────────────
        q = re.sub(r"\s+", " ", str(raw_q)).strip()

        # ── Empty check ───────────────────────────────────────
        if not q:
            rejected.append({"question": raw_q, "reason": "empty"})
            continue

        # ── Length checks ─────────────────────────────────────
        if len(q) < min_len:
            rejected.append({"question": q, "reason": f"too_short (<{min_len} chars)"})
            continue

        if len(q) > max_len:
            rejected.append({"question": q, "reason": f"too_long (>{max_len} chars)"})
            continue

        # ── Must end with question mark ───────────────────────
        if not q.rstrip().endswith("?"):
            rejected.append({"question": q, "reason": "no_question_mark"})
            continue

        # ── Duplicate check (case-insensitive) ────────────────
        norm_key = q.lower()
        if norm_key in seen_normalized:
            rejected.append({"question": q, "reason": "duplicate"})
            continue
        seen_normalized.add(norm_key)

        # ── Max count cap ─────────────────────────────────────
        if len(accepted) >= max_count:
            rejected.append({"question": q, "reason": f"exceeded_max ({max_count})"})
            continue

        accepted.append(q)

    logger.debug(
        f"Validation: {len(accepted)} accepted, {len(rejected)} rejected "
        f"out of {len(questions)} total"
    )
    return accepted, rejected
