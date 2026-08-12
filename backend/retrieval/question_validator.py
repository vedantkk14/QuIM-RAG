"""
Question Validator — Deterministic validation pipeline for generated questions.

Applies rule-based checks to filter out malformed, trivial, or duplicate
questions before persistence.
"""

import logging
import re
from typing import TypedDict

from django.conf import settings

logger = logging.getLogger(__name__)


class RejectedQuestion(TypedDict):
    question: str
    reason: str


def validate_questions(
    questions: list[str],
) -> tuple[list[str], list[RejectedQuestion]]:
    """
    Validate a list of raw questions from the LLM.

    Returns:
        (accepted, rejected) where rejected entries include rejection reasons.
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
