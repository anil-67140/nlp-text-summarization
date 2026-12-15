"""Readability scores (native, offline formulas). The formulas are English-specific, so other languages are refused."""
from __future__ import annotations

from typing import Any

from textSummarizer.nlp.language import detect_language

MIN_WORDS = 30  # readability scores on very short text are mostly noise


def readability_scores(text: str, language: str | None = None) -> dict[str, Any]:
    """Flesch reading ease, Flesch-Kincaid grade, Gunning fog, SMOG.

    Returns ``{"applicable": False, "reason"}`` for non-English or very short text
    instead of a misleading score."""
    lang = language or detect_language(text).code
    if lang != "en":
        return {"applicable": False, "reason": f"readability formulas are English-only (detected {lang!r})"}
    if len(text.split()) < MIN_WORDS:
        return {"applicable": False, "reason": f"fewer than {MIN_WORDS} words"}
    from textSummarizer.utils.readability import readability_scores as _scores

    sc = _scores(text)
    return {
        "applicable": True,
        "language": "en",
        "flesch_reading_ease": float(sc["flesch_reading_ease"]),
        "flesch_kincaid_grade": float(sc["flesch_kincaid_grade"]),
        "gunning_fog": float(sc["gunning_fog"]),
        "smog_index": float(sc["smog_index"]),
        "method": "native-heuristic-syllables",
    }
