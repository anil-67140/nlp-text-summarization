"""Aggregate document insights. Each feature is isolated: one failing never blocks the others."""
from __future__ import annotations

from dataclasses import asdict, is_dataclass
from typing import Any

from textSummarizer.core.types import Document
from textSummarizer.nlp.classify import categorize
from textSummarizer.nlp.entities import extract_entities
from textSummarizer.nlp.keywords import extract_keyphrases, extract_keywords
from textSummarizer.nlp.language import detect_language
from textSummarizer.nlp.questions import generate_questions
from textSummarizer.nlp.readability import readability_scores
from textSummarizer.nlp.sentiment import analyze_sentiment
from textSummarizer.utils.logging import get_logger

log = get_logger("nlp.insights")

FEATURES: dict[str, Any] = {
    "language": lambda t: detect_language(t),
    "keywords": lambda t: extract_keywords(t),
    "keyphrases": lambda t: extract_keyphrases(t),
    "entities": lambda t: extract_entities(t),
    "sentiment": lambda t: analyze_sentiment(t),
    "readability": lambda t: readability_scores(t),
    "category": lambda t: categorize(t),
    "questions": lambda t: generate_questions(t),
}


def _plain(v: Any) -> Any:
    if is_dataclass(v) and not isinstance(v, type):
        return asdict(v)
    if isinstance(v, list):
        return [_plain(x) for x in v]
    return v


def document_insights(doc: Document, features: list[str] | None = None) -> dict[str, Any]:
    """Return ``{feature: result}``; a failing (or unknown) feature becomes ``{"error": <ExceptionType>}``.
    Never logs document text and never includes it in error messages."""
    text = doc.text
    out: dict[str, Any] = {}
    for name in (features if features is not None else list(FEATURES)):
        fn = FEATURES.get(name)
        if fn is None:
            out[name] = {"error": f"unknown feature {name!r}"}
            continue
        try:
            out[name] = _plain(fn(text))
        except Exception as exc:  # noqa: BLE001
            log.warning("insight %s failed: %s", name, type(exc).__name__)
            out[name] = {"error": type(exc).__name__}
    return out
