"""Native English readability formulas (no corpus downloads, so they work offline and in Docker).

Syllables are counted with a vowel-group heuristic, so scores are *approximate* (typically within a few
points of dictionary-based tools) and only meaningful for English prose of reasonable length."""
from __future__ import annotations

import math
import re

_WORD = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)?")
_SENT = re.compile(r"[.!?]+(?:\s|$)")
_VOWELS = re.compile(r"[aeiouy]+")


def count_syllables(word: str) -> int:
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return 0
    if len(w) <= 3:
        return 1
    w = re.sub(r"(?:[^laeiouy]es|ed|[^laeiouy]e)$", "", w) or w
    w = re.sub(r"^y", "", w)
    return max(1, len(_VOWELS.findall(w)))


def readability_scores(text: str) -> dict[str, float]:
    words = _WORD.findall(text)
    n_words = len(words)
    sentences = max(1, len(_SENT.findall(text)) or 1)
    if n_words == 0:
        raise ValueError("no words to score")
    syl = [count_syllables(w) for w in words]
    n_syl = sum(syl)
    complex_words = sum(1 for s in syl if s >= 3)
    wps, spw = n_words / sentences, n_syl / n_words
    return {
        "flesch_reading_ease": 206.835 - 1.015 * wps - 84.6 * spw,
        "flesch_kincaid_grade": 0.39 * wps + 11.8 * spw - 15.59,
        "gunning_fog": 0.4 * (wps + 100.0 * complex_words / n_words),
        "smog_index": 1.043 * math.sqrt(complex_words * (30.0 / sentences)) + 3.1291,
    }
