"""Small dependency-free text helpers shared by the evaluation metrics.

Sentence splitting is a regex heuristic (no NLTK corpora are required); it can mis-split on
abbreviations such as "Dr." and that limitation applies to every sentence-level metric.
"""

from __future__ import annotations

import math
import re
from collections import Counter

_SENT_SPLIT = re.compile(r"(?<=[.!?])[\"')\]]*\s+(?=[\"'(\[]*[A-Z0-9])")
_WORD = re.compile(r"[A-Za-z0-9]+(?:['’][A-Za-z]+)?")
NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?")

STOPWORDS: frozenset[str] = frozenset(
    """
    a about above after again against all also am an and any are as at be because been before being
    below between both but by can could did do does doing down during each few for from further had
    has have having he her here hers herself him himself his how i if in into is it its itself just
    me more most my myself no nor not of off on once only or other our ours ourselves out over own
    same she should so some such than that the their theirs them themselves then there these they
    this those through to too under until up very was we were what when where which while who whom
    why will with would you your yours yourself yourselves said says one two may might must shall
    """.split()
)


def split_sentences(text: str) -> list[str]:
    """Split on newlines, then on sentence-final punctuation followed by a capital/digit."""
    out: list[str] = []
    for block in re.split(r"\n+", text.strip()):
        block = block.strip()
        if not block:
            continue
        out.extend(s.strip() for s in _SENT_SPLIT.split(block) if s.strip())
    return out


def words(text: str) -> list[str]:
    return _WORD.findall(text)


def lower_words(text: str) -> list[str]:
    return [w.lower() for w in words(text)]


def norm_token(tok: str) -> str:
    tok = tok.lower()
    return tok[:-1] if len(tok) > 4 and tok.endswith("s") else tok


def content_tokens(text: str) -> list[str]:
    """Normalised alphabetic non-stopword tokens of length >= 3."""
    return [norm_token(w) for w in lower_words(text) if w.isalpha() and len(w) >= 3 and w not in STOPWORDS]


def norm_number(tok: str) -> str:
    return tok.replace(",", "").rstrip(".")


def bow_cosine(a: Counter[str], b: Counter[str]) -> float:
    if not a or not b:
        return 0.0
    dot = sum(v * b.get(k, 0) for k, v in a.items())
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb) if na and nb else 0.0


def sentence_cosine(s1: str, s2: str) -> float:
    return bow_cosine(Counter(lower_words(s1)), Counter(lower_words(s2)))
