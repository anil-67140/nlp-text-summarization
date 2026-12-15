"""Sentiment: a tiny hand-written English lexicon baseline (APPROXIMATE) plus a classifier hook."""
from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

_POS = frozenset("""good great excellent positive success successful improve improved improvement benefit
gain gains growth strong happy love best better win won progress effective reliable safe helpful
efficient promising advantage optimistic praise recovery""".split())
_NEG = frozenset("""bad poor terrible negative failure failed fail decline declined loss losses weak sad hate
worst worse problem problems risk risks crisis harm harmful danger dangerous fraud unsafe broken delay
delays concern concerns threat threats damage cut cuts drop fell lawsuit""".split())
_NEGATORS = frozenset({"not", "no", "never", "n't", "without", "hardly"})
NEUTRAL_BAND = 0.05  # |score| below this is labelled neutral (arbitrary heuristic threshold)

LEXICON_NOTE = ("approximate: small hand-written English-only lexicon with simple negation handling; "
                "not a trained model and not reliable for other languages, sarcasm or domain jargon")


@dataclass
class SentimentResult:
    label: str  # "positive" | "negative" | "neutral"
    score: float  # in [-1, 1]
    method: str  # "lexicon-baseline" | "classifier"
    note: str = LEXICON_NOTE
    positive_hits: int = 0
    negative_hits: int = 0


Classifier = Callable[[str], tuple[str, float]]


def analyze_sentiment(text: str, classifier: Classifier | None = None) -> SentimentResult:
    """``classifier(text) -> (label, score in [-1, 1])`` replaces the lexicon when supplied; if it raises,
    the lexicon baseline is used and the note says so."""
    note = LEXICON_NOTE
    if classifier is not None:
        try:
            label, score = classifier(text)
            return SentimentResult(str(label), max(-1.0, min(1.0, float(score))), "classifier",
                                   "score from the injected classifier")
        except Exception as exc:  # noqa: BLE001
            note = f"classifier failed ({type(exc).__name__}); fell back to the baseline. {LEXICON_NOTE}"
    words = re.findall(r"[a-z']+", text.lower())
    pos = neg = 0
    for i, w in enumerate(words):
        w = w.replace("'", "")
        polarity = 1 if w in _POS else -1 if w in _NEG else 0
        if not polarity:
            continue
        if any(p in _NEGATORS or p.endswith("nt") for p in words[max(0, i - 2):i]):
            polarity = -polarity
        pos += polarity > 0
        neg += polarity < 0
    total = pos + neg
    score = (pos - neg) / total if total else 0.0
    # shrink toward 0 when there is little evidence so a single word does not read as +-1
    score *= total / (total + 2)
    label = "positive" if score > NEUTRAL_BAND else "negative" if score < -NEUTRAL_BAND else "neutral"
    return SentimentResult(label, round(score, 4), "lexicon-baseline", note, pos, neg)
