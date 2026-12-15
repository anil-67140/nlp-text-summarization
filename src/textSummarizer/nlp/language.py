"""Language detection via langdetect (deterministic: seed 0)."""
from __future__ import annotations

from dataclasses import dataclass

MIN_RELIABLE_CHARS = 20  # heuristic: shorter inputs are flagged unreliable
MIN_RELIABLE_CONFIDENCE = 0.8


@dataclass
class LanguageResult:
    code: str  # ISO 639-1-ish code from langdetect, or "unknown"
    confidence: float
    reliable: bool


def detect_language(text: str) -> LanguageResult:
    stripped = text.strip()
    if not stripped:
        return LanguageResult("unknown", 0.0, False)
    try:
        from langdetect import DetectorFactory, detect_langs

        DetectorFactory.seed = 0
        best = detect_langs(stripped)[0]
    except Exception:  # noqa: BLE001 - LangDetectException or missing package
        return LanguageResult("unknown", 0.0, False)
    conf = float(best.prob)
    reliable = len(stripped) >= MIN_RELIABLE_CHARS and conf >= MIN_RELIABLE_CONFIDENCE
    return LanguageResult(str(best.lang), round(conf, 4), reliable)
