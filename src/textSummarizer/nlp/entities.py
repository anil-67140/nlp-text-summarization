"""Entity extraction: spaCy only when importable WITH an installed model, else regex heuristics."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from textSummarizer.utils.logging import get_logger

log = get_logger("nlp.entities")


@dataclass
class Entity:
    text: str
    label: str
    start: int
    end: int
    source: str  # "spacy" | "heuristic"


_MONTHS = (r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|"
           r"Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)")
_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("EMAIL", re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")),
    ("URL", re.compile(r"\bhttps?://[^\s<>\"')]+|\bwww\.[^\s<>\"')]+")),
    ("MONEY", re.compile(r"(?:[$€£¥]\s?\d[\d,]*(?:\.\d+)?"
                         r"(?:\s?(?:million|billion|trillion|thousand|[kKmMbB]n?)\b)?"
                         r"|\b\d[\d,]*(?:\.\d+)?\s?(?:USD|EUR|GBP|dollars|euros|pounds|rupees|PKR)\b)")),
    ("PERCENT", re.compile(r"\b\d+(?:\.\d+)?\s?(?:%|percent\b|per cent\b)")),
    ("DATE", re.compile(rf"\b(?:\d{{4}}-\d{{2}}-\d{{2}}|\d{{1,2}}/\d{{1,2}}/\d{{2,4}}|"
                        rf"{_MONTHS}\.? \d{{1,2}}(?:st|nd|rd|th)?(?:,? \d{{4}})?|"
                        rf"\d{{1,2}}(?:st|nd|rd|th)? {_MONTHS}\.?(?:,? \d{{4}})?|{_MONTHS},? \d{{4}})\b")),
    ("TIME", re.compile(r"\b(?:[01]?\d|2[0-3]):[0-5]\d(?::[0-5]\d)?(?:\s?[AaPp]\.?[Mm]\.?)?"
                        r"|\b\d{1,2}\s?[AaPp][Mm]\b")),
    ("NUMBER", re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?\b")),
]
_CAP_SEQ = re.compile(r"\b(?:[A-Z][a-z]+|[A-Z]{2,})"
                      r"(?:\s+(?:of|de|van|von|and\s+(?=[A-Z]))?\s*(?:[A-Z][a-z]+|[A-Z]{2,}))*\b")
_SENT_STARTERS = frozenset("The A An This That These Those It He She They We I In On At For But And Or If "
                           "When While As After Before However Although Our Their His Her Its".split())
_ORG_HINT = re.compile(r"\b(?:Inc|Ltd|Corp|Corporation|Company|University|Institute|Bank|Agency|Council|"
                       r"Association|Group|Ministry|Department|Foundation|Committee)\b")
_nlp_cache: dict[str, Any] = {}


def _load_spacy() -> Any | None:
    if "nlp" in _nlp_cache:
        return _nlp_cache["nlp"]
    nlp = None
    try:
        import spacy

        for name in ("en_core_web_sm", "en_core_web_md", "en_core_web_lg"):
            try:
                nlp = spacy.load(name)
                break
            except Exception as exc:  # noqa: BLE001 - model missing
                log.debug("spaCy model %s unavailable: %s", name, type(exc).__name__)
    except Exception:  # noqa: BLE001 - spaCy not importable
        nlp = None
    _nlp_cache["nlp"] = nlp
    return nlp


def _overlaps(a: tuple[int, int], taken: list[tuple[int, int]]) -> bool:
    return any(a[0] < e and s < a[1] for s, e in taken)


def _heuristic(text: str) -> list[Entity]:
    out: list[Entity] = []
    taken: list[tuple[int, int]] = []
    for label, pat in _PATTERNS:
        for m in pat.finditer(text):
            span = (m.start(), m.end())
            if not _overlaps(span, taken):
                taken.append(span)
                out.append(Entity(m.group(), label, span[0], span[1], "heuristic"))
    for m in _CAP_SEQ.finditer(text):
        words = list(re.finditer(r"\S+", m.group()))
        while words and words[0].group() in _SENT_STARTERS:
            words.pop(0)
        if not words:
            continue
        s, e = m.start() + words[0].start(), m.start() + words[-1].end()
        before = text[:s].rstrip()
        if len(words) == 1 and (not before or before[-1] in ".!?"):
            continue  # a lone capitalised word at a sentence start is too ambiguous
        if _overlaps((s, e), taken):
            continue
        taken.append((s, e))
        label = "ORG_CANDIDATE" if _ORG_HINT.search(text[s:e]) else "PROPER_NOUN_CANDIDATE"
        out.append(Entity(text[s:e], label, s, e, "heuristic"))
    return sorted(out, key=lambda x: (x.start, x.end))


def extract_entities(text: str) -> list[Entity]:
    """Entities with offsets into ``text``. Heuristic ``*_CANDIDATE`` labels are unverified guesses."""
    if not text.strip():
        return []
    nlp = _load_spacy()
    if nlp is not None:
        try:
            return [Entity(e.text, e.label_, e.start_char, e.end_char, "spacy") for e in nlp(text).ents]
        except Exception as exc:  # noqa: BLE001
            log.warning("spaCy entity extraction failed (%s); using heuristics", type(exc).__name__)
    return _heuristic(text)
