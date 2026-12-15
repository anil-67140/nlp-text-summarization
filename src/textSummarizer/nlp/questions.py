"""Rule-based question generation (heuristic templates) with an optional generator hook."""
from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

from textSummarizer.nlp.entities import extract_entities
from textSummarizer.nlp.keywords import extract_keyphrases
from textSummarizer.preprocessing.sentences import split_sentences
from textSummarizer.utils.logging import get_logger

log = get_logger("nlp.questions")
METHOD_NOTE = "rule-based templates (heuristic); questions are suggestions, answers are not verified"


@dataclass
class GeneratedQuestion:
    question: str
    source_sentence: str
    method: str  # "rule-based" | "generator"
    note: str = METHOD_NOTE


_DEF = re.compile(r"^(?P<subj>[A-Z][\w\- ]{1,50}?) (?:is|are) (?:a|an|the) (?P<rest>.{5,})$")


Generator = Callable[[str, int], list[str]]


def generate_questions(text: str, n: int = 5, generator: Generator | None = None) -> list[GeneratedQuestion]:
    """``generator(text, n) -> list[str]`` takes precedence; failures fall back to rules."""
    if n < 1 or not text.strip():
        return []
    if generator is not None:
        try:
            qs = [q.strip() for q in generator(text, n) if isinstance(q, str) and q.strip()][:n]
            if qs:
                note = "produced by the injected generator; unverified"
                return [GeneratedQuestion(q, "", "generator", note) for q in qs]
        except Exception as exc:  # noqa: BLE001
            log.warning("question generator failed: %s", type(exc).__name__)
    out: list[GeneratedQuestion] = []
    seen: set[str] = set()

    def add(q: str, src: str) -> None:
        if q not in seen and len(out) < n:
            seen.add(q)
            out.append(GeneratedQuestion(q, src, "rule-based"))

    for s in split_sentences(text):
        t = s.text.strip().rstrip(".")
        if not 25 <= len(t) <= 250:
            continue
        m = _DEF.match(t)
        if m:
            add(f"What is {m.group('subj').strip()}?", s.text)
            continue
        ents = extract_entities(s.text)
        kinds = {e.label for e in ents}
        if "DATE" in kinds:
            add(f"When did this happen: {t[:120]}?", s.text)
        elif "MONEY" in kinds or "PERCENT" in kinds:
            add(f"What figure is reported in: \"{t[:100]}\"?", s.text)
    for kp in extract_keyphrases(text, top_k=n * 2):
        if len(out) >= n:
            break
        src = next((s.text for s in split_sentences(text) if kp.term in s.text.lower()), "")
        add(f"What does the document say about {kp.term}?", src)
    return out[:n]
