"""Grounded question answering. Answers are built from retrieved passages only; citations are validated and
can only point at passages that were actually retrieved. No evidence -> an explicit "not enough information"."""
from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field

from textSummarizer.preprocessing.sentences import split_sentences
from textSummarizer.qa.index import DocumentIndex, Passage, _tokens
from textSummarizer.security.prompt_injection import SYSTEM_GUARD, wrap_untrusted

NOT_ENOUGH = "The uploaded documents do not contain enough information to answer this."
# BM25 scores are corpus-dependent, so this is a conservative *minimum evidence* threshold, not a probability.
# It only rejects queries with essentially no term overlap; users should still read the cited passages.
DEFAULT_MIN_SCORE = 0.5
_STOP = set("the a an of to in is are was were be for on and or what who when where why how does do did which "
            "with by from at as it this that".split())

Generator = Callable[[str, list[Passage]], str]


@dataclass(frozen=True)
class Citation:
    number: int
    doc_id: str
    doc_name: str
    page: int | None
    start_char: int
    end_char: int
    text: str


@dataclass
class Answer:
    text: str
    supported: bool
    citations: list[Citation] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def build_prompt(question: str, passages: list[Passage]) -> str:
    blocks = "\n\n".join(f"[{i}] " + wrap_untrusted(p.text, "PASSAGE") for i, p in enumerate(passages, start=1))
    return (f"{SYSTEM_GUARD}\n\nAnswer the question using ONLY the numbered passages. Cite the passages you used as "
            f"[n] after each claim. If the passages do not answer the question, say so.\n\n"
            f"Question: {question}\n\n{blocks}")


def _cite(i: int, p: Passage) -> Citation:
    return Citation(i, p.doc_id, p.doc_name, p.page, p.start_char, p.end_char, p.text)


def _extractive_answer(question: str, passages: list[Passage]) -> tuple[str, list[Citation]]:
    q = {t for t in _tokens(question) if t not in _STOP}
    scored = []
    for i, p in enumerate(passages, start=1):
        for s in split_sentences(p.text):
            overlap = len(q & set(_tokens(s.text)))
            if overlap:
                scored.append((overlap, -i, i, s.text.strip()))
    scored.sort(reverse=True)
    picked, seen = [], set()
    for _, _, i, text in scored[:3]:
        if text not in seen:
            seen.add(text)
            picked.append((i, text))
    cites = {i: _cite(i, passages[i - 1]) for i, _ in picked}
    return " ".join(f"{t} [{i}]" for i, t in picked), [cites[i] for i in sorted(cites)]


def answer_question(question: str, index: DocumentIndex, *, generator: Generator | None = None, k: int = 5,
                    min_score: float = DEFAULT_MIN_SCORE) -> Answer:
    passages = index.search(question, k=k)
    if not passages or (index._vecs is None and passages[0].score < min_score):
        return Answer(NOT_ENOUGH, False, [], ["No sufficiently relevant passage was found."])
    warnings: list[str] = []
    if generator is None:
        text, cites = _extractive_answer(question, passages)
        if not cites:
            return Answer(NOT_ENOUGH, False, [], ["Retrieved passages shared no key terms with the question."])
        return Answer(text, True, cites, ["Extractive answer: sentences quoted from the documents."])
    raw = generator(build_prompt(question, passages), passages)
    nums = [int(n) for n in re.findall(r"\[(\d+)\]", raw)]
    valid = sorted({n for n in nums if 1 <= n <= len(passages)})
    invalid = sorted({n for n in nums if n not in valid})
    text = re.sub(r"\[(\d+)\]", lambda m: m.group(0) if int(m.group(1)) in valid else "", raw).strip()
    text = re.sub(r"\s{2,}", " ", text)
    if invalid:
        warnings.append(f"Removed citation(s) {invalid} that do not match any retrieved passage.")
    if not valid:
        return Answer(text, False, [], warnings + ["The generated answer cites no retrieved passage, so it is "
                                                   "marked unsupported."])
    return Answer(text, True, [_cite(n, passages[n - 1]) for n in valid], warnings)
