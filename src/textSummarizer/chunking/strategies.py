"""The five chunking strategies. Each returns (spans, warnings); spans index into the original text."""
from __future__ import annotations

import re
from collections.abc import Callable

import numpy as np

from textSummarizer.chunking._core import (
    Counter,
    Span,
    char_pieces,
    expand_oversize,
    pack,
    trim_span,
    word_spans,
)
from textSummarizer.preprocessing.sentences import Sentence, split_sentences

Embedder = Callable[[list[str]], np.ndarray]

RECURSIVE_SEPARATORS = ("\n\n", "\n", ". ", " ", "")
SEMANTIC_WINDOW = 3  # sentences on each side of a candidate boundary
SEMANTIC_PERCENTILE = 25.0  # boundaries where similarity is below this percentile of all gaps
SEMANTIC_MIN_SEGMENT_FRACTION = 0.25  # segments smaller than this fraction of max_tokens are merged
_WORD_RE = re.compile(r"(?u)\b\w+\b")
_PARA_SPLIT = re.compile(r"\n[ \t]*\n+")


def token_strategy(text: str, mx: int, ov: int, counter: Counter) -> list[Span]:
    units: list[Span] = []
    for ws, we in word_spans(text):
        units.extend(expand_oversize(text, (ws, we), mx, counter))
    return pack(units, text, mx, ov, counter)


def sentence_units(sentences: list[Sentence], text: str, mx: int, counter: Counter) -> list[Span]:
    units: list[Span] = []
    for s in sentences:
        units.extend(expand_oversize(text, (s.start, s.end), mx, counter))
    return units


def sentence_strategy(text: str, sentences: list[Sentence], mx: int, ov: int, counter: Counter) -> list[Span]:
    return pack(sentence_units(sentences, text, mx, counter), text, mx, ov, counter)


def paragraph_spans(text: str) -> list[Span]:
    spans: list[Span] = []
    pos = 0
    for m in _PARA_SPLIT.finditer(text):
        t = trim_span(text, pos, m.start())
        if t:
            spans.append(t)
        pos = m.end()
    t = trim_span(text, pos, len(text))
    if t:
        spans.append(t)
    return spans


def paragraph_strategy(text: str, mx: int, ov: int, counter: Counter) -> list[Span]:
    units: list[Span] = []
    for ps, pe in paragraph_spans(text):
        if counter(text[ps:pe]) <= mx:
            units.append((ps, pe))
            continue
        # Paragraph larger than max_tokens: fall back to whole-sentence units.
        sents = [Sentence(text[ps + s.start:ps + s.end], ps + s.start, ps + s.end)
                 for s in split_sentences(text[ps:pe])]
        units.extend(sentence_units(sents, text, mx, counter))
    return pack(units, text, mx, ov, counter)


def _split_by(text: str, s: int, e: int, sep: str) -> list[Span]:
    out: list[Span] = []
    pos = s
    while True:
        idx = text.find(sep, pos, e)
        if idx < 0:
            break
        end_piece = idx + 1 if sep == ". " else idx  # keep the full stop with its sentence
        t = trim_span(text, pos, end_piece)
        if t:
            out.append(t)
        pos = idx + len(sep)
    t = trim_span(text, pos, e)
    if t:
        out.append(t)
    return out


def _recursive(text: str, s: int, e: int, k: int, mx: int, ov: int, counter: Counter) -> list[Span]:
    if counter(text[s:e]) <= mx:
        return [(s, e)]
    sep = RECURSIVE_SEPARATORS[k]
    if sep == "":
        return char_pieces(text, s, e, mx, counter)
    pieces = _split_by(text, s, e, sep)
    if len(pieces) <= 1:  # separator absent: try the next one on the same region
        return _recursive(text, s, e, k + 1, mx, ov, counter)
    out: list[Span] = []
    buf: list[Span] = []

    def flush() -> None:
        if buf:
            out.extend(pack(list(buf), text, mx, ov, counter))
            buf.clear()

    for ps, pe in pieces:
        if counter(text[ps:pe]) <= mx:
            buf.append((ps, pe))
        else:
            flush()
            out.extend(_recursive(text, ps, pe, k + 1, mx, ov, counter))
    flush()
    return out


def recursive_strategy(text: str, mx: int, ov: int, counter: Counter) -> list[Span]:
    t = trim_span(text, 0, len(text))
    return _recursive(text, t[0], t[1], 0, mx, ov, counter) if t else []


def _tfidf_vectors(sents: list[str]) -> np.ndarray:
    """Documented fallback embedding: TF-IDF fitted on the document's own sentences.
    Word unigrams for space-delimited text; character 1-3-grams when sentences have < 3 words on average
    (CJK etc.). This measures lexical overlap only, not semantics."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    avg_words = sum(len(x.split()) for x in sents) / max(1, len(sents))
    attempts = []
    if avg_words >= 3:
        word_kw: dict[str, object] = {"analyzer": "word", "lowercase": True, "sublinear_tf": True}
        word_kw["token_pattern"] = _WORD_RE.pattern  # noqa: S105
        attempts.append(word_kw)
    attempts.append(dict(analyzer="char_wb", ngram_range=(1, 3), lowercase=True, sublinear_tf=True))
    last: Exception | None = None
    for kw in attempts:
        try:
            return np.asarray(TfidfVectorizer(**kw).fit_transform(sents).todense(), dtype=np.float64)
        except ValueError as exc:  # empty vocabulary
            last = exc
    raise ValueError(f"TF-IDF fallback failed: {last}")


def semantic_breaks(sents: list[str], embedder: Embedder | None, warnings: list[str]) -> set[int]:
    """Sentence indices that start a new semantic segment (percentile threshold on window similarity)."""
    n = len(sents)
    if n < 2:
        return set()
    vecs: np.ndarray | None = None
    if embedder is not None:
        try:
            vecs = np.asarray(embedder(sents), dtype=np.float64)
            if vecs.ndim != 2 or vecs.shape[0] != n:
                raise ValueError(f"embedder returned shape {vecs.shape}, expected ({n}, d)")
        except Exception as exc:
            warnings.append(f"Embedder failed ({type(exc).__name__}: {exc}); used TF-IDF fallback instead.")
            vecs = None
    if vecs is None:
        if embedder is None:
            warnings.append("No embedder supplied: semantic boundaries use a TF-IDF lexical fallback.")
        try:
            vecs = _tfidf_vectors(sents)
        except ValueError as exc:
            warnings.append(f"{exc}; no semantic boundaries could be detected.")
            return set()
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    vecs = vecs / np.where(norms == 0, 1.0, norms)
    w = SEMANTIC_WINDOW
    sims = np.empty(n - 1)
    for g in range(n - 1):  # gap between sentence g and g+1
        a = vecs[max(0, g - w + 1):g + 1].mean(axis=0)
        b = vecs[g + 1:g + 1 + w].mean(axis=0)
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        sims[g] = 0.0 if na == 0 or nb == 0 else float(a @ b / (na * nb))
    thr = np.percentile(sims, SEMANTIC_PERCENTILE)
    return {g + 1 for g in range(n - 1) if sims[g] < thr}


def semantic_strategy(
    text: str, sentences: list[Sentence], mx: int, ov: int, counter: Counter,
    embedder: Embedder | None, warnings: list[str],
) -> list[Span]:
    if not sentences:
        return []
    breaks = semantic_breaks([s.text for s in sentences], embedder, warnings)
    # Map sentence-level breaks onto expanded units (oversize sentences become several units).
    units: list[Span] = []
    unit_breaks: set[int] = set()
    for idx, s in enumerate(sentences):
        if idx in breaks:
            unit_breaks.add(len(units))
        units.extend(expand_oversize(text, (s.start, s.end), mx, counter))
    # A segment smaller than SEMANTIC_MIN_SEGMENT_FRACTION * max_tokens is merged into the following one.
    kept: set[int] = set()
    seg_start = 0
    for b in sorted(unit_breaks):
        if counter(text[units[seg_start][0]:units[b - 1][1]]) >= mx * SEMANTIC_MIN_SEGMENT_FRACTION:
            kept.add(b)
            seg_start = b
    return pack(units, text, mx, ov, counter, forced_breaks=kept)
