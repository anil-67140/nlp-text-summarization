"""Source traceability: which source passages support each summary sentence, and safe highlighting."""
from __future__ import annotations

import html
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from textSummarizer.core.types import Document, SourceRef
from textSummarizer.preprocessing.sentences import split_sentences
from textSummarizer.summarization.extractive._text import (
    cosine_matrix,
    filter_terms,
    term_matrix,
    tfidf,
    tokenize,
)

# TF-IDF cosine of a summary sentence against its best source sentence. 0.25 is a conservative, UNTUNED default:
# lexical overlap is a weak proxy for entailment (paraphrases score low; copied-but-wrong claims score high).
DEFAULT_THRESHOLD = 0.25
Embedder = Callable[[list[str]], np.ndarray]


@dataclass
class Alignment:
    summary_sentence: str
    supports: list[SourceRef] = field(default_factory=list)
    best_score: float = 0.0
    supported: bool = False


def align_summary_to_source(summary: str, document: Document, embedder: Embedder | None = None,
                            threshold: float = DEFAULT_THRESHOLD, top_n: int = 2) -> list[Alignment]:
    """Lexical/embedding alignment only — NOT a factuality check. Unsupported sentences are flagged and carry no
    citation; page is None when the source has no real pages."""
    s_sents, d_sents = split_sentences(summary), split_sentences(document.text)
    if not s_sents or not d_sents:
        return [Alignment(s.text) for s in s_sents]
    texts = [s.text for s in s_sents] + [d.text for d in d_sents]
    if embedder is not None:
        v = np.asarray(embedder(texts), dtype=float)
    else:
        v = tfidf(term_matrix(filter_terms([tokenize(t) for t in texts]))).toarray()
    sim = cosine_matrix(v, zero_diagonal=False)[: len(s_sents), len(s_sents):]
    out = []
    for i, s in enumerate(s_sents):
        order = np.argsort(-sim[i], kind="stable")[:top_n]
        best = float(sim[i, order[0]])
        refs = [SourceRef(document.doc_id, d_sents[j].text, d_sents[j].start, d_sents[j].end,
                          document.page_at(d_sents[j].start), float(sim[i, j]))
                for j in order if sim[i, j] >= threshold]
        out.append(Alignment(s.text, refs, best, bool(refs)))
    return out


def important_sentences(document: Document, k: int = 5) -> list[SourceRef]:
    import textSummarizer.summarization.extractive  # noqa: F401
    from textSummarizer.core.types import SummaryOptions
    from textSummarizer.summarization.base import create

    n = len(split_sentences(document.text))
    r = create("textrank").summarize(document, SummaryOptions(max_words=max(30, 40 * k)))
    refs = sorted(r.sources, key=lambda s: -(s.score or 0))[:k]
    _ = n
    return sorted(refs, key=lambda s: s.start_char)


def highlight_html(document: Document, spans: list[SourceRef]) -> str:
    """HTML-escaped document text with <mark> around the given spans (overlaps merged). XSS-safe."""
    text = document.text
    merged: list[list[int]] = []
    for s in sorted(spans, key=lambda s: s.start_char):
        a, b = max(0, s.start_char), min(len(text), s.end_char)
        if b <= a:
            continue
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    out, pos = [], 0
    for a, b in merged:
        out.append(html.escape(text[pos:a]))
        out.append("<mark>" + html.escape(text[a:b]) + "</mark>")
        pos = b
    out.append(html.escape(text[pos:]))
    return "".join(out).replace("\n", "<br>")
