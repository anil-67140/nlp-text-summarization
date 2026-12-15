"""Ten extractive sentence-ranking methods, implemented natively (numpy / scipy only).

No method here is "best": which one works depends on the document. Rough, *unmeasured* guidance:
position suits news-style text with a lead; textrank/lexrank suit longer single-topic prose; lsa/centroid
need at least a handful of sentences; frequency/tfidf are fast baselines; all are weak on dialogue.
Measured comparisons belong in the benchmark reports, never in these docstrings.
"""
from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable

import numpy as np

from textSummarizer.core.types import Document
from textSummarizer.preprocessing.sentences import Sentence
from textSummarizer.summarization.base import register
from textSummarizer.summarization.extractive._text import (
    cosine_matrix,
    cosine_to_vector,
    filter_terms,
    pagerank,
    term_matrix,
    tfidf,
    tokenize,
)
from textSummarizer.summarization.extractive.base import SentenceRankingSummarizer

Embedder = Callable[[list[str]], np.ndarray]


def _content_tokens(sentences: list[Sentence]) -> list[list[str]]:
    return filter_terms([tokenize(s.text) for s in sentences])


@register("frequency")
class FrequencySummarizer(SentenceRankingSummarizer):
    """Sum of normalised content-word frequencies per sentence, length-damped. Fast baseline; favours long
    sentences full of the document's most repeated words."""

    name = "frequency"

    def score_sentences(self, sentences: list[Sentence], document: Document) -> np.ndarray:
        toks = _content_tokens(sentences)
        freq = Counter(w for t in toks for w in t)
        if not freq:
            return np.zeros(len(sentences))
        top = max(freq.values())
        return np.array([sum(freq[w] / top for w in t) / math.sqrt(max(len(t), 1)) for t in toks])


@register("tfidf")
class TfidfSummarizer(SentenceRankingSummarizer):
    """Mean TF-IDF mass of a sentence's terms (sentences act as the 'documents'). Rewards distinctive terms;
    can over-reward sentences with rare names."""

    name = "tfidf"

    def score_sentences(self, sentences: list[Sentence], document: Document) -> np.ndarray:
        x = tfidf(term_matrix(_content_tokens(sentences)), normalize=False)
        nnz = np.maximum(np.diff(x.indptr), 1)
        return np.asarray(x.sum(axis=1)).ravel() / nnz


@register("textrank")
class TextRankSummarizer(SentenceRankingSummarizer):
    """TextRank (Mihalcea & Tarau, 2004): PageRank over a sentence cosine-similarity graph (damping 0.85).
    Works on single-topic prose; a graph with no edges degrades to equal scores (first sentences win ties)."""

    name = "textrank"

    def score_sentences(self, sentences: list[Sentence], document: Document) -> np.ndarray:
        sim = cosine_matrix(tfidf(term_matrix(_content_tokens(sentences))))
        return pagerank(sim, damping=0.85)


@register("lexrank")
class LexRankSummarizer(SentenceRankingSummarizer):
    """LexRank (Erkan & Radev, 2004). ``threshold=None`` -> continuous weights; a float -> thresholded
    (unweighted) graph. Similarity is IDF-modified cosine."""

    name = "lexrank"

    def __init__(self, threshold: float | None = None, redundancy_lambda: float | None = None) -> None:
        super().__init__(redundancy_lambda)
        self.threshold = threshold

    def score_sentences(self, sentences: list[Sentence], document: Document) -> np.ndarray:
        sim = cosine_matrix(tfidf(term_matrix(_content_tokens(sentences))), zero_diagonal=True)
        if self.threshold is not None:
            sim = (sim > self.threshold).astype(float)
        return pagerank(sim, damping=0.85)


@register("lsa")
class LSASummarizer(SentenceRankingSummarizer):
    """Latent semantic analysis, Steinberger-Jezek variant: sentence length in the top-k singular space.
    Needs a handful of sentences with shared vocabulary; tiny inputs fall back to TF-IDF norms."""

    name = "lsa"

    def __init__(self, n_topics: int = 3, redundancy_lambda: float | None = None) -> None:
        super().__init__(redundancy_lambda)
        self.n_topics = n_topics

    def score_sentences(self, sentences: list[Sentence], document: Document) -> np.ndarray:
        x = tfidf(term_matrix(_content_tokens(sentences)), normalize=False).toarray()
        if min(x.shape) < 2 or not x.any():
            self._warn("LSA input too small for SVD; used TF-IDF norms instead.")
            return np.linalg.norm(x, axis=1)
        u, s, _ = np.linalg.svd(x, full_matrices=False)  # x = u diag(s) vt ; sentences are rows
        k = max(1, min(self.n_topics, len(s)))
        return np.sqrt(((u[:, :k] * s[:k]) ** 2).sum(axis=1))


@register("luhn")
class LuhnSummarizer(SentenceRankingSummarizer):
    """Luhn (1958): significant words (mid-frequency content words) clustered within a gap limit;
    score = (significant words in best cluster)^2 / cluster span."""

    name = "luhn"

    def __init__(self, gap: int = 4, top_fraction: float = 0.2, redundancy_lambda: float | None = None) -> None:
        super().__init__(redundancy_lambda)
        self.gap, self.top_fraction = gap, top_fraction

    def score_sentences(self, sentences: list[Sentence], document: Document) -> np.ndarray:
        raw = [tokenize(s.text) for s in sentences]
        freq = Counter(w for t in filter_terms(raw) for w in t)
        if not freq:
            return np.zeros(len(sentences))
        k = max(1, int(len(freq) * self.top_fraction))
        sig = {w for w, _ in freq.most_common(k)}
        scores = []
        for toks in raw:
            pos = [i for i, w in enumerate(toks) if w in sig]
            best, start, prev, count = 0.0, None, None, 0
            for p in pos + [None]:
                if p is not None and prev is not None and p - prev <= self.gap:
                    prev, count = p, count + 1
                    continue
                if start is not None and prev is not None:
                    best = max(best, count**2 / (prev - start + 1))
                start, prev, count = p, p, 1
            scores.append(best)
        return np.array(scores)


@register("sumbasic")
class SumBasicSummarizer(SentenceRankingSummarizer):
    """SumBasic (Nenkova & Vanderwende): pick the sentence with the highest mean word probability, square the
    probabilities of its words to discourage repetition, repeat. Ranking is the pick order (higher = earlier)."""

    name = "sumbasic"

    def score_sentences(self, sentences: list[Sentence], document: Document) -> np.ndarray:
        toks = _content_tokens(sentences)
        counts = Counter(w for t in toks for w in t)
        total = sum(counts.values())
        if not total:
            return np.zeros(len(sentences))
        prob = {w: c / total for w, c in counts.items()}
        remaining, scores = set(range(len(sentences))), np.zeros(len(sentences))
        for rank in range(len(sentences)):
            best = max(remaining, key=lambda i: (np.mean([prob[w] for w in toks[i]]) if toks[i] else 0.0, -i))
            scores[best] = len(sentences) - rank
            remaining.discard(best)
            for w in set(toks[best]):
                prob[w] **= 2
        return scores


@register("position")
class PositionSummarizer(SentenceRankingSummarizer):
    """Lead bias: score decays with sentence index (``decay`` per sentence); optional boost for the first
    sentence of each known section. Suits news (inverted pyramid); poor for papers or narrative text."""

    name = "position"

    def __init__(self, decay: float = 0.92, section_boost: float = 0.5, redundancy_lambda: float | None = None) -> None:
        super().__init__(redundancy_lambda)
        self.decay, self.section_boost = decay, section_boost

    def score_sentences(self, sentences: list[Sentence], document: Document) -> np.ndarray:
        scores = np.array([self.decay**i for i in range(len(sentences))])
        for sec in document.metadata.get("sections", []) or []:
            for i, s in enumerate(sentences):
                if s.start >= sec["start_char"]:
                    scores[i] += self.section_boost
                    break
        return scores


@register("centroid")
class CentroidSummarizer(SentenceRankingSummarizer):
    """Centroid (Radev et al.): cosine similarity of each sentence to the TF-IDF centroid built from the
    ``top_terms`` highest-weight terms. Needs several sentences; favours on-topic, generic sentences."""

    name = "centroid"

    def __init__(self, top_terms: int = 20, redundancy_lambda: float | None = None) -> None:
        super().__init__(redundancy_lambda)
        self.top_terms = top_terms

    def score_sentences(self, sentences: list[Sentence], document: Document) -> np.ndarray:
        x = tfidf(term_matrix(_content_tokens(sentences)), normalize=False)
        centroid = np.asarray(x.sum(axis=0)).ravel()
        if centroid.size > self.top_terms:
            centroid[np.argsort(centroid)[:-self.top_terms]] = 0.0
        return cosine_to_vector(x, centroid)


@register("embedding")
class EmbeddingSummarizer(SentenceRankingSummarizer):
    """Centrality to the mean sentence embedding, with MMR redundancy reduction (default lambda 0.7).
    ``embedder(list[str]) -> (n, d)`` is injectable (e.g. sentence-transformers). Without one it falls back to
    TF-IDF vectors, which is NOT a semantic embedding, and says so in the result warnings."""

    name = "embedding"

    def __init__(self, embedder: Embedder | None = None, redundancy_lambda: float | None = 0.7) -> None:
        super().__init__(redundancy_lambda)
        self.embedder = embedder

    def _vectors(self, sentences: list[Sentence]) -> np.ndarray:
        if self.embedder is not None:
            return np.asarray(self.embedder([s.text for s in sentences]), dtype=float)
        self._warn("embedding fallback: TF-IDF vectors (not semantic embeddings)")
        return tfidf(term_matrix(_content_tokens(sentences))).toarray()

    def score_sentences(self, sentences: list[Sentence], document: Document) -> np.ndarray:
        vecs = self._vectors(sentences)
        return cosine_to_vector(vecs, vecs.mean(axis=0))

    def sentence_similarity(self, sentences: list[Sentence]) -> np.ndarray:
        return cosine_matrix(self._vectors(sentences))
