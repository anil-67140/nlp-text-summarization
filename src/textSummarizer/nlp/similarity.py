"""Semantic similarity with an injectable embedder; TF-IDF cosine fallback (with warning) otherwise."""
from __future__ import annotations

from collections.abc import Callable

import numpy as np

from textSummarizer.summarization.extractive._text import (
    cosine_matrix,
    filter_terms,
    term_matrix,
    tfidf,
    tokenize,
)
from textSummarizer.utils.logging import get_logger

log = get_logger("nlp.similarity")
Embedder = Callable[[list[str]], np.ndarray]
FALLBACK_WARNING = "embedding fallback: TF-IDF vectors"


def embed_or_tfidf(texts: list[str], embedder: Embedder | None) -> tuple[np.ndarray, list[str]]:
    """Return (matrix, warnings). Uses ``embedder`` when given and valid; otherwise dense TF-IDF vectors."""
    warnings: list[str] = []
    if embedder is not None:
        try:
            m = np.asarray(embedder(list(texts)), dtype=float)
            if m.ndim == 2 and m.shape[0] == len(texts):
                return m, warnings
            warnings.append("embedder returned an unexpected shape")
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"embedder failed ({type(exc).__name__})")
    warnings.append(FALLBACK_WARNING)
    log.warning(FALLBACK_WARNING)
    tm = term_matrix(filter_terms([tokenize(t) for t in texts], df_cutoff=1.0))
    return tfidf(tm).toarray(), warnings


def pairwise_similarity(texts: list[str], embedder: Embedder | None = None) -> np.ndarray:
    """Dense (n x n) cosine matrix with 1.0 on the diagonal for non-empty rows. TF-IDF is fit on ``texts``."""
    if not texts:
        return np.zeros((0, 0))
    m, _ = embed_or_tfidf(texts, embedder)
    s = cosine_matrix(m, zero_diagonal=False)
    return s


def semantic_similarity(a: str, b: str, embedder: Embedder | None = None) -> float:
    """Cosine similarity of two texts. Without an embedder this is lexical (TF-IDF over the two texts)."""
    return float(pairwise_similarity([a, b], embedder)[0, 1])
