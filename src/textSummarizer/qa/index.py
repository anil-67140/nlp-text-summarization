"""Retrieval index over ingested documents: native BM25, optionally fused with embedding similarity."""
from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from textSummarizer.chunking import chunk_document
from textSummarizer.core.types import Document

Embedder = Callable[[list[str]], np.ndarray]
_TOK = re.compile(r"\w+", re.UNICODE)
RRF_K = 60


@dataclass(frozen=True)
class Passage:
    doc_id: str
    doc_name: str
    text: str
    start_char: int  # offsets into Document.text
    end_char: int
    page: int | None
    score: float


def _tokens(text: str) -> list[str]:
    return [t.lower() for t in _TOK.findall(text)]


class DocumentIndex:
    def __init__(self, passages: list[Passage], embedder: Embedder | None = None, k1: float = 1.5, b: float = 0.75):
        self.passages, self.embedder, self.k1, self.b = passages, embedder, k1, b
        self._toks = [_tokens(p.text) for p in passages]
        self._tf = [Counter(t) for t in self._toks]
        self._len = np.array([len(t) for t in self._toks], dtype=float)
        self._avg = float(self._len.mean()) if len(self._len) else 0.0
        df: Counter[str] = Counter()
        for tf in self._tf:
            df.update(tf.keys())
        n = len(passages)
        self._idf = {w: math.log(1 + (n - d + 0.5) / (d + 0.5)) for w, d in df.items()}
        self._vecs = None
        if embedder is not None and passages:
            v = np.asarray(embedder([p.text for p in passages]), dtype=float)
            norms = np.linalg.norm(v, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            self._vecs = v / norms

    @classmethod
    def build(cls, documents: list[Document], chunk_tokens: int = 200, overlap_tokens: int = 40,
              embedder: Embedder | None = None) -> DocumentIndex:
        passages = []
        for d in documents:
            for c in chunk_document(d, strategy="sentence", max_tokens=chunk_tokens, overlap_tokens=overlap_tokens):
                passages.append(Passage(d.doc_id, d.name, c.text, c.start_char, c.end_char, c.page_start, 0.0))
        return cls(passages, embedder)

    def _bm25(self, query: str) -> np.ndarray:
        q = _tokens(query)
        scores = np.zeros(len(self.passages))
        for i, tf in enumerate(self._tf):
            denom_norm = self.k1 * (1 - self.b + self.b * self._len[i] / (self._avg or 1.0))
            for w in set(q):
                f = tf.get(w, 0)
                if f:
                    scores[i] += self._idf.get(w, 0.0) * f * (self.k1 + 1) / (f + denom_norm)
        return scores

    def search(self, query: str, k: int = 5) -> list[Passage]:
        if not self.passages:
            return []
        bm = self._bm25(query)
        if self._vecs is None:
            order = np.argsort(-bm, kind="stable")[:k]
            return [_with_score(self.passages[i], float(bm[i])) for i in order if bm[i] > 0]
        qv = np.asarray(self.embedder([query]), dtype=float)[0]  # type: ignore[misc]
        qv = qv / (np.linalg.norm(qv) or 1.0)
        dense = self._vecs @ qv
        rank_bm = {int(i): r for r, i in enumerate(np.argsort(-bm, kind="stable"))}
        rank_dn = {int(i): r for r, i in enumerate(np.argsort(-dense, kind="stable"))}
        fused = np.array([1 / (RRF_K + rank_bm[i]) + 1 / (RRF_K + rank_dn[i]) for i in range(len(self.passages))])
        order = np.argsort(-fused, kind="stable")[:k]
        return [_with_score(self.passages[i], float(fused[i])) for i in order if bm[i] > 0 or dense[i] > 0]


def _with_score(p: Passage, score: float) -> Passage:
    return Passage(p.doc_id, p.doc_name, p.text, p.start_char, p.end_char, p.page, score)
