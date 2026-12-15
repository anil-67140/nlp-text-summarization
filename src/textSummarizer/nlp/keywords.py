"""Keyword and keyphrase extraction (classical, offline, English-oriented stopword list)."""
from __future__ import annotations

import re
from dataclasses import dataclass

from textSummarizer.preprocessing.sentences import split_sentences
from textSummarizer.summarization.extractive._text import (
    STOPWORDS,
    filter_terms,
    term_matrix,
    tokenize,
)


@dataclass
class Keyword:
    term: str
    score: float
    method: str  # "tfidf-sentences" | "rake"


def extract_keywords(text: str, top_k: int = 10) -> list[Keyword]:
    """Top terms by (total count x smoothed IDF over sentences). A frequency heuristic, not semantic."""
    if not text.strip() or top_k < 1:
        return []
    sents = [s.text for s in split_sentences(text)] or [text]
    toks = filter_terms([tokenize(s) for s in sents])
    tm = term_matrix(toks)
    if not tm.vocab:
        return []
    import numpy as np

    n = len(sents)
    idf = np.log((1.0 + n) / (1.0 + tm.df)) + 1.0
    tf = np.asarray(tm.counts.sum(axis=0)).ravel()
    scores = tf * idf
    order = sorted(range(len(tm.vocab)), key=lambda i: (-scores[i], tm.vocab[i]))[:top_k]
    return [Keyword(tm.vocab[i], float(scores[i]), "tfidf-sentences") for i in order]


_SPLIT = re.compile(r"[^\w']+", re.UNICODE)


def extract_keyphrases(text: str, top_k: int = 10, max_words: int = 3) -> list[Keyword]:
    """RAKE-style keyphrases: runs of non-stopword words (<= ``max_words``) scored by degree/frequency."""
    if not text.strip() or top_k < 1:
        return []
    phrases: list[list[str]] = []
    for sent in split_sentences(text) or []:
        for clause in re.split(r"[,;:()\[\]\"“”–—]|\s-\s", sent.text):
            cur: list[str] = []
            for w in _SPLIT.split(clause.lower()):
                if not w:
                    continue
                if w in STOPWORDS or w.isdigit() or len(w) < 2:
                    if cur:
                        phrases.append(cur)
                    cur = []
                else:
                    cur.append(w)
            if cur:
                phrases.append(cur)
    freq: dict[str, int] = {}
    deg: dict[str, int] = {}
    for p in phrases:
        for w in p:
            freq[w] = freq.get(w, 0) + 1
            deg[w] = deg.get(w, 0) + len(p)
    scored: dict[str, float] = {}
    for p in phrases:
        if len(p) > max_words:
            continue
        scored[" ".join(p)] = sum(deg[w] / freq[w] for w in p)
    ranked = sorted(scored.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]
    return [Keyword(k, float(v), "rake") for k, v in ranked]
