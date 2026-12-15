"""Shared text helpers for the extractive summarizers: tokenisation, stopwords, sparse TF-IDF, PageRank.

Everything here is deterministic and offline. Stopword handling is a heuristic: a built-in English list
plus a document-frequency fallback for other languages/scripts (see :func:`filter_terms`).
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

# CJK characters are treated as one token each (no whitespace word boundaries); everything else is a run of
# word characters plus combining marks (so Arabic/Urdu/Devanagari diacritics do not split words).
_CJK = r"぀-ヿ㐀-鿿가-힯"
_TOKEN_RE = re.compile(rf"[{_CJK}]|[^\W_{_CJK}][\ẁ-ًͯ-ٰٟۖ-ۭऀ-ःऺ-ॏ]*")
_CJK_RE = re.compile(rf"[{_CJK}]")

ENGLISH_STOPWORDS: frozenset[str] = frozenset(
    """a about above after again against all am an and any are aren't as at be because been before being below
    between both but by can can't cannot could couldn't did didn't do does doesn't doing don't down during each
    few for from further had hadn't has hasn't have haven't having he he'd he'll he's her here here's hers herself
    him himself his how how's i i'd i'll i'm i've if in into is isn't it it's its itself let's me more most
    mustn't my myself no nor not of off on once only or other ought our ours ourselves out over own same shan't
    she she'd she'll she's should shouldn't so some such than that that's the their theirs them themselves then
    there there's these they they'd they'll they're they've this those through to too under until up very was
    wasn't we we'd we'll we're we've were weren't what what's when when's where where's which while who who's
    whom why why's with won't would wouldn't you you'd you'll you're you've your yours yourself yourselves
    also however may might shall will just us et al s t d ll re ve m
    """.split()
)
# apostrophes are not part of tokens, so "don't" -> "don", "t": make those pieces stopwords too.
_STOP_PIECES = frozenset({w.split("'")[0] for w in ENGLISH_STOPWORDS if "'" in w}) | {"t", "s", "d", "ll", "re", "ve", "m"}
STOPWORDS: frozenset[str] = frozenset(w for w in ENGLISH_STOPWORDS if "'" not in w) | _STOP_PIECES

MAX_GRAPH_SENTENCES = 5000  # dense n x n similarity limit; larger inputs must use the long-document pipeline


def tokenize(text: str) -> list[str]:
    """Lower-cased tokens (word runs; one token per CJK character)."""
    return _TOKEN_RE.findall(text.lower())


def word_cost(text: str) -> int:
    """Budget word count: whitespace tokens, with each CJK character counting as one word.
    Always >= ``len(text.split())`` so a budget enforced with this function is also enforced under split()."""
    n = 0
    for tok in text.split():
        cjk = len(_CJK_RE.findall(tok))
        n += (cjk + (1 if len(tok) > cjk else 0)) if cjk else 1
    return n


def truncate_end(text: str, budget_words: int) -> int:
    """Character offset (into ``text``) after the last whitespace token that fits ``budget_words``."""
    used, end = 0, 0
    for m in re.finditer(r"\S+", text):
        c = word_cost(m.group())
        if used + c > budget_words:
            break
        used += c
        end = m.end()
    return end


def english_stopword_ratio(token_lists: list[list[str]]) -> float:
    total = sum(len(t) for t in token_lists)
    if not total:
        return 0.0
    return sum(1 for t in token_lists for w in t if w in STOPWORDS) / total


def filter_terms(token_lists: list[list[str]], df_cutoff: float = 0.5) -> list[list[str]]:
    """Remove stopwords. HEURISTIC: if the text does not look English (under 5% English stopwords) and there
    are at least 5 sentences, terms appearing in more than ``df_cutoff`` of the sentences are also removed
    (document-frequency stopword fallback for other languages/scripts). Single characters are dropped
    except CJK characters and digits."""
    n = len(token_lists)
    out = [[w for w in toks if w not in STOPWORDS and (len(w) > 1 or _CJK_RE.match(w) or w.isdigit())]
           for toks in token_lists]
    if n >= 5 and english_stopword_ratio(token_lists) < 0.05:
        df: Counter[str] = Counter()
        for toks in out:
            df.update(set(toks))
        common = {w for w, c in df.items() if c / n > df_cutoff}
        out = [[w for w in toks if w not in common] for toks in out]
    return out


@dataclass
class TermMatrix:
    counts: sp.csr_matrix  # n_sentences x n_terms raw counts
    vocab: list[str]
    df: np.ndarray  # document (sentence) frequency per term


def term_matrix(token_lists: list[list[str]]) -> TermMatrix:
    vocab_idx: dict[str, int] = {}
    rows, cols, vals = [], [], []
    for i, toks in enumerate(token_lists):
        for w, c in Counter(toks).items():
            j = vocab_idx.setdefault(w, len(vocab_idx))
            rows.append(i)
            cols.append(j)
            vals.append(float(c))
    counts = sp.csr_matrix((vals, (rows, cols)), shape=(len(token_lists), len(vocab_idx)))
    df = np.asarray((counts > 0).sum(axis=0)).ravel().astype(float)
    return TermMatrix(counts, list(vocab_idx), df)


def l2_normalize(x: sp.csr_matrix) -> sp.csr_matrix:
    norms = np.sqrt(np.asarray(x.multiply(x).sum(axis=1)).ravel())
    norms[norms == 0] = 1.0
    return sp.diags(1.0 / norms) @ x


def tfidf(tm: TermMatrix, *, normalize: bool = True) -> sp.csr_matrix:
    """Smoothed TF-IDF over sentences: idf = ln((1+n)/(1+df)) + 1; optionally L2 row-normalised."""
    n = tm.counts.shape[0]
    idf = np.log((1.0 + n) / (1.0 + tm.df)) + 1.0
    x = tm.counts @ sp.diags(idf)
    x = sp.csr_matrix(x)
    return l2_normalize(x) if normalize else x


def cosine_matrix(x: sp.csr_matrix | np.ndarray, zero_diagonal: bool = True) -> np.ndarray:
    """Dense pairwise cosine similarity of the rows of ``x`` (zero rows -> zero similarity)."""
    if sp.issparse(x):
        xn = l2_normalize(sp.csr_matrix(x))
        s = (xn @ xn.T).toarray()
    else:
        arr = np.asarray(x, dtype=float)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        xn = arr / norms
        s = xn @ xn.T
    s = np.clip(s, -1.0, 1.0)
    if zero_diagonal:
        np.fill_diagonal(s, 0.0)
    return s


def pagerank(weights: np.ndarray, damping: float = 0.85, tol: float = 1e-8, max_iter: int = 200) -> np.ndarray:
    """PageRank by power iteration on a non-negative (n x n) weight matrix; ``weights[i, j]`` is the weight of
    the edge i -> j. Rows with no outgoing weight (dangling nodes, disconnected singletons) spread their mass
    uniformly, so disconnected graphs are handled. Returns a vector summing to 1."""
    w = np.asarray(weights, dtype=float)
    n = w.shape[0]
    if n == 0:
        return np.zeros(0)
    if w.shape != (n, n) or np.any(w < 0) or not np.all(np.isfinite(w)):
        raise ValueError("weights must be a finite, non-negative square matrix")
    row = w.sum(axis=1)
    dangling = row == 0
    trans = np.divide(w, row[:, None], out=np.zeros_like(w), where=~dangling[:, None])
    r = np.full(n, 1.0 / n)
    for _ in range(max_iter):
        new = (1.0 - damping) / n + damping * (trans.T @ r + r[dangling].sum() / n)
        if np.abs(new - r).sum() < tol:
            r = new
            break
        r = new
    return r / r.sum()


def cosine_to_vector(x: sp.csr_matrix | np.ndarray, v: np.ndarray) -> np.ndarray:
    dense = x.toarray() if sp.issparse(x) else np.asarray(x, dtype=float)
    vn = np.linalg.norm(v)
    xn = np.linalg.norm(dense, axis=1)
    denom = xn * vn
    out = np.zeros(dense.shape[0])
    ok = denom > 0
    out[ok] = (dense[ok] @ v) / denom[ok]
    return out
