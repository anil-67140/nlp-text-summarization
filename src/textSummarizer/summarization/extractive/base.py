"""Base class for sentence-ranking extractive summarizers.

Pipeline: split sentences -> score -> select within the word budget -> restore document order -> format.
Selected sentences are copied verbatim from ``Document.text`` and reported with exact character offsets.

Limits shared by all extractive methods: they cannot paraphrase, fuse facts or resolve pronouns, so
summaries can read choppily and sentences may lose context; they work poorly on dialogue and on text
whose key content is spread across many short turns. Quality is not guaranteed by any score here.
"""
from __future__ import annotations

import threading
import time
from abc import abstractmethod
from typing import ClassVar

import numpy as np

from textSummarizer.core.errors import SummarizerError
from textSummarizer.core.types import Document, SourceRef, SummaryOptions, SummaryResult, UsageStats
from textSummarizer.preprocessing.sentences import Sentence, split_sentences
from textSummarizer.summarization.base import Summarizer
from textSummarizer.summarization.extractive._text import (
    cosine_matrix,
    filter_terms,
    term_matrix,
    tfidf,
    tokenize,
    truncate_end,
    word_cost,
)
from textSummarizer.utils.tokens import heuristic_token_count


def _norm_key(text: str) -> str:
    return " ".join(text.lower().split())


class SentenceRankingSummarizer(Summarizer):
    """Subclasses implement :meth:`score_sentences`; higher score = more worth extracting."""

    name: ClassVar[str] = "sentence-ranking"
    category: ClassVar = "extractive"

    def __init__(self, redundancy_lambda: float | None = None) -> None:
        """``redundancy_lambda`` in (0, 1]: enables MMR selection (1.0 = relevance only, lower = more
        diversity). ``None`` = plain top-score selection (exact duplicates are still never selected twice)."""
        if redundancy_lambda is not None and not 0.0 < redundancy_lambda <= 1.0:
            raise ValueError("redundancy_lambda must be in (0, 1] or None")
        self.redundancy_lambda = redundancy_lambda
        self._local = threading.local()

    # ---- hooks -----------------------------------------------------------------------------------
    @abstractmethod
    def score_sentences(self, sentences: list[Sentence], document: Document) -> np.ndarray:
        """Return one finite score per sentence (same order as ``sentences``)."""

    def sentence_similarity(self, sentences: list[Sentence]) -> np.ndarray:
        """Pairwise similarity used by MMR (default: TF-IDF cosine over content words)."""
        toks = filter_terms([tokenize(s.text) for s in sentences])
        return cosine_matrix(tfidf(term_matrix(toks)))

    def _warn(self, message: str) -> None:
        warnings: list[str] = getattr(self._local, "warnings", None)  # type: ignore[assignment]
        if warnings is not None and message not in warnings:
            warnings.append(message)

    # ---- main entry ------------------------------------------------------------------------------
    def summarize(self, document: Document, options: SummaryOptions | None = None) -> SummaryResult:
        options = options or SummaryOptions()
        t0 = time.perf_counter()
        self._local.warnings = []
        text = document.text
        if not text.strip():
            raise SummarizerError("Document has no text to summarize.",
                                  user_message="The document contains no text to summarize.")
        sentences = split_sentences(text)
        if not sentences:
            raise SummarizerError("No sentences could be found in the document.",
                                  user_message="No sentences could be found in the document.")
        budget = options.word_bounds()[1]
        bullets = options.output_format == "bullets"
        cost = [word_cost(s.text) + (1 if bullets else 0) for s in sentences]
        total_cost = sum(cost)
        warnings = self._local.warnings

        if total_cost <= budget:
            chosen = list(range(len(sentences)))
            scores = np.ones(len(sentences))
            spans = [(s.start, s.end) for s in sentences]
            warnings.append(
                f"Document ({total_cost} words) is within the {budget}-word budget; it is returned whole.")
            if len(sentences) > 1:  # scoring is skipped, so make that explicit
                scores = self._safe_scores(sentences, document)
        else:
            scores = self._safe_scores(sentences, document)
            chosen = self._select(sentences, scores, cost, budget)
            spans = [(sentences[i].start, sentences[i].end) for i in chosen]
            if not chosen:  # even the shortest sentence exceeds the budget: truncate the best one, loudly
                best = int(np.lexsort((np.arange(len(sentences)), -scores))[0])
                s = sentences[best]
                end = s.start + truncate_end(s.text, budget - (1 if bullets else 0))
                if end <= s.start:
                    raise SummarizerError(f"Word budget {budget} is too small to extract any text.")
                chosen, spans = [best], [(s.start, end)]
                warnings.append("The best sentence exceeded the word budget and was cut at a word boundary.")

        order = sorted(range(len(chosen)), key=lambda k: spans[k][0])
        pieces = [text[spans[k][0]:spans[k][1]] for k in order]
        out = "\n".join(f"- {p}" for p in pieces) if bullets else " ".join(pieces)
        sources = [
            SourceRef(doc_id=document.doc_id, text=text[spans[k][0]:spans[k][1]], start_char=spans[k][0],
                      end_char=spans[k][1], page=document.page_at(spans[k][0]), score=float(scores[chosen[k]]))
            for k in order
        ]
        usage = UsageStats(input_tokens=heuristic_token_count(text), output_tokens=heuristic_token_count(out),
                           calls=1, elapsed_s=time.perf_counter() - t0)
        meta = {"n_sentences": len(sentences), "selected_sentence_indices": sorted(chosen),
                "budget_words": budget, "redundancy_lambda": self.redundancy_lambda,
                "token_counts": "heuristic"}
        return SummaryResult(text=out, method=self.name, category="extractive", options=options, sources=sources,
                             usage=usage, warnings=list(warnings), verbatim=True, metadata=meta)

    # ---- internals -------------------------------------------------------------------------------
    def _safe_scores(self, sentences: list[Sentence], document: Document) -> np.ndarray:
        try:
            scores = np.asarray(self.score_sentences(sentences, document), dtype=float)
        except SummarizerError:
            raise
        except Exception as exc:  # never silent: surface as a clear, typed error
            raise SummarizerError(f"{self.name} scoring failed: {type(exc).__name__}: {exc}",
                                  user_message="The sentences could not be ranked.") from exc
        if scores.shape != (len(sentences),):
            raise SummarizerError(f"{self.name} returned scores of shape {scores.shape}, expected "
                                  f"({len(sentences)},).")
        if not np.all(np.isfinite(scores)):
            self._warn("Some sentence scores were not finite and were set to 0.")
            scores = np.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)
        return scores

    def _select(self, sentences: list[Sentence], scores: np.ndarray, cost: list[int], budget: int) -> list[int]:
        n = len(sentences)
        order = [int(i) for i in np.lexsort((np.arange(n), -scores))]  # score desc, ties by position
        keys = [_norm_key(s.text) for s in sentences]
        chosen: list[int] = []
        seen: set[str] = set()
        remaining = budget
        lam = self.redundancy_lambda
        if lam is None or lam >= 1.0:
            for i in order:
                if cost[i] <= remaining and keys[i] not in seen:
                    chosen.append(i)
                    seen.add(keys[i])
                    remaining -= cost[i]
            return chosen
        sim = self.sentence_similarity(sentences)
        lo, hi = float(scores.min()), float(scores.max())
        rel = (scores - lo) / (hi - lo) if hi > lo else np.ones(n)
        pool = list(order)
        while pool:
            best, best_val = None, -np.inf
            for i in pool:
                if cost[i] > remaining or keys[i] in seen:
                    continue
                red = max((sim[i, j] for j in chosen), default=0.0)
                val = lam * rel[i] - (1.0 - lam) * red
                if val > best_val + 1e-12:
                    best, best_val = i, val
            if best is None:
                break
            chosen.append(best)
            seen.add(keys[best])
            remaining -= cost[best]
            pool.remove(best)
        return chosen
