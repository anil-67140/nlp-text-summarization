"""Public chunking API: chunk_text, chunk_text_with_report, chunk_document, compare_strategies."""
from __future__ import annotations

import time
from bisect import bisect_right
from dataclasses import dataclass, field, replace
from typing import Any

from textSummarizer.chunking import strategies as S
from textSummarizer.chunking._core import Counter, Span
from textSummarizer.core.errors import ChunkingError
from textSummarizer.core.types import Chunk, Document
from textSummarizer.preprocessing.sentences import split_sentences
from textSummarizer.utils.logging import get_logger
from textSummarizer.utils.tokens import heuristic_token_count

log = get_logger("chunking")

STRATEGIES = ("token", "recursive", "sentence", "paragraph", "semantic")


@dataclass
class ChunkReport:
    strategy: str
    n_chunks: int
    mean_tokens: float
    max_tokens: int  # largest chunk actually produced (<= the requested limit)
    oversized_sentence_splits: int  # sentences that alone exceed the limit and were split at word/char level
    sentences_split_across_chunks: int  # sentences not wholly contained in any single chunk
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


def chunk_text_with_report(
    text: str,
    strategy: str = "sentence",
    max_tokens: int = 512,
    overlap_tokens: int = 0,
    token_counter: Counter | None = None,
    doc_id: str = "",
    embedder: S.Embedder | None = None,
) -> tuple[list[Chunk], ChunkReport]:
    if strategy not in STRATEGIES:
        raise ChunkingError(f"Unknown chunking strategy {strategy!r}; choose one of {STRATEGIES}.")
    if max_tokens < 1:
        raise ChunkingError("max_tokens must be >= 1.")
    if overlap_tokens < 0 or overlap_tokens >= max_tokens:
        raise ChunkingError("overlap_tokens must satisfy 0 <= overlap_tokens < max_tokens.")
    counter = token_counter or heuristic_token_count
    warnings: list[str] = []
    sentences = split_sentences(text) if text.strip() else []

    spans: list[Span]
    if not text.strip():
        spans = []
    elif strategy == "token":
        spans = S.token_strategy(text, max_tokens, overlap_tokens, counter)
    elif strategy == "recursive":
        spans = S.recursive_strategy(text, max_tokens, overlap_tokens, counter)
    elif strategy == "sentence":
        spans = S.sentence_strategy(text, sentences, max_tokens, overlap_tokens, counter)
    elif strategy == "paragraph":
        spans = S.paragraph_strategy(text, max_tokens, overlap_tokens, counter)
    else:
        spans = S.semantic_strategy(text, sentences, max_tokens, overlap_tokens, counter, embedder, warnings)

    chunks: list[Chunk] = []
    for i, (s, e) in enumerate(spans):
        piece = text[s:e]
        tc = counter(piece)
        if tc > max_tokens:  # hard guarantee: never emit an oversize chunk
            raise ChunkingError(f"Internal error: chunk {i} has {tc} tokens > max_tokens={max_tokens}.")
        chunks.append(Chunk(chunk_id=i, text=piece, doc_id=doc_id, start_char=s, end_char=e, token_count=tc))

    starts = [c.start_char for c in chunks]
    split_across = 0
    oversized = 0
    for sent in sentences:
        idx = bisect_right(starts, sent.start) - 1
        if idx < 0 or chunks[idx].end_char < sent.end:
            split_across += 1
        if counter(sent.text) > max_tokens:
            oversized += 1
    if oversized:
        warnings.append(f"{oversized} sentence(s) exceeded max_tokens and were split at word boundaries.")
    toks = [c.token_count for c in chunks]
    report = ChunkReport(
        strategy=strategy, n_chunks=len(chunks),
        mean_tokens=(sum(toks) / len(toks)) if toks else 0.0, max_tokens=max(toks, default=0),
        oversized_sentence_splits=oversized, sentences_split_across_chunks=split_across, warnings=warnings,
    )
    log.info("chunked doc_id=%s strategy=%s chars=%d chunks=%d", doc_id, strategy, len(text), len(chunks))
    return chunks, report


def chunk_text(
    text: str,
    strategy: str = "sentence",
    max_tokens: int = 512,
    overlap_tokens: int = 0,
    token_counter: Counter | None = None,
    doc_id: str = "",
    embedder: S.Embedder | None = None,
) -> list[Chunk]:
    chunks, _ = chunk_text_with_report(
        text, strategy, max_tokens, overlap_tokens, token_counter, doc_id, embedder
    )
    return chunks


def _section_for(sections: list[dict[str, Any]], offset: int) -> str | None:
    best: str | None = None
    for sec in sections:
        s, e = sec.get("start_char"), sec.get("end_char")
        if s is None or s > offset:
            continue
        if e is not None and offset >= e:
            continue
        best = sec.get("title")  # later (more specific / nested) sections override earlier ones
    return best


def chunk_document(
    doc: Document,
    strategy: str = "sentence",
    max_tokens: int = 512,
    overlap_tokens: int = 0,
    token_counter: Counter | None = None,
    embedder: S.Embedder | None = None,
) -> list[Chunk]:
    """Chunk ``doc.text`` and attach page range / section when the document actually provides them."""
    text = doc.text
    chunks = chunk_text(text, strategy, max_tokens, overlap_tokens, token_counter, doc.doc_id, embedder)
    sections = doc.metadata.get("sections") or []
    out: list[Chunk] = []
    for c in chunks:
        out.append(replace(
            c,
            page_start=doc.page_at(c.start_char),
            page_end=doc.page_at(max(c.start_char, c.end_char - 1)),
            section=_section_for(sections, c.start_char) if sections else None,
        ))
    return out


def compare_strategies(
    text: str, max_tokens: int, token_counter: Counter | None = None, embedder: S.Embedder | None = None,
) -> list[dict[str, Any]]:
    """One structural row per strategy. Structure and speed only; no quality claims."""
    rows: list[dict[str, Any]] = []
    for strat in STRATEGIES:
        t0 = time.perf_counter()
        _, rep = chunk_text_with_report(text, strat, max_tokens, 0, token_counter, "", embedder)
        rows.append({
            "strategy": strat, "n_chunks": rep.n_chunks, "mean_tokens": rep.mean_tokens,
            "max_tokens": rep.max_tokens, "sentences_split_across_chunks": rep.sentences_split_across_chunks,
            "oversized_sentence_splits": rep.oversized_sentence_splits,
            "seconds": time.perf_counter() - t0,
        })
    return rows
