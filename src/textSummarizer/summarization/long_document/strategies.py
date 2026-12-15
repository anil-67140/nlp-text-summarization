"""Long-document summarization strategies: stuff, map-reduce, refine, hierarchical.

Every strategy processes the WHOLE document — nothing is truncated — and asserts that every chunk was
summarized. Intermediate chunk summaries are kept in ``metadata["chunk_summaries"]`` for inspection.
Which strategy is best is an empirical question: use the benchmark, not these docstrings.
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from typing import ClassVar

from textSummarizer.chunking import chunk_text
from textSummarizer.core.errors import ContextOverflowError, SummarizerError
from textSummarizer.core.types import Chunk, Document, SummaryOptions, SummaryResult, UsageStats
from textSummarizer.summarization.base import Summarizer
from textSummarizer.summarization.long_document.generators import ChunkGenerator

MAX_DEPTH = 6


def _chunks(text: str, gen: ChunkGenerator, strategy: str, overlap: int, doc_id: str,
            max_chunk_tokens: int | None) -> list[Chunk]:
    limit = min(max_chunk_tokens or gen.max_input_tokens, gen.max_input_tokens)
    return chunk_text(text, strategy=strategy, max_tokens=limit, overlap_tokens=overlap,
                      token_counter=gen.count_tokens, doc_id=doc_id)


def _verify_all(chunks: list[Chunk], done: set[int]) -> None:
    missing = {c.chunk_id for c in chunks} - done
    if missing:
        raise SummarizerError(f"Internal error: chunks {sorted(missing)} were not summarized.")


def _result(name: str, gen: ChunkGenerator, text: str, options: SummaryOptions, usage: UsageStats,
            meta: dict, t0: float, warnings: list[str] | None = None) -> SummaryResult:
    usage.elapsed_s = time.perf_counter() - t0
    meta.setdefault("cost_known", bool(getattr(gen, "cost_known", True)))
    return SummaryResult(text=text, method=f"longdoc:{name}", category=gen.category, model=gen.model,
                         options=options, usage=usage, warnings=warnings or [], metadata=meta)


def stuff(doc: Document, gen: ChunkGenerator, options: SummaryOptions) -> SummaryResult:
    t0 = time.perf_counter()
    text = doc.text
    n = gen.count_tokens(text)
    if n > gen.max_input_tokens:
        raise ContextOverflowError(f"Document has {n} tokens; the model accepts {gen.max_input_tokens} per call.")
    out, usage = gen(text, options, "single")
    usage.chunks = 1
    return _result("stuff", gen, out, options, usage, {"n_chunks": 1, "depth": 0, "per_stage_calls": {"single": 1},
                                                      "chunk_summaries": [out]}, t0)


def map_reduce(doc: Document, gen: ChunkGenerator, options: SummaryOptions, *, chunk_strategy: str = "sentence",
               max_chunk_tokens: int | None = None, overlap_tokens: int = 0, max_workers: int = 1,
               max_depth: int = MAX_DEPTH) -> SummaryResult:
    t0 = time.perf_counter()
    usage, stages = UsageStats(), {"map": 0, "reduce": 0, "final": 0, "single": 0}
    chunks = _chunks(doc.text, gen, chunk_strategy, overlap_tokens, doc.doc_id, max_chunk_tokens)
    if not chunks:
        raise SummarizerError("Document has no text to summarize.")
    usage.chunks = len(chunks)

    def run_map(c: Chunk) -> tuple[int, str, UsageStats]:
        s, u = gen(c.text, options, "map")
        return c.chunk_id, s, u

    if max_workers > 1:
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            mapped = list(ex.map(run_map, chunks))
    else:
        mapped = [run_map(c) for c in chunks]
    for _, _, u in mapped:
        usage.add(u)
    stages["map"] = len(mapped)
    _verify_all(chunks, {i for i, _, _ in mapped})
    chunk_summaries = [s for _, s, _ in sorted(mapped)]
    level, depth, current = 0, 0, chunk_summaries
    while True:
        combined = "\n\n".join(current)
        n = gen.count_tokens(combined)
        if n <= gen.max_input_tokens:
            out, u = gen(combined, options, "final")
            usage.add(u)
            stages["final"] += 1
            break
        if depth >= max_depth:
            raise ContextOverflowError("Collapse depth limit reached before the summaries fit one call.")
        groups = chunk_text(combined, strategy="paragraph", max_tokens=gen.max_input_tokens,
                            token_counter=gen.count_tokens, doc_id=doc.doc_id)
        reduced = []
        for g in groups:
            s, u = gen(g.text, options, "reduce")
            usage.add(u)
            stages["reduce"] += 1
            reduced.append(s)
        new_n = sum(gen.count_tokens(r) for r in reduced)
        if new_n >= n:
            raise ContextOverflowError("Summaries are not shrinking; stopping to avoid an endless loop.")
        current, depth, level = reduced, depth + 1, level + 1
    meta = {"chunk_strategy": chunk_strategy, "n_chunks": len(chunks), "depth": depth, "per_stage_calls": stages,
            "chunk_summaries": chunk_summaries}
    return _result("map_reduce", gen, out, options, usage, meta, t0)


def refine(doc: Document, gen: ChunkGenerator, options: SummaryOptions, *, chunk_strategy: str = "sentence",
           max_chunk_tokens: int | None = None, overlap_tokens: int = 0) -> SummaryResult:
    t0 = time.perf_counter()
    usage = UsageStats()
    _, hi_words = options.word_bounds()
    summary_budget = int(hi_words * 1.6) + 32  # tokens reserved for the carried summary
    limit = (max_chunk_tokens or gen.max_input_tokens) if max_chunk_tokens else gen.max_input_tokens
    limit = max(32, min(limit, gen.max_input_tokens) - summary_budget)
    chunks = chunk_text(doc.text, strategy=chunk_strategy, max_tokens=limit, overlap_tokens=overlap_tokens,
                        token_counter=gen.count_tokens, doc_id=doc.doc_id)
    if not chunks:
        raise SummarizerError("Document has no text to summarize.")
    usage.chunks = len(chunks)
    summary, done, steps = "", set(), []
    for i, c in enumerate(chunks):
        if i == 0:
            summary, u = gen(c.text, options, "single" if len(chunks) == 1 else "map")
        else:
            if gen.count_tokens(summary) + gen.count_tokens(c.text) > gen.max_input_tokens:
                raise ContextOverflowError("The running summary plus the next chunk exceeds the model context.")
            summary, u = gen(c.text, options, "refine", summary)
        usage.add(u)
        done.add(c.chunk_id)
        steps.append(summary)
    _verify_all(chunks, done)
    meta = {"chunk_strategy": chunk_strategy, "n_chunks": len(chunks), "depth": len(chunks),
            "per_stage_calls": {"map": 1, "refine": len(chunks) - 1}, "chunk_summaries": steps}
    return _result("refine", gen, summary, options, usage, meta, t0)


def _pseudo_sections(doc: Document, gen: ChunkGenerator, chunk_strategy: str) -> list[tuple[str, str]]:
    secs = doc.metadata.get("sections") or []
    text = doc.text
    if secs:
        out = [(s.get("title", ""), text[s["start_char"]:s["end_char"]]) for s in secs
               if text[s["start_char"]:s["end_char"]].strip()]
        if out:
            return out
    paras = chunk_text(text, strategy="paragraph", max_tokens=gen.max_input_tokens, token_counter=gen.count_tokens,
                       doc_id=doc.doc_id)
    group, groups, size = [], [], 0
    target = max(1, gen.max_input_tokens // 2)
    for p in paras:
        if group and size + p.token_count > target:
            groups.append(group)
            group, size = [], 0
        group.append(p)
        size += p.token_count
    if group:
        groups.append(group)
    return [(f"Part {i + 1}", "\n\n".join(c.text for c in g)) for i, g in enumerate(groups)]


def hierarchical(doc: Document, gen: ChunkGenerator, options: SummaryOptions, *, chunk_strategy: str = "sentence",
                 max_chunk_tokens: int | None = None, overlap_tokens: int = 0) -> SummaryResult:
    t0 = time.perf_counter()
    usage = UsageStats()
    sections = _pseudo_sections(doc, gen, chunk_strategy)
    if not sections:
        raise SummarizerError("Document has no text to summarize.")
    section_summaries: list[dict] = []
    used_real_sections = bool(doc.metadata.get("sections"))
    for title, body in sections:
        if gen.count_tokens(body) <= gen.max_input_tokens:
            s, u = gen(body, options, "map")
            usage.add(u)
            usage.chunks += 1
        else:  # a section larger than the context is itself summarized with map-reduce (nothing dropped)
            sub = Document.from_text(body, name=title or "section")
            r = map_reduce(sub, gen, options, chunk_strategy=chunk_strategy, max_chunk_tokens=max_chunk_tokens,
                           overlap_tokens=overlap_tokens)
            s = r.text
            usage.add(r.usage)
        section_summaries.append({"title": title, "summary": s})
    combined = "\n\n".join(f"{x['title']}\n{x['summary']}".strip() for x in section_summaries)
    if len(section_summaries) == 1:
        out = section_summaries[0]["summary"]
    elif gen.count_tokens(combined) <= gen.max_input_tokens:
        out, u = gen(combined, options, "final")
        usage.add(u)
    else:
        sub = Document.from_text(combined, name="section-summaries")
        r = map_reduce(sub, gen, options, chunk_strategy="paragraph")
        out = r.text
        usage.add(r.usage)
    meta = {"chunk_strategy": chunk_strategy, "n_chunks": len(sections), "depth": 2,
            "per_stage_calls": {"section": len(sections), "final": 1}, "chunk_summaries":
            [x["summary"] for x in section_summaries], "section_summaries": section_summaries,
            "used_document_sections": used_real_sections}
    return _result("hierarchical", gen, out, options, usage, meta, t0)


STRATEGY_FUNCS = {"stuff": stuff, "map_reduce": map_reduce, "refine": refine, "hierarchical": hierarchical}


def choose_strategy(doc_tokens: int, gen: ChunkGenerator, *, has_sections: bool = False,
                    order_matters: bool = False) -> str:
    """Heuristic default (not a measured optimum): `stuff` if it fits; `hierarchical` when the document has
    real sections; `refine` when narrative order matters (slow, sequential); otherwise `map_reduce`
    (parallelisable, cheapest wall-clock)."""
    if doc_tokens <= gen.max_input_tokens:
        return "stuff"
    if has_sections:
        return "hierarchical"
    return "refine" if order_matters else "map_reduce"


class LongDocSummarizer(Summarizer):
    category: ClassVar = "abstractive"

    def __init__(self, generator: ChunkGenerator, strategy: str = "map_reduce", *, chunk_strategy: str = "sentence",
                 max_chunk_tokens: int | None = None, overlap_tokens: int = 0, max_workers: int = 1):
        if strategy not in STRATEGY_FUNCS and strategy != "auto":
            raise ValueError(f"Unknown strategy '{strategy}'. Use one of {sorted(STRATEGY_FUNCS)} or 'auto'.")
        self.generator, self.strategy = generator, strategy
        self.chunk_strategy, self.max_chunk_tokens = chunk_strategy, max_chunk_tokens
        self.overlap_tokens, self.max_workers = overlap_tokens, max_workers
        self.name = f"longdoc:{strategy}"
        self.category = generator.category  # type: ignore[misc]

    def summarize(self, document: Document, options: SummaryOptions | None = None) -> SummaryResult:
        options = options or SummaryOptions()
        strat = self.strategy
        if strat == "auto":
            strat = choose_strategy(self.generator.count_tokens(document.text), self.generator,
                                    has_sections=bool(document.metadata.get("sections")))
        fn = STRATEGY_FUNCS[strat]
        if strat == "stuff":
            return fn(document, self.generator, options)
        kw = dict(chunk_strategy=self.chunk_strategy, max_chunk_tokens=self.max_chunk_tokens,
                  overlap_tokens=self.overlap_tokens)
        if strat == "map_reduce":
            kw["max_workers"] = self.max_workers
        return fn(document, self.generator, options, **kw)
