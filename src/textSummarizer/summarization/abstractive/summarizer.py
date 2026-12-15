"""Hugging Face seq2seq summarizers (BART / PEGASUS / T5 / LED / mT5 ...). Models load lazily on first use."""
from __future__ import annotations

import time
from typing import Any, ClassVar, Literal

from textSummarizer.core.errors import ContextOverflowError
from textSummarizer.core.types import Document, SummaryOptions, SummaryResult, UsageStats
from textSummarizer.summarization.abstractive.backend import GenerationBackend, TransformersBackend
from textSummarizer.summarization.abstractive.specs import MODEL_SPECS, get_spec
from textSummarizer.summarization.base import Summarizer, register
from textSummarizer.summarization.long_document.generators import AbstractiveChunkGenerator
from textSummarizer.summarization.long_document.strategies import STRATEGY_FUNCS

OnOverflow = Literal["map_reduce", "refine", "hierarchical", "error"]


class HFSeq2SeqSummarizer(Summarizer):
    category: ClassVar = "abstractive"

    def __init__(self, model: str = "distilbart-cnn-12-6", *, backend: GenerationBackend | None = None,
                 generate_kwargs: dict[str, Any] | None = None, on_overflow: OnOverflow = "map_reduce",
                 chunk_strategy: str = "sentence", max_input_tokens: int | None = None, safety_margin: int = 16):
        self.spec = get_spec(model, max_input_tokens=max_input_tokens or 1024)
        self.model_key = model
        self.name = f"abstractive:{model}"
        self.context_tokens = max_input_tokens or self.spec.max_input_tokens
        self._backend = backend
        self.generate_kwargs = dict(generate_kwargs or {})
        self.on_overflow, self.chunk_strategy, self.safety_margin = on_overflow, chunk_strategy, safety_margin

    @property
    def backend(self) -> GenerationBackend:
        if self._backend is None:
            self._backend = TransformersBackend(self.spec)  # lazy: raises ConfigurationError if torch missing
        return self._backend

    def _generator(self) -> AbstractiveChunkGenerator:
        return AbstractiveChunkGenerator(self.backend, model_limit=self.context_tokens, model=self.spec.hf_id,
                                         generate_kwargs=self.generate_kwargs, name=self.name,
                                         safety_margin=self.safety_margin)

    def summarize(self, document: Document, options: SummaryOptions | None = None) -> SummaryResult:
        options = options or SummaryOptions()
        gen = self._generator()
        prefix = self.spec.task_prefix
        text = document.text
        n = gen.count_tokens(prefix + text)
        t0 = time.perf_counter()
        if n <= gen.max_input_tokens:
            out, usage = gen(prefix + text, options, "single")
            usage.chunks = 1
            usage.elapsed_s = time.perf_counter() - t0
            return SummaryResult(text=out, method=self.name, category="abstractive", model=self.spec.hf_id,
                                 options=options, usage=usage,
                                 metadata={"path": "single-pass", "input_tokens": n, "model_limit": gen.hard_limit})
        if self.on_overflow == "error":
            raise ContextOverflowError(
                f"Input has {n} tokens; {self.spec.hf_id} accepts {gen.max_input_tokens}. "
                "Use on_overflow='map_reduce' (or refine/hierarchical) to process the whole document.")
        kw: dict[str, Any] = {"chunk_strategy": self.chunk_strategy}
        res = STRATEGY_FUNCS[self.on_overflow](document, _Prefixed(gen, prefix), options, **kw)
        res.method, res.metadata["path"] = f"{self.name}+{self.on_overflow}", f"long:{self.on_overflow}"
        res.warnings.append(f"Input ({n} tokens) exceeds the model window; processed in chunks via {self.on_overflow}.")
        return res

    def stream(self, text: str, options: SummaryOptions | None = None):
        backend = self.backend
        if not hasattr(backend, "stream"):
            raise NotImplementedError("This backend does not support streaming.")
        from textSummarizer.summarization.long_document.generators import new_token_bounds
        lo, hi = new_token_bounds(options or SummaryOptions())
        if backend.count_tokens(self.spec.task_prefix + text) > self.context_tokens - self.safety_margin:
            raise ContextOverflowError("Streaming supports single-pass inputs only; use summarize() for long text.")
        yield from backend.stream(self.spec.task_prefix + text, min_new_tokens=lo, max_new_tokens=hi)


class _Prefixed:
    """Adds the model's task prefix ("summarize: " for T5) to every call without changing token budgets."""

    def __init__(self, gen: AbstractiveChunkGenerator, prefix: str):
        self._g, self._p = gen, prefix
        self.name, self.model, self.category = gen.name, gen.model, gen.category
        self.max_input_tokens = gen.max_input_tokens - gen.count_tokens(prefix) if prefix else gen.max_input_tokens
        self.cost_known = True

    def count_tokens(self, text: str) -> int:
        return self._g.count_tokens(text)

    def __call__(self, text: str, options: SummaryOptions, stage: str = "single",
                 previous_summary: str | None = None) -> tuple[str, UsageStats]:
        return self._g(self._p + text, options, stage, previous_summary)  # type: ignore[arg-type]


def _factory(key: str):
    def make(**kw: Any) -> HFSeq2SeqSummarizer:
        return HFSeq2SeqSummarizer(key, **kw)
    return make


for _key in MODEL_SPECS:
    register(f"abstractive:{_key}")(_factory(_key))
