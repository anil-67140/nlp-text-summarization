"""LLM summarization over any OpenAI-compatible client, with consent gating, token budgeting, long-document
handling, structured output (one repair retry) and cost accounting."""
from __future__ import annotations

import time
from typing import Any, ClassVar

from textSummarizer.core.errors import ContextOverflowError
from textSummarizer.core.settings import Settings, get_settings
from textSummarizer.core.types import Document, SummaryOptions, SummaryResult, UsageStats
from textSummarizer.security.prompt_injection import injection_warnings
from textSummarizer.summarization.base import Summarizer, register
from textSummarizer.summarization.llm.consent import ensure_consent
from textSummarizer.summarization.llm.prompts import (
    PROMPT_VERSION,
    StructuredOutputError,
    parse_structured,
    repair_messages,
)
from textSummarizer.summarization.long_document.generators import LLMChunkGenerator
from textSummarizer.summarization.long_document.strategies import STRATEGY_FUNCS


class LLMSummarizer(Summarizer):
    category: ClassVar = "llm"

    def __init__(self, client: Any, *, consent: bool = False, structured: bool = False,
                 long_strategy: str = "map_reduce", settings: Settings | None = None,
                 reserve_output_tokens: int = 1024, overhead_tokens: int = 600, chunk_strategy: str = "sentence",
                 prices: dict | None = None, max_workers: int = 1):
        if long_strategy not in ("map_reduce", "refine", "hierarchical", "error"):
            raise ValueError("long_strategy must be map_reduce, refine, hierarchical or error")
        self.client, self.consent, self.structured = client, consent, structured
        self.long_strategy, self.chunk_strategy, self.max_workers = long_strategy, chunk_strategy, max_workers
        self.settings = settings or get_settings()
        self.name = f"llm:{client.name}:{client.model}"
        self.external = bool(client.external)
        self.context_tokens = client.context_tokens
        self.generator = LLMChunkGenerator(client, reserve_output_tokens=reserve_output_tokens,
                                           overhead_tokens=overhead_tokens, structured=structured, prices=prices)

    def summarize(self, document: Document, options: SummaryOptions | None = None) -> SummaryResult:
        options = options or SummaryOptions()
        ensure_consent(self.client, self.consent, self.settings)  # before ANY text leaves the machine
        gen, text, t0 = self.generator, document.text, time.perf_counter()
        warnings = injection_warnings(text)
        n = gen.count_tokens(text)
        meta: dict[str, Any] = {"prompt_version": PROMPT_VERSION, "model": self.client.model,
                                "temperature": options.temperature, "seed": options.seed}
        if n <= gen.max_input_tokens:
            out, usage = gen(text, options, "single")
            usage.chunks = 1
            meta["path"] = "single-pass"
        else:
            if self.long_strategy == "error":
                raise ContextOverflowError(f"Input has {n} tokens; the per-call budget is {gen.max_input_tokens}.")
            r = STRATEGY_FUNCS[self.long_strategy](document, gen, options, chunk_strategy=self.chunk_strategy,
                                                   **({"max_workers": self.max_workers}
                                                      if self.long_strategy == "map_reduce" else {}))
            out, usage = r.text, r.usage
            meta.update(path=f"long:{self.long_strategy}", **{k: v for k, v in r.metadata.items()
                                                              if k != "cost_known"})
            warnings.append(f"Input ({n} tokens) exceeds one call; processed in chunks via {self.long_strategy}.")
        if self.structured:
            out, extra = self._structured(out, options, gen, usage)
            meta.update(extra)
        usage.elapsed_s = time.perf_counter() - t0
        meta["cost_known"] = bool(gen.cost_known)
        return SummaryResult(text=out, method=self.name, category="llm", model=self.client.model, options=options,
                             usage=usage, warnings=warnings, metadata=meta)

    def _structured(self, raw: str, options: SummaryOptions, gen: LLMChunkGenerator, usage: UsageStats):
        try:
            s = parse_structured(raw)
        except StructuredOutputError:
            resp = self.client.chat(repair_messages(raw), temperature=0.0, max_tokens=gen.budget.reserve_output_tokens)
            usage.input_tokens += resp.input_tokens
            usage.output_tokens += resp.output_tokens
            usage.calls += 1
            s = parse_structured(resp.text)  # second failure propagates as StructuredOutputError
            return s.summary, {"structured": s.model_dump(), "repaired": True}
        return s.summary, {"structured": s.model_dump(), "repaired": False}


@register("llm")
def make_llm(client: Any = None, provider: str | None = None, model: str | None = None, **kw: Any) -> LLMSummarizer:
    if client is None:
        from textSummarizer.summarization.llm.client import make_client
        if not provider or not model:
            raise ValueError("Pass either `client` or both `provider` and `model`.")
        client = make_client(provider, model, kw.pop("settings", None))  # type: ignore[arg-type]
    return LLMSummarizer(client, **kw)
