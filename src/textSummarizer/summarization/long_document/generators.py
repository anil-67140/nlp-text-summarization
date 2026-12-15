"""Adapters that let the long-document strategies drive any model through one call signature."""
from __future__ import annotations

import threading
from collections.abc import Callable, Sequence
from typing import Any, Literal, Protocol, runtime_checkable

from textSummarizer.core.errors import ContextOverflowError
from textSummarizer.core.types import Category, SummaryOptions, UsageStats

Stage = Literal["single", "map", "reduce", "refine", "final"]

TOKENS_PER_WORD = 1.4  # rough English subword estimate; documented approximation, not a measurement


def new_token_bounds(options: SummaryOptions) -> tuple[int, int]:
    """Map the requested word bounds to (min_new_tokens, max_new_tokens) using ~1.4 tokens/word."""
    lo_w, hi_w = options.word_bounds()
    lo = max(1, int(lo_w * TOKENS_PER_WORD))
    hi = max(lo + 1, int(hi_w * TOKENS_PER_WORD))
    return lo, hi


@runtime_checkable
class ChunkGenerator(Protocol):
    """One model call. `max_input_tokens` is the largest amount of *input text* (net of prompt overhead and
    output reserve) one call may receive; strategies never exceed it and never truncate."""

    name: str
    model: str | None
    category: Category
    max_input_tokens: int

    def count_tokens(self, text: str) -> int: ...

    def __call__(self, text: str, options: SummaryOptions, stage: Stage = "single",
                 previous_summary: str | None = None) -> tuple[str, UsageStats]: ...


class AbstractiveChunkGenerator:
    """Wraps a `GenerationBackend`. `previous_summary` (refine) is prepended to the chunk as plain text,
    because seq2seq summarizers have no instruction channel; stages are otherwise identical."""

    category: Category = "abstractive"

    def __init__(self, backend: Any, *, model_limit: int, safety_margin: int = 16, model: str | None = None,
                 generate_kwargs: dict[str, Any] | None = None, num_beams: int = 4,
                 name: str = "abstractive"):
        if model_limit <= safety_margin:
            raise ValueError("model_limit must exceed safety_margin")
        self.backend = backend
        self.hard_limit = model_limit
        self.max_input_tokens = model_limit - safety_margin
        self.model = model
        self.name = name
        self.generate_kwargs = dict(generate_kwargs or {})
        self.num_beams = num_beams
        self.cost_known = True  # local compute: no per-token API charge

    def count_tokens(self, text: str) -> int:
        return int(self.backend.count_tokens(text))

    def _prepare(self, text: str, previous_summary: str | None) -> str:
        full = f"{previous_summary}\n\n{text}" if previous_summary else text
        n = self.count_tokens(full)
        if n > self.hard_limit:  # never let the tokenizer/model truncate silently
            raise ContextOverflowError(f"Input of {n} tokens exceeds the model limit of {self.hard_limit}.")
        return full

    def _kwargs(self, options: SummaryOptions) -> dict[str, Any]:
        lo, hi = new_token_bounds(options)
        kw = {"num_beams": self.num_beams, **self.generate_kwargs}
        return {"min_new_tokens": lo, "max_new_tokens": hi, **kw}

    def _usage(self, text_in: str, out: str) -> UsageStats:
        return UsageStats(input_tokens=self.count_tokens(text_in), output_tokens=self.count_tokens(out),
                          calls=1)

    def __call__(self, text: str, options: SummaryOptions, stage: Stage = "single",
                 previous_summary: str | None = None) -> tuple[str, UsageStats]:
        full = self._prepare(text, previous_summary)
        out = self.backend.generate([full], **self._kwargs(options))[0]
        return out, self._usage(full, out)

    def call_many(self, texts: Sequence[str], options: SummaryOptions,
                  stage: Stage = "map") -> list[tuple[str, UsageStats]]:
        """Batched path (length-sorted batching happens inside the backend)."""
        fulls = [self._prepare(t, None) for t in texts]
        outs = self.backend.generate(fulls, **self._kwargs(options))
        return [(o, self._usage(f, o)) for f, o in zip(fulls, outs, strict=True)]


class LLMChunkGenerator:
    """Wraps an `LLMClient` + prompt builder. Token counts use a conservative heuristic because provider
    tokenizers are unknown; `overhead_tokens` and `reserve_output_tokens` absorb the slack."""

    category: Category = "llm"

    def __init__(self, client: Any, *, reserve_output_tokens: int = 1024, overhead_tokens: int = 600,
                 structured: bool = False, prices: dict[str, tuple[float | None, float | None]] | None = None,
                 token_counter: Callable[[str], int] | None = None, provider: str | None = None):
        from textSummarizer.summarization.llm.budget import TokenBudget
        from textSummarizer.utils.tokens import heuristic_token_count

        self.client = client
        self.budget = TokenBudget(client.context_tokens, reserve_output_tokens, overhead_tokens)
        self.max_input_tokens = self.budget.max_input_tokens()
        self.name = f"llm:{client.name}"
        self.model = client.model
        self.structured = structured
        self.prices = prices
        self.provider = provider
        self._count = token_counter or heuristic_token_count
        self.cost_known = True
        self._lock = threading.Lock()

    def count_tokens(self, text: str) -> int:
        return self._count(text)

    def __call__(self, text: str, options: SummaryOptions, stage: Stage = "single",
                 previous_summary: str | None = None) -> tuple[str, UsageStats]:
        from textSummarizer.summarization.llm.pricing import estimate_cost
        from textSummarizer.summarization.llm.prompts import build_messages

        n = self.count_tokens(text) + (self.count_tokens(previous_summary) if previous_summary else 0)
        if n > self.max_input_tokens:
            raise ContextOverflowError(
                f"Input of {n} tokens exceeds the per-call budget of {self.max_input_tokens} tokens.")
        msgs = build_messages(text, options, stage, previous_summary,
                              structured=self.structured and stage in ("single", "final"))
        _, hi = new_token_bounds(options)
        max_tokens = self.budget.reserve_output_tokens if self.structured else min(
            self.budget.reserve_output_tokens, max(64, int(hi * 1.5) + 64))
        resp = self.client.chat(msgs, temperature=options.temperature, max_tokens=max_tokens,
                                seed=options.seed)
        cost = estimate_cost(self.client.model, resp.input_tokens, resp.output_tokens,
                             provider=self.provider, prices=self.prices)
        if cost is None and not self.client.external:
            cost = 0.0  # local provider: no per-token API charge
        if cost is None:
            with self._lock:
                self.cost_known = False
        usage = UsageStats(input_tokens=resp.input_tokens, output_tokens=resp.output_tokens, calls=1,
                           est_cost_usd=cost or 0.0)
        return resp.text, usage
