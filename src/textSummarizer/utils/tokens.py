"""Token counting. A real tokenizer is always preferred; the heuristic is a *conservative
over-estimate* used only when none is available (so budgets err on the safe side)."""
from __future__ import annotations

import re
from collections.abc import Callable
from typing import Protocol

_WORD = re.compile(r"\w+|[^\w\s]", re.UNICODE)


class TokenCounter(Protocol):
    def __call__(self, text: str) -> int: ...


def heuristic_token_count(text: str) -> int:
    """~1.3 tokens per word-ish unit, and never below chars/4. Over-estimates on purpose."""
    if not text:
        return 0
    units = len(_WORD.findall(text))
    return max(int(units * 1.3) + 1, len(text) // 4)


def hf_token_counter(tokenizer) -> TokenCounter:
    """Wrap any Hugging Face tokenizer (exact counts, no special tokens)."""

    def count(text: str) -> int:
        return len(tokenizer.encode(text, add_special_tokens=False)) if text else 0

    return count


class CachedCounter:
    """Memoises token counts (tokenisation cache) — keyed by text hash, bounded size."""

    def __init__(self, inner: Callable[[str], int] = heuristic_token_count, max_items: int = 50_000):
        self.inner = inner
        self.max_items = max_items
        self._cache: dict[int, int] = {}
        self.hits = 0
        self.misses = 0

    def __call__(self, text: str) -> int:
        key = hash(text)
        if key in self._cache:
            self.hits += 1
            return self._cache[key]
        self.misses += 1
        val = self.inner(text)
        if len(self._cache) >= self.max_items:
            self._cache.pop(next(iter(self._cache)))
        self._cache[key] = val
        return val
