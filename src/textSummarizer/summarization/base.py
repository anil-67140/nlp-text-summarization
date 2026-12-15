"""The one interface every summarization method implements, plus a registry so the API, UI,
benchmark runner and notebook all discover methods the same way."""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import ClassVar

from textSummarizer.core.types import Category, Document, SummaryOptions, SummaryResult


class Summarizer(ABC):
    name: ClassVar[str]
    category: ClassVar[Category]
    # Maximum input the method can take in ONE pass, in tokens. None = unbounded (extractive).
    context_tokens: ClassVar[int | None] = None
    # True if the method sends text to a third-party service (requires explicit consent).
    external: ClassVar[bool] = False

    @abstractmethod
    def summarize(self, document: Document, options: SummaryOptions | None = None) -> SummaryResult:
        """Must never silently truncate: either handle the whole input or raise ContextOverflowError."""

    def summarize_text(self, text: str, options: SummaryOptions | None = None) -> SummaryResult:
        return self.summarize(Document.from_text(text), options or SummaryOptions())


_REGISTRY: dict[str, Callable[..., Summarizer]] = {}


def register(name: str):
    """Decorator: `@register("textrank")` on a Summarizer subclass or factory."""

    def deco(obj):
        if name in _REGISTRY:
            raise ValueError(f"Summarizer '{name}' already registered")
        _REGISTRY[name] = obj
        return obj

    return deco


def available_methods() -> list[str]:
    return sorted(_REGISTRY)


def create(name: str, **kwargs) -> Summarizer:
    if name not in _REGISTRY:
        raise KeyError(f"Unknown summarizer '{name}'. Available: {available_methods()}")
    return _REGISTRY[name](**kwargs)
