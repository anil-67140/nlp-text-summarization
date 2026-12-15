"""Turn a MethodSpec from the config into a Summarizer factory. Nothing heavy is built until it is called."""
from __future__ import annotations

from collections.abc import Callable

from textSummarizer.benchmarking.config import MethodSpec
from textSummarizer.core.errors import ConfigurationError
from textSummarizer.summarization.base import Summarizer, create

LONG_STRATEGIES = ("map_reduce", "refine", "hierarchical", "stuff")


def build_factory(spec: MethodSpec) -> Callable[[], Summarizer]:
    import textSummarizer.summarization.abstractive  # noqa: F401
    import textSummarizer.summarization.extractive  # noqa: F401
    import textSummarizer.summarization.hybrid  # noqa: F401
    import textSummarizer.summarization.llm  # noqa: F401

    p = dict(spec.params)
    if spec.name in LONG_STRATEGIES:
        def make_long() -> Summarizer:
            from textSummarizer.summarization.abstractive import HFSeq2SeqSummarizer
            from textSummarizer.summarization.long_document import LongDocSummarizer
            gen = HFSeq2SeqSummarizer(p.pop("generator_model", "distilbart-cnn-12-6"))._generator()
            return LongDocSummarizer(gen, spec.name, chunk_strategy=p.get("chunk_strategy", "sentence"))
        return make_long
    if spec.name.startswith("hybrid:"):
        def make_hybrid() -> Summarizer:
            gen_name = p.pop("generator", "abstractive:distilbart-cnn-12-6")
            return create(spec.name, generator=create(gen_name), **p)
        return make_hybrid
    if spec.name == "llm":
        if not spec.enabled:
            raise ConfigurationError("LLM method is disabled in the config (needs consent and an API key).")
        return lambda: create("llm", **p)
    return lambda: create(spec.name, **p)
