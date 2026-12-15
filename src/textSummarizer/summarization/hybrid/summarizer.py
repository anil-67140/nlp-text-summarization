"""Hybrid summarizers: an extractive stage plus a generative stage. Strategies:

extract_then_abstract    extractive selection shrinks very long input to fit the generator, then rewrite.
                         Helps: huge documents, lower cost/latency. Hurts: the extractor may drop context.
semantic_rank_then_generate   same idea with embedding-based ranking (needs an embedder for real semantics).
hierarchical             section-wise summaries then an overall summary (uses document sections if present).
multi_stage              extract -> generate -> refine against the extractive evidence.
topic_based              cluster sentences into topics (KMeans/TF-IDF), summarize each, merge in document order.
                         Helps: multi-topic text. Hurts: short or single-topic text (clusters become arbitrary).
Whether any of this beats a single strong model is an empirical question for the benchmark.
"""
from __future__ import annotations

import time
from typing import Any, ClassVar

import numpy as np
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer

from textSummarizer.core.errors import SummarizerError
from textSummarizer.core.types import Document, SourceRef, SummaryOptions, SummaryResult, UsageStats
from textSummarizer.preprocessing.sentences import split_sentences
from textSummarizer.summarization.base import Summarizer, create, register

STRATEGIES = ("extract_then_abstract", "semantic_rank_then_generate", "hierarchical", "multi_stage", "topic_based")


class HybridSummarizer(Summarizer):
    category: ClassVar = "hybrid"

    def __init__(self, extractor: Summarizer | None = None, generator: Summarizer | None = None,
                 strategy: str = "extract_then_abstract", *, extract_words: int = 600, embedder: Any = None):
        if strategy not in STRATEGIES:
            raise ValueError(f"Unknown hybrid strategy '{strategy}'. Use one of {STRATEGIES}.")
        self.strategy, self.extract_words, self.embedder = strategy, extract_words, embedder
        self._extractor, self._generator = extractor, generator
        self.name = f"hybrid:{strategy}"

    @property
    def extractor(self) -> Summarizer:
        if self._extractor is None:
            import textSummarizer.summarization.extractive  # noqa: F401  (registers methods)
            self._extractor = create("embedding", embedder=self.embedder) if (
                self.strategy == "semantic_rank_then_generate") else create("textrank")
        return self._extractor

    @property
    def generator(self) -> Summarizer:
        if self._generator is None:
            raise SummarizerError("HybridSummarizer needs a generator (abstractive or LLM summarizer).",
                                  user_message="A generative model must be configured for hybrid summarization.")
        return self._generator

    def _extract(self, doc: Document, words: int) -> SummaryResult:
        return self.extractor.summarize(doc, SummaryOptions(max_words=words, length="detailed"))

    def summarize(self, document: Document, options: SummaryOptions | None = None) -> SummaryResult:
        options = options or SummaryOptions()
        t0 = time.perf_counter()
        usage, warnings, sources = UsageStats(), [], []
        meta: dict[str, Any] = {"strategy": self.strategy}
        gen = self.generator
        if self.strategy in ("extract_then_abstract", "semantic_rank_then_generate", "multi_stage"):
            ex = self._extract(document, self.extract_words)
            sources, usage.calls = ex.sources, 0
            usage.add(ex.usage)
            warnings += ex.warnings
            sub = Document.from_text(ex.text, name=f"{document.name}#extract")
            r = gen.summarize(sub, options)
            usage.add(r.usage)
            out = r.text
            warnings += r.warnings
            meta["extract_words"] = len(ex.text.split())
            if self.strategy == "multi_stage":
                evidence = Document.from_text(out + "\n\n" + ex.text, name="refine-input")
                r2 = gen.summarize(evidence, options)
                usage.add(r2.usage)
                out = r2.text
        elif self.strategy == "hierarchical":
            from textSummarizer.summarization.long_document.strategies import _pseudo_sections
            secs = document.metadata.get("sections")
            parts = ([(s["title"], document.text[s["start_char"]:s["end_char"]]) for s in secs] if secs else
                     [(f"Part {i + 1}", t) for i, t in enumerate(_even_parts(document))])
            summaries = []
            for title, body in parts:
                if not body.strip():
                    continue
                r = gen.summarize(Document.from_text(body, name=title), options)
                usage.add(r.usage)
                summaries.append(f"{title}\n{r.text}")
            if not summaries:
                raise SummarizerError("No text to summarize.")
            final = gen.summarize(Document.from_text("\n\n".join(summaries), name="sections"), options)
            usage.add(final.usage)
            out, meta["n_sections"] = final.text, len(summaries)
            _ = _pseudo_sections
        else:  # topic_based
            sents = split_sentences(document.text)
            if len(sents) < 6:
                warnings.append("Too few sentences for topic clustering; summarized as a single topic.")
                r = gen.summarize(document, options)
                usage.add(r.usage)
                out = r.text
            else:
                k = int(min(6, max(2, round(len(sents) ** 0.5 / 1.5))))
                x = TfidfVectorizer(stop_words="english").fit_transform([s.text for s in sents])
                labels = KMeans(n_clusters=k, n_init=10, random_state=options.seed or 0).fit_predict(x)
                pieces = []
                for topic in sorted(set(labels), key=lambda t: int(np.argmax(labels == t))):
                    idx = [i for i, lab in enumerate(labels) if lab == topic]
                    body = " ".join(sents[i].text for i in idx)
                    r = gen.summarize(Document.from_text(body, name=f"topic-{topic}"), SummaryOptions(
                        length="short", style=options.style, language=options.language, temperature=options.temperature,
                        seed=options.seed))
                    usage.add(r.usage)
                    pieces.append(r.text)
                merged = Document.from_text("\n\n".join(pieces), name="topics")
                final = gen.summarize(merged, options)
                usage.add(final.usage)
                out, meta["n_topics"] = final.text, k
        usage.elapsed_s = time.perf_counter() - t0
        return SummaryResult(text=out, method=self.name, category="hybrid", model=getattr(gen, "name", None),
                             options=options, sources=[SourceRef(**s.__dict__) for s in sources], usage=usage,
                             warnings=warnings, metadata=meta)


def _even_parts(doc: Document, target_words: int = 800) -> list[str]:
    paras, parts, cur, n = [p for p in doc.text.split("\n\n") if p.strip()], [], [], 0
    for p in paras:
        w = len(p.split())
        if cur and n + w > target_words:
            parts.append("\n\n".join(cur))
            cur, n = [], 0
        cur.append(p)
        n += w
    if cur:
        parts.append("\n\n".join(cur))
    return parts


def _factory(strategy: str):
    def make(**kw: Any) -> HybridSummarizer:
        return HybridSummarizer(strategy=strategy, **kw)
    return make


for _s in STRATEGIES:
    register(f"hybrid:{_s}")(_factory(_s))
