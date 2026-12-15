"""Application service shared by the API and the UI: method catalogue, availability, summarization,
multi-document collections, and extraction reports. No web framework imports here."""
from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from typing import Any

from textSummarizer.core.errors import ConfigurationError, SummarizerError
from textSummarizer.core.settings import Settings, get_settings
from textSummarizer.core.types import Document, SummaryOptions, SummaryResult, UsageStats
from textSummarizer.summarization.base import available_methods, create


def _load_all() -> None:
    import textSummarizer.summarization.abstractive  # noqa: F401
    import textSummarizer.summarization.extractive  # noqa: F401
    import textSummarizer.summarization.hybrid  # noqa: F401
    import textSummarizer.summarization.llm  # noqa: F401


@dataclass(frozen=True)
class MethodInfo:
    name: str
    category: str
    available: bool
    external: bool
    note: str


def _category(name: str) -> str:
    if name.startswith("abstractive:"):
        return "abstractive"
    if name.startswith("hybrid:"):
        return "hybrid"
    return "llm" if name == "llm" else "extractive"


class SummarizationService:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        _load_all()
        self._cache: dict[str, Any] = {}

    def methods(self) -> list[MethodInfo]:
        has_torch = importlib.util.find_spec("torch") is not None and importlib.util.find_spec("transformers") is not None
        out = []
        for n in available_methods():
            cat = _category(n)
            if cat in ("abstractive", "hybrid"):
                ok = has_torch
                note = "" if ok else "needs torch + transformers (pip install 'textSummarizer[ml]')"
            elif cat == "llm":
                ok, note = True, "needs a provider; external providers require explicit consent"
            else:
                ok, note = True, ""
            out.append(MethodInfo(n, cat, ok, cat == "llm", note))
        return out

    def _build(self, method: str, **kw: Any):
        if method not in available_methods():
            raise SummarizerError(f"Unknown method '{method}'.",
                                  user_message=f"Unknown method '{method}'. Use GET /v1/models for the list.")
        if method.startswith("abstractive:") or method == "embedding" or _category(method) == "extractive":
            if method not in self._cache:  # reuse instances: model loading is cached inside the backend
                self._cache[method] = create(method)
            return self._cache[method]
        return create(method, **kw)

    def summarize(self, doc: Document, method: str = "textrank", options: SummaryOptions | None = None, *,
                  consent: bool = False, provider: str | None = None, model: str | None = None,
                  hybrid_generator: str = "abstractive:distilbart-cnn-12-6") -> SummaryResult:
        if doc.report.status == "failed" or not doc.text.strip():
            raise SummarizerError("; ".join(doc.report.errors) or "No text to summarize.",
                                  user_message="No text could be extracted from this document.")
        options = options or SummaryOptions()
        if method == "llm":
            summarizer = create("llm", provider=provider or "ollama", model=model or "", consent=consent,
                                settings=self.settings, structured=False) if model else _needs_model()
        elif method.startswith("hybrid:"):
            summarizer = create(method, generator=self._build(hybrid_generator))
        else:
            summarizer = self._build(method)
        res = summarizer.summarize(doc, options)
        res.warnings = list(dict.fromkeys(doc.report.warnings[:3] + res.warnings))
        res.metadata.setdefault("doc_id", doc.doc_id)
        return res

    def summarize_collection(self, docs: list[Document], method: str = "textrank",
                             options: SummaryOptions | None = None, **kw: Any) -> dict[str, Any]:
        """Multi-document: summarize each document, then summarize the per-document summaries with the same
        method. Per-document results are returned too so nothing is hidden. Cross-document facts that never
        appear in a per-document summary cannot appear in the overall one."""
        options = options or SummaryOptions()
        if not docs:
            raise SummarizerError("No documents provided.", user_message="Provide at least one document.")
        per = [self.summarize(d, method, options, **kw) for d in docs]
        if len(docs) == 1:
            return {"overall": per[0], "documents": [(docs[0].name, per[0])]}
        joined = "\n\n".join(f"[{d.name}]\n{r.text}" for d, r in zip(docs, per, strict=True))
        overall = self.summarize(Document.from_text(joined, name="collection"), method, options, **kw)
        usage = UsageStats()
        for r in per:
            usage.add(r.usage)
        usage.add(overall.usage)
        overall.usage = usage
        overall.metadata["n_documents"] = len(docs)
        return {"overall": overall, "documents": [(d.name, r) for d, r in zip(docs, per, strict=True)]}


def _needs_model():
    raise ConfigurationError("The 'llm' method needs a model name (and a provider).")
