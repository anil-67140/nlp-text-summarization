"""Generation backends. `TransformersBackend` imports torch/transformers lazily; everything above it
talks to the `GenerationBackend` Protocol so tests inject fakes."""
from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Callable
from typing import Any, Protocol, runtime_checkable

from textSummarizer.core.errors import ConfigurationError
from textSummarizer.summarization.abstractive.specs import ModelSpec

_ML_HINT = "Abstractive models need torch/transformers: pip install 'textSummarizer[ml]'"


@runtime_checkable
class GenerationBackend(Protocol):
    def count_tokens(self, text: str) -> int: ...

    def generate(self, texts: list[str], *, min_new_tokens: int, max_new_tokens: int,
                 num_beams: int = 4, **kw: Any) -> list[str]: ...

    # Optional: `stream(text, **kw) -> Iterator[str]`


class ModelCache:
    """Process-wide thread-safe LRU of loaded models (they are large; load once)."""

    def __init__(self, max_items: int = 2):
        self.max_items = max_items
        self._items: OrderedDict[str, Any] = OrderedDict()
        self._lock = threading.RLock()
        self.hits = 0
        self.misses = 0

    def get_or_load(self, key: str, loader: Callable[[], Any]) -> Any:
        with self._lock:
            if key in self._items:
                self._items.move_to_end(key)
                self.hits += 1
                return self._items[key]
            self.misses += 1
            value = loader()
            self._items[key] = value
            while len(self._items) > self.max_items:
                self._items.popitem(last=False)
            return value

    def cache_info(self) -> dict[str, Any]:
        with self._lock:
            return {"hits": self.hits, "misses": self.misses, "size": len(self._items),
                    "max_items": self.max_items, "keys": list(self._items)}

    def clear(self) -> None:
        with self._lock:
            self._items.clear()
            self.hits = self.misses = 0


MODEL_CACHE = ModelCache()


def pick_device(torch: Any) -> str:
    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


class TransformersBackend:
    """Hugging Face seq2seq backend. Lazy: nothing is imported or downloaded until first use.
    Tokenisation never truncates (truncation=False); callers must guarantee inputs fit.
    NOT exercised in this repo's offline tests (no torch / no model access)."""

    def __init__(self, spec: ModelSpec, *, device: str | None = None, batch_size: int = 4,
                 seed: int | None = 42, cache: ModelCache | None = None):
        self.spec = spec
        self.device = device
        self.batch_size = batch_size
        self.seed = seed
        self._cache = cache or MODEL_CACHE

    def _load(self) -> tuple[Any, Any, Any, str]:
        def loader() -> tuple[Any, Any, Any, str]:
            try:
                import torch
                from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
            except ImportError as exc:
                raise ConfigurationError(_ML_HINT) from exc
            dev = self.device or pick_device(torch)
            tok = AutoTokenizer.from_pretrained(self.spec.hf_id)
            kw: dict[str, Any] = {}
            if dev == "cuda":  # half precision only where it is safe and fast
                bf16 = getattr(torch.cuda, "is_bf16_supported", lambda: False)()
                kw["torch_dtype"] = torch.bfloat16 if bf16 else torch.float16
            model = AutoModelForSeq2SeqLM.from_pretrained(self.spec.hf_id, **kw).to(dev).eval()
            return torch, tok, model, dev

        return self._cache.get_or_load(f"{self.spec.hf_id}|{self.device}", loader)

    def count_tokens(self, text: str) -> int:
        _, tok, _, _ = self._load()
        return len(tok.encode(self.spec.task_prefix + text, add_special_tokens=True)) if text else 0

    def generate(self, texts: list[str], *, min_new_tokens: int, max_new_tokens: int,
                 num_beams: int = 4, **kw: Any) -> list[str]:
        torch, tok, model, dev = self._load()
        if self.seed is not None:
            torch.manual_seed(self.seed)
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))  # length-sorted batches
        out: list[str] = [""] * len(texts)
        for b in range(0, len(order), self.batch_size):
            idx = order[b:b + self.batch_size]
            batch = [self.spec.task_prefix + texts[i] for i in idx]
            enc = tok(batch, return_tensors="pt", padding=True, truncation=False).to(dev)
            with torch.inference_mode():
                ids = model.generate(**enc, min_new_tokens=min_new_tokens, max_new_tokens=max_new_tokens,
                                     num_beams=num_beams, **kw)
            for i, text in zip(idx, tok.batch_decode(ids, skip_special_tokens=True), strict=True):
                out[i] = text.strip()
        return out
