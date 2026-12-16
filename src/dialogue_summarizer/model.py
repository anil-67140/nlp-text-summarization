"""Model wrapper: loads a locally saved fine-tuned bundle and summarises dialogues on CPU or GPU."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from dialogue_summarizer.config import Settings
from dialogue_summarizer.errors import InputTooLongError, ModelNotFoundError
from dialogue_summarizer.text import normalize_dialogue

if TYPE_CHECKING:
    from collections.abc import Sequence

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SummaryResult:
    summary: str
    truncated: bool  # True if the input was longer than max_source_len tokens and was cut
    input_tokens: int
    latency_ms: float


def _resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def _untied_head_kwargs(path: Path) -> dict[str, bool]:
    """Silence the 'tied weights' warning for bundles that store a separate ``lm_head``.

    Fine-tuned T5 checkpoints can contain both ``shared.weight`` and ``lm_head.weight`` with
    different values while the saved config still says "tied". Transformers then keeps them
    separate anyway but warns on every start. When the checkpoint really holds a separate head
    we say so explicitly; otherwise we change nothing (an absent head must stay tied).
    """
    weights = path / "model.safetensors"
    if not weights.is_file():
        return {}
    try:
        from safetensors import safe_open

        with safe_open(str(weights), framework="pt") as f:
            has_head = "lm_head.weight" in f.keys()  # noqa: SIM118 - safetensors API, not a dict
    except Exception:  # never fail loading over a cosmetic optimisation
        return {}
    return {"tie_word_embeddings": False} if has_head else {}


class Summarizer:
    """Thread-unsafe by design: create one per worker process (the API does exactly that)."""

    def __init__(
        self, model: Any, tokenizer: Any, settings: Settings, device: torch.device
    ) -> None:
        self.model = model.to(device).eval()
        self.tokenizer = tokenizer
        self.settings = settings
        self.device = device
        if getattr(self.model, "generation_config", None) is not None:
            self.model.generation_config.max_length = None  # length is set via max_new_tokens

    @classmethod
    def from_settings(cls, settings: Settings) -> Summarizer:
        path = Path(settings.model_path)
        if not (path / "config.json").is_file():
            raise ModelNotFoundError(
                f"No model bundle at '{path}'. Unzip the bundle produced by the training notebook "
                "so that this folder contains config.json, model.safetensors and the "
                "tokenizer files, "
                "or set DS_MODEL_PATH."
            )
        if settings.torch_threads:
            torch.set_num_threads(settings.torch_threads)
        device = _resolve_device(settings.device)
        t0 = time.perf_counter()
        tokenizer = AutoTokenizer.from_pretrained(str(path))
        t1 = time.perf_counter()
        model = AutoModelForSeq2SeqLM.from_pretrained(
            str(path),
            dtype=torch.float32,  # fp32: T5 is unstable in fp16
            **_untied_head_kwargs(path),
        )
        t2 = time.perf_counter()
        logger.info(
            "model loaded path=%s device=%s tokenizer=%.1fs weights=%.1fs",
            path,
            device,
            t1 - t0,
            t2 - t1,
        )
        return cls(model, tokenizer, settings, device)

    # ------------------------------------------------------------------------------------------
    def summarize(
        self,
        dialogues: Sequence[str],
        *,
        num_beams: int | None = None,
        max_new_tokens: int | None = None,
    ) -> list[SummaryResult]:
        """Summarise many dialogues. Output order matches input order. Empty inputs give ''.

        ``num_beams`` / ``max_new_tokens`` override the settings for this call only.
        """
        s = self.settings
        beams = s.num_beams if num_beams is None else num_beams
        new_tokens = s.max_new_tokens if max_new_tokens is None else max_new_tokens
        if beams < 1 or new_tokens < 1:
            raise ValueError("num_beams and max_new_tokens must be >= 1")
        cleaned = [normalize_dialogue(d) for d in dialogues]
        for d in cleaned:
            if len(d) > s.max_input_chars:
                raise InputTooLongError(
                    f"input has {len(d)} characters; limit is {s.max_input_chars}"
                )

        results: list[SummaryResult | None] = [None] * len(cleaned)
        live = [i for i, d in enumerate(cleaned) if d]
        for i, d in enumerate(cleaned):
            if not d:
                results[i] = SummaryResult("", False, 0, 0.0)

        live.sort(
            key=lambda i: -len(cleaned[i])
        )  # longest first: less padding, early OOM surfacing
        for start in range(0, len(live), s.batch_size):
            idx = live[start : start + s.batch_size]
            prompts = [s.task_prefix + cleaned[i] for i in idx]
            full_lens = [len(x) for x in self.tokenizer(prompts)["input_ids"]]
            enc = self.tokenizer(
                prompts,
                max_length=s.max_source_len,
                truncation=True,
                padding=True,
                return_tensors="pt",
            ).to(self.device)
            t0 = time.perf_counter()
            with torch.inference_mode():
                out = self.model.generate(
                    input_ids=enc["input_ids"],
                    attention_mask=enc["attention_mask"],
                    num_beams=beams,
                    max_new_tokens=new_tokens,
                    no_repeat_ngram_size=s.no_repeat_ngram_size,
                    early_stopping=beams > 1 or None,
                )
            per_item_ms = (time.perf_counter() - t0) * 1000 / len(idx)
            for i, text, n in zip(
                idx,
                self.tokenizer.batch_decode(out, skip_special_tokens=True),
                full_lens,
                strict=True,
            ):
                results[i] = SummaryResult(text.strip(), n > s.max_source_len, n, per_item_ms)
        return [r for r in results if r is not None]

    def summarize_one(self, dialogue: str, **overrides: int | None) -> SummaryResult:
        return self.summarize([dialogue], **overrides)[0]
