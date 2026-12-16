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
        started = time.perf_counter()
        tokenizer = AutoTokenizer.from_pretrained(str(path))
        model = AutoModelForSeq2SeqLM.from_pretrained(
            str(path), dtype=torch.float32
        )  # fp32: T5 is unstable in fp16
        logger.info(
            "model loaded path=%s device=%s seconds=%.1f",
            path,
            device,
            time.perf_counter() - started,
        )
        return cls(model, tokenizer, settings, device)

    # ------------------------------------------------------------------------------------------
    def summarize(self, dialogues: Sequence[str]) -> list[SummaryResult]:
        """Summarise many dialogues. Output order matches input order. Empty inputs give ''."""
        s = self.settings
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
                    num_beams=s.num_beams,
                    max_new_tokens=s.max_new_tokens,
                    no_repeat_ngram_size=s.no_repeat_ngram_size,
                    early_stopping=s.num_beams > 1 or None,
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

    def summarize_one(self, dialogue: str) -> SummaryResult:
        return self.summarize([dialogue])[0]
