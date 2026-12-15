"""Catalogue of supported seq2seq summarization checkpoints.

Parameter counts are approximate (millions) and for orientation only. Licences are left as
"UNVERIFIED": a researcher records verified licences in configs/licenses.yaml -- do not guess here.
"""
from __future__ import annotations

from dataclasses import dataclass

from textSummarizer.core.errors import ConfigurationError


@dataclass(frozen=True)
class ModelSpec:
    key: str
    hf_id: str
    family: str  # bart | pegasus | t5 | longt5 | led | mt5 | custom
    approx_params_m: int | None
    max_input_tokens: int
    languages: tuple[str, ...] = ("en",)
    task_prefix: str = ""
    license: str = "UNVERIFIED"
    notes: str = ""


def _s(key: str, hf_id: str, family: str, params: int | None, max_in: int, **kw) -> ModelSpec:
    return ModelSpec(key, hf_id, family, params, max_in, **kw)


MODEL_SPECS: dict[str, ModelSpec] = {
    s.key: s
    for s in (
        _s("distilbart-cnn-12-6", "sshleifer/distilbart-cnn-12-6", "bart", 306, 1024,
           notes="Distilled BART; news-style (CNN/DailyMail) training."),
        _s("bart-large-cnn", "facebook/bart-large-cnn", "bart", 406, 1024,
           notes="News-style (CNN/DailyMail) training."),
        _s("pegasus-cnn_dailymail", "google/pegasus-cnn_dailymail", "pegasus", 568, 1024,
           notes="News-style (CNN/DailyMail) training."),
        _s("pegasus-xsum", "google/pegasus-xsum", "pegasus", 568, 512,
           notes="Produces very short single-sentence summaries by design."),
        _s("t5-base", "t5-base", "t5", 223, 512, task_prefix="summarize: "),
        _s("flan-t5-base", "google/flan-t5-base", "t5", 248, 512, task_prefix="summarize: ",
           notes="512 is a nominal limit (relative position encodings); longer inputs are untested here."),
        _s("long-t5-tglobal-base", "google/long-t5-tglobal-base", "longt5", 250, 4096,
           notes="Pretrained, not summarization-fine-tuned: fine-tune before relying on it."),
        _s("led-base-16384", "allenai/led-base-16384", "led", 162, 16384,
           notes="Long-input encoder; not summarization-fine-tuned out of the box."),
        _s("mt5-multilingual-xlsum", "csebuetnlp/mT5_multilingual_XLSum", "mt5", 580, 512,
           languages=("multilingual",), notes="Multilingual; see model card for covered languages."),
    )
}

LOCAL_PREFIX = "local:"


def get_spec(model: str, *, max_input_tokens: int = 1024, family: str = "custom") -> ModelSpec:
    """Resolve a catalogue key, or `local:<path>` for the user's own fine-tuned checkpoint."""
    if model in MODEL_SPECS:
        return MODEL_SPECS[model]
    if model.startswith(LOCAL_PREFIX):
        path = model[len(LOCAL_PREFIX):]
        if not path:
            raise ConfigurationError("'local:' model spec needs a path, e.g. local:artifacts/my-model.")
        return ModelSpec(key=model, hf_id=path, family=family, approx_params_m=None,
                         max_input_tokens=max_input_tokens, notes="User-supplied checkpoint.")
    raise ConfigurationError(f"Unknown abstractive model '{model}'. Known: {sorted(MODEL_SPECS)} or 'local:<path>'.")
