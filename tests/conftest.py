"""Shared fixtures. A tiny randomly-initialised T5 + word-level tokenizer is built offline,
so the whole suite runs in seconds with no downloads and no GPU."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import PreTrainedTokenizerFast, T5Config, T5ForConditionalGeneration

from dialogue_summarizer.config import Settings
from dialogue_summarizer.model import Summarizer

CORPUS = (
    "Summarize this dialogue : Anna Ben lunch tomorrow yes at noon see you then "
    "printer jammed hi ok"
)


@pytest.fixture(scope="session")
def tiny_bundle(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("bundle")
    vocab = {"<pad>": 0, "</s>": 1, "<unk>": 2}
    for w in sorted(set(re.findall(r"\w+|[^\w\s]", CORPUS))):
        vocab.setdefault(w, len(vocab))
    tk = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tk.pre_tokenizer = pre_tokenizers.Whitespace()
    tk.post_processor = processors.TemplateProcessing(
        single="$A </s>", special_tokens=[("</s>", 1)]
    )
    tok = PreTrainedTokenizerFast(
        tokenizer_object=tk, pad_token="<pad>", eos_token="</s>", unk_token="<unk>"
    )
    cfg = T5Config(
        vocab_size=len(vocab),
        d_model=32,
        d_kv=8,
        d_ff=64,
        num_layers=1,
        num_decoder_layers=1,
        num_heads=4,
        decoder_start_token_id=0,
        pad_token_id=0,
        eos_token_id=1,
    )
    T5ForConditionalGeneration(cfg).save_pretrained(path)
    tok.save_pretrained(path)
    return path


@pytest.fixture
def settings(tiny_bundle: Path) -> Settings:
    return Settings(
        model_path=tiny_bundle,
        device="cpu",
        max_new_tokens=8,
        num_beams=2,
        batch_size=2,
        max_input_chars=500,
        max_batch_items=3,
        _env_file=None,
    )


@pytest.fixture(scope="session")
def tiny_summarizer(tiny_bundle: Path) -> Summarizer:
    return Summarizer.from_settings(
        Settings(
            model_path=tiny_bundle,
            device="cpu",
            max_new_tokens=8,
            num_beams=2,
            batch_size=2,
            _env_file=None,
        )
    )
