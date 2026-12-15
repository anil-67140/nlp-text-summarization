"""Importing registers `abstractive:<model>` factories; no model is loaded until summarize() is called."""
from textSummarizer.summarization.abstractive.specs import MODEL_SPECS, ModelSpec, get_spec  # noqa: F401
from textSummarizer.summarization.abstractive.summarizer import HFSeq2SeqSummarizer  # noqa: F401
