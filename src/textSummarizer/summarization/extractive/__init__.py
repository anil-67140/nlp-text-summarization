"""Importing this package registers all extractive methods (see ``methods``)."""
from textSummarizer.summarization.extractive import methods  # noqa: F401  (registration side effect)
from textSummarizer.summarization.extractive.base import SentenceRankingSummarizer  # noqa: F401
from textSummarizer.summarization.extractive.methods import (  # noqa: F401
    CentroidSummarizer,
    EmbeddingSummarizer,
    FrequencySummarizer,
    LexRankSummarizer,
    LSASummarizer,
    LuhnSummarizer,
    PositionSummarizer,
    SumBasicSummarizer,
    TextRankSummarizer,
    TfidfSummarizer,
)

EXTRACTIVE_METHODS = ("frequency", "tfidf", "textrank", "lexrank", "lsa", "luhn", "sumbasic",
                      "position", "centroid", "embedding")
