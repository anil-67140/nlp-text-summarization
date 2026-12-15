"""Document chunking: five strategies with exact offsets and a hard token bound."""
from textSummarizer.chunking.api import (
    STRATEGIES,
    ChunkReport,
    chunk_document,
    chunk_text,
    chunk_text_with_report,
    compare_strategies,
)

__all__ = ["STRATEGIES", "ChunkReport", "chunk_document", "chunk_text", "chunk_text_with_report",
           "compare_strategies"]
