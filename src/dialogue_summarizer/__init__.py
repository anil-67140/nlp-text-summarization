"""Dialogue summarization with a fine-tuned FLAN-T5 model."""

from importlib.metadata import PackageNotFoundError, version

from dialogue_summarizer.config import Settings, get_settings
from dialogue_summarizer.errors import InputTooLongError, ModelNotFoundError, SummarizerError
from dialogue_summarizer.model import Summarizer, SummaryResult

try:
    __version__ = version("dialogue-summarizer")
except PackageNotFoundError:  # running from a source tree that is not installed
    __version__ = "0.0.0+local"

__all__ = [
    "InputTooLongError",
    "ModelNotFoundError",
    "Settings",
    "Summarizer",
    "SummarizerError",
    "SummaryResult",
    "__version__",
    "get_settings",
]
