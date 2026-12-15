"""Training-pipeline logger. No handlers, files or directories are created at import time; entry points call
textSummarizer.utils.logging.configure_logging()."""
from textSummarizer.utils.logging import get_logger

logger = get_logger("training")
