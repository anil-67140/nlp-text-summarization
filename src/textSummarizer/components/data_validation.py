import os
from pathlib import Path

from textSummarizer.entity import DataValidationConfig
from textSummarizer.logging import logger


class DataValidation:
    def __init__(self, config: DataValidationConfig):
        self.config = config

    def validate_all_files_exist(self) -> bool:
        """True only if EVERY required file is present (extra files are allowed but logged)."""
        present = set(os.listdir(self.config.data_dir)) if Path(self.config.data_dir).is_dir() else set()
        missing = [f for f in self.config.ALL_REQUIRED_FILES if f not in present]
        status = not missing
        Path(self.config.STATUS_FILE).write_text(
            f"Validation status: {status}\nmissing: {missing}\n", encoding="utf-8")
        if missing:
            logger.error("Missing required data files: %s", missing)
        return status



DataValiadtion = DataValidation  # alias for the original misspelled name
