import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import yaml

from textSummarizer.logging import logger


def _ns(obj: Any) -> Any:
    if isinstance(obj, dict):
        return SimpleNamespace(**{k: _ns(v) for k, v in obj.items()})
    return obj


def read_yaml(path_to_yaml: str | Path) -> SimpleNamespace:
    """Read a YAML file into an attribute-accessible namespace. Raises ValueError if empty."""
    with open(path_to_yaml, encoding="utf-8") as fh:
        content = yaml.safe_load(fh)
    if not content:
        raise ValueError(f"yaml file is empty: {path_to_yaml}")
    logger.info("yaml file loaded: %s", path_to_yaml)
    return _ns(content)


def create_directories(path_to_directories: list, verbose: bool = True) -> None:
    for path in path_to_directories:
        os.makedirs(path, exist_ok=True)
        if verbose:
            logger.info("created directory at: %s", path)


def get_size(path: str | Path) -> str:
    return f"~ {round(os.path.getsize(path) / 1024)} KB"
