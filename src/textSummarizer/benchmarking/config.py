from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

from textSummarizer.core.errors import ConfigurationError
from textSummarizer.core.types import SummaryOptions

GROUPS = ("extractive", "abstractive", "llm", "hybrid", "long_document")


class MethodSpec(BaseModel):
    name: str
    group: str
    enabled: bool = True
    params: dict[str, Any] = Field(default_factory=dict)
    note: str = ""

    @field_validator("group")
    @classmethod
    def _g(cls, v: str) -> str:
        if v not in GROUPS:
            raise ValueError(f"group must be one of {GROUPS}")
        return v


class DatasetRun(BaseModel):
    name: str
    split: str = "test"
    n: int = 100


class BenchmarkConfig(BaseModel):
    seed: int = 42
    workdir: str = "experiments/benchmark"
    reports_dir: str = "reports/evaluation"
    datasets: list[DatasetRun]
    options: dict[str, Any] = Field(default_factory=dict)
    metrics: list[str] | None = None
    methods: list[MethodSpec]

    @model_validator(mode="after")
    def _check(self) -> BenchmarkConfig:
        names = [m.name for m in self.methods]
        if len(set(names)) != len(names):
            raise ValueError("duplicate method names")
        return self

    def summary_options(self) -> SummaryOptions:
        return SummaryOptions(seed=self.seed, **self.options)


def load_config(path: str | Path) -> BenchmarkConfig:
    try:
        cfg = BenchmarkConfig.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")))
    except Exception as exc:
        raise ConfigurationError(f"Invalid benchmark config: {exc}") from exc
    _validate_methods(cfg)
    return cfg


def _validate_methods(cfg: BenchmarkConfig) -> None:
    import textSummarizer.summarization.abstractive  # noqa: F401
    import textSummarizer.summarization.extractive  # noqa: F401
    import textSummarizer.summarization.hybrid  # noqa: F401
    import textSummarizer.summarization.llm  # noqa: F401
    from textSummarizer.summarization.base import available_methods

    known = set(available_methods()) | {"map_reduce", "refine", "hierarchical", "stuff"}
    for m in cfg.methods:
        if m.name not in known:
            raise ConfigurationError(f"Unknown method '{m.name}'. Known: {sorted(known)}")
