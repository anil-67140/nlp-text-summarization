"""Experiment tracking. Uses MLflow when installed, otherwise a no-op (with one warning). Raw document text is
never logged unless Settings.log_document_content is explicitly enabled."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from textSummarizer.core.settings import Settings, get_settings
from textSummarizer.utils.logging import get_logger

log = get_logger("tracking")
_TEXT_KEYS = ("text", "document", "source", "summary", "reference", "prompt_text")


class Tracker:
    def __init__(self, settings: Settings | None = None, experiment: str = "text-summarizer"):
        self.settings = settings or get_settings()
        self.active = False
        self._mlflow: Any = None
        try:
            import mlflow
            mlflow.set_tracking_uri(self.settings.mlflow_tracking_uri)
            mlflow.set_experiment(experiment)
            self._mlflow = mlflow
            self.active = True
        except Exception as exc:  # noqa: BLE001
            log.warning("MLflow unavailable (%s); tracking is a no-op.", type(exc).__name__)

    def _guard(self, d: dict[str, Any]) -> dict[str, Any]:
        if self.settings.log_document_content:
            return d
        return {k: v for k, v in d.items() if k.split(".")[-1] not in _TEXT_KEYS}

    def start_run(self, name: str, tags: dict[str, str] | None = None) -> None:
        if self.active:
            self._mlflow.start_run(run_name=name, tags=tags or {})

    def log_params(self, params: dict[str, Any]) -> None:
        if self.active:
            self._mlflow.log_params({k: str(v)[:250] for k, v in self._guard(params).items()})

    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        if self.active:
            self._mlflow.log_metrics({k.replace(":", "_"): float(v) for k, v in metrics.items()
                                      if v is not None}, step=step)

    def log_artifact(self, path: str | Path) -> None:
        if self.active and Path(path).exists():
            self._mlflow.log_artifact(str(path))

    def end_run(self) -> None:
        if self.active:
            self._mlflow.end_run()
