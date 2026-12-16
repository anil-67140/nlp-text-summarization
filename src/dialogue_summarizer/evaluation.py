"""Reproducible evaluation: ROUGE with bootstrap confidence intervals, plus a Lead-3 baseline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Sequence

METRICS = ("rouge1", "rouge2", "rougeL")


@dataclass(frozen=True)
class MetricCI:
    mean: float
    low: float
    high: float


def bootstrap_ci(
    values: Sequence[float], n_boot: int = 1000, alpha: float = 0.05, seed: int = 0
) -> MetricCI:
    """Percentile bootstrap CI of the mean."""
    v = np.asarray(values, dtype=float)
    if v.size == 0:
        raise ValueError("cannot compute a confidence interval of zero values")
    idx = np.random.default_rng(seed).integers(0, v.size, size=(n_boot, v.size))
    means = v[idx].mean(axis=1)
    return MetricCI(
        float(v.mean()),
        float(np.quantile(means, alpha / 2)),
        float(np.quantile(means, 1 - alpha / 2)),
    )


def rouge_per_example(
    predictions: Sequence[str], references: Sequence[str]
) -> dict[str, list[float]]:
    """ROUGE F1 x100 per example (stemming on), using Google's reference implementation."""
    from rouge_score import rouge_scorer  # optional dependency: pip install '.[eval]'

    if len(predictions) != len(references):
        raise ValueError("predictions and references must have the same length")
    scorer = rouge_scorer.RougeScorer(list(METRICS), use_stemmer=True)
    out: dict[str, list[float]] = {m: [] for m in METRICS}
    for pred, ref in zip(predictions, references, strict=True):
        scores = scorer.score(ref, pred)  # (target, prediction)
        for m in METRICS:
            out[m].append(100 * scores[m].fmeasure)
    return out


def score_system(predictions: Sequence[str], references: Sequence[str]) -> dict[str, MetricCI]:
    per = rouge_per_example(predictions, references)
    return {m: bootstrap_ci(per[m]) for m in METRICS}


def intervals_overlap(a: MetricCI, b: MetricCI) -> bool:
    return not (a.low > b.high or b.low > a.high)
