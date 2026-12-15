"""Benchmark runner: identical inputs/options/seed for every method; one crash-safe checkpoint per
(method, item) for generation and again for evaluation; failures become rows, never silent drops."""
from __future__ import annotations

import time
import tracemalloc
from collections.abc import Callable
from dataclasses import asdict
from typing import Any

import pandas as pd

from textSummarizer.benchmarking.checkpoint import CheckpointStore
from textSummarizer.benchmarking.datasets import BenchItem, fingerprint
from textSummarizer.benchmarking.report import aggregate, hardware_info
from textSummarizer.core.types import Document, SummaryOptions
from textSummarizer.evaluation.metrics import evaluate_summary
from textSummarizer.summarization.base import Summarizer
from textSummarizer.utils.logging import get_logger

log = get_logger("benchmark")


class BenchmarkRunner:
    def __init__(self, workdir: str, items: list[BenchItem], methods: dict[str, Callable[[], Summarizer]],
                 options: SummaryOptions | None = None, metrics: set[str] | None = None, embedder: Any = None,
                 nli: Any = None, bertscore_fn: Any = None, tracker: Any = None, store: CheckpointStore | None = None):
        if not items:
            raise ValueError("No benchmark items.")
        if len({i.item_id for i in items}) != len(items):
            raise ValueError("Item ids must be unique.")
        self.items, self.methods = items, methods
        self.options = options or SummaryOptions()
        self.metrics, self.embedder, self.nli, self.bertscore_fn = metrics, embedder, nli, bertscore_fn
        self.tracker = tracker
        self.dataset_version = fingerprint(items)
        cfg = {"dataset": self.dataset_version, "options": asdict(self.options), "metrics": sorted(metrics or [])}
        self.store = store or CheckpointStore(workdir, cfg)

    def _generate(self, name: str, item: BenchItem, summarizer: Summarizer, force: bool) -> dict:
        key = f"{name}__{item.item_id}"
        if not force and self.store.is_done("generation", key):
            return self.store.read("generation", key)
        doc = Document.from_text(item.source, name=item.item_id)
        tracemalloc.start()
        t0 = time.perf_counter()
        try:
            res = summarizer.summarize(doc, self.options)
            row = {"method": name, "item_id": item.item_id, "summary": res.text, "category": res.category,
                   "model": res.model, "elapsed_s": time.perf_counter() - t0, "input_tokens": res.usage.input_tokens,
                   "output_tokens": res.usage.output_tokens,
                   "est_cost_usd": res.usage.est_cost_usd if res.metadata.get("cost_known", True) else None,
                   "warnings": res.warnings, "external": getattr(summarizer, "external", False),
                   "context_tokens": getattr(summarizer, "context_tokens", None), "error": None}
        except Exception as exc:  # noqa: BLE001 - recorded, not hidden; no document text in the row
            row = {"method": name, "item_id": item.item_id, "summary": "", "error": type(exc).__name__,
                   "elapsed_s": time.perf_counter() - t0}
            log.warning("pair failed", extra={"method": name, "item_id": item.item_id, "error": type(exc).__name__})
        finally:
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
        row["peak_mem_mb"] = round(peak / 1e6, 2)
        self.store.write("generation", key, row, force=force)
        return row

    def _evaluate(self, row: dict, item: BenchItem, force: bool) -> dict:
        key = f"{row['method']}__{item.item_id}"
        if row.get("error"):
            return {**row, "metrics": {}}
        if not force and self.store.is_done("evaluation", key):
            return self.store.read("evaluation", key)
        rep = evaluate_summary(row["summary"], reference=item.reference or None, source=item.source,
                               metrics=self.metrics, embedder=self.embedder, nli=self.nli,
                               bertscore_fn=self.bertscore_fn)
        full = {**row, "metrics": {k: v for k, v in rep.to_flat_dict().items() if v is not None}}
        self.store.write("evaluation", key, full, force=force)
        return full

    def run(self, resume: bool = True) -> pd.DataFrame:
        self.store.write("snapshot", "dataset", {"version": self.dataset_version, "n_items": len(self.items),
                                                  "item_ids": [i.item_id for i in self.items],
                                                  "options": asdict(self.options), "hardware": hardware_info()},
                         force=False)
        rows: list[dict] = []
        if self.tracker:
            self.tracker.start_run("benchmark", {"dataset_version": self.dataset_version})
        for name, factory in self.methods.items():
            try:
                summarizer = factory()
            except Exception as exc:  # noqa: BLE001 - e.g. torch missing: every pair is a recorded failure
                rows += [{"method": name, "item_id": i.item_id, "summary": "", "error": type(exc).__name__,
                          "metrics": {}} for i in self.items]
                continue
            for item in self.items:
                gen = self._generate(name, item, summarizer, force=not resume)
                rows.append(self._evaluate(gen, item, force=not resume))
        self.rows = rows
        df = aggregate(rows)
        self.store.write("aggregate", "results", {"rows": rows, "table": df.to_dict(orient="records"),
                                                   "dataset_version": self.dataset_version}, force=True)
        if self.tracker:
            for m in df["method"].unique() if not df.empty else []:
                sub = df[(df.method == m) & ~df.metric.str.startswith("sys:")]
                self.tracker.log_metrics({f"{m}.{r.metric}": r["mean"] for _, r in sub.iterrows()})
            self.tracker.end_run()
        return df
