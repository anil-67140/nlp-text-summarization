"""End-to-end, resumable experiment pipeline (what the Colab notebook runs).

Stages, each checkpointed under <root> with atomic writes and sha256 manifests:
  1. datasets     download/sample benchmark data      -> <root>/datasets
  2. preprocess   validate items, drop empties/dupes  -> <root>/processed
  3. benchmark    per-(method,item) generate + eval   -> <root>/experiments/<dataset>
  4. report       tables, charts, manifest            -> <root>/reports
Runtime disconnects lose at most the single in-flight (method,item) pair: finished artifacts are re-verified by
hash on resume and reused; corrupted or partial ones are recomputed. Completed artifacts are never overwritten.
"""
from __future__ import annotations

import platform
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Any

from textSummarizer.benchmarking.checkpoint import CheckpointStore
from textSummarizer.benchmarking.config import BenchmarkConfig
from textSummarizer.benchmarking.datasets import BenchItem, fingerprint, load_benchmark, load_jsonl
from textSummarizer.benchmarking.methods import build_factory
from textSummarizer.benchmarking.report import hardware_info, save_charts, to_markdown
from textSummarizer.benchmarking.runner import BenchmarkRunner
from textSummarizer.utils.io import atomic_write_json, atomic_write_text, stable_hash

Loader = Callable[[str, str, int, int], list[BenchItem]]
_PKGS = ("torch", "transformers", "sentence-transformers", "rouge-score", "bert-score", "datasets", "numpy", "mlflow")


def _versions() -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for p in _PKGS:
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            out[p] = None
    return out


def _items_to_json(items: list[BenchItem]) -> list[dict[str, str]]:
    return [{"id": i.item_id, "source": i.source, "reference": i.reference} for i in items]


def _items_from_json(rows: list[dict[str, str]]) -> list[BenchItem]:
    return [BenchItem(r["id"], r["source"], r["reference"]) for r in rows]


def run_pipeline(cfg: BenchmarkConfig, root: str | Path, *, jsonl: dict[str, str] | None = None,
                 loader: Loader | None = None, methods: list[str] | None = None, embedder: Any = None,
                 nli: Any = None, bertscore_fn: Any = None, tracker: Any = None, resume: bool = True,
                 limit: int | None = None) -> dict[str, Any]:
    """`jsonl` maps dataset name -> local JSONL path (use your own data instead of Hugging Face).
    `methods` restricts to a subset of configured method names. Returns a summary dict."""
    root = Path(root)
    cfg_hash = stable_hash(cfg.model_dump())
    ds_store = CheckpointStore(root / "datasets", cfg_hash)
    pp_store = CheckpointStore(root / "processed", cfg_hash)
    loader = loader or (lambda n, split, k, seed: load_benchmark(n, split, k, seed, root / "hf_cache"))
    specs = [m for m in cfg.methods if m.enabled and (not methods or m.name in methods)]
    factories = {m.name: build_factory(m) for m in specs}
    summary: dict[str, Any] = {"datasets": {}, "stages": {}}

    # ---- 1. datasets ------------------------------------------------------------------------------
    for ds in cfg.datasets:
        n = min(ds.n, limit) if limit else ds.n
        key = f"{ds.name}-{ds.split}-{n}-{cfg.seed}"
        if resume and ds_store.is_done("datasets", key):
            continue
        items = load_jsonl(jsonl[ds.name], ds.name)[:n] if jsonl and ds.name in jsonl else loader(
            ds.name, ds.split, n, cfg.seed)
        ds_store.write("datasets", key, {"items": _items_to_json(items), "fingerprint": fingerprint(items),
                                         "n": len(items)}, force=not resume)
    summary["stages"]["datasets"] = "done"

    # ---- 2. preprocess ----------------------------------------------------------------------------
    for ds in cfg.datasets:
        n = min(ds.n, limit) if limit else ds.n
        key = f"{ds.name}-{ds.split}-{n}-{cfg.seed}"
        if resume and pp_store.is_done("processed", key):
            continue
        raw = _items_from_json(ds_store.read("datasets", key)["items"])
        seen, kept, dropped = set(), [], []
        for it in raw:
            if not it.source.strip():
                dropped.append({"id": it.item_id, "reason": "empty source"})
            elif it.source in seen:
                dropped.append({"id": it.item_id, "reason": "duplicate source"})
            else:
                seen.add(it.source)
                kept.append(it)
        lens = sorted(len(i.source.split()) for i in kept)
        stats = {"n_raw": len(raw), "n_kept": len(kept), "dropped": dropped,
                 "words_min": lens[0] if lens else 0, "words_median": lens[len(lens) // 2] if lens else 0,
                 "words_max": lens[-1] if lens else 0}
        pp_store.write("processed", key, {"items": _items_to_json(kept), "stats": stats,
                                          "fingerprint": fingerprint(kept)}, force=not resume)
    summary["stages"]["preprocess"] = "done"

    # ---- 3 + 4. benchmark and report --------------------------------------------------------------
    for ds in cfg.datasets:
        n = min(ds.n, limit) if limit else ds.n
        key = f"{ds.name}-{ds.split}-{n}-{cfg.seed}"
        items = _items_from_json(pp_store.read("processed", key)["items"])
        runner = BenchmarkRunner(str(root / "experiments" / ds.name), items, factories, cfg.summary_options(),
                                 set(cfg.metrics) if cfg.metrics else None, embedder=embedder, nli=nli,
                                 bertscore_fn=bertscore_fn, tracker=tracker)
        df = runner.run(resume=resume)
        out = root / "reports" / ds.name
        header = (f"# {ds.name} ({ds.split}, n={len(items)}; dataset version {runner.dataset_version})\n\n"
                  f"Metrics marked sys: are system measurements. Automatic metrics are not human judgements.\n\n")
        atomic_write_text(out / "results.md", header + to_markdown(df) + "\n")
        save_charts(df, out / "figures", f"[{ds.name}]")
        atomic_write_json(out / "aggregate.json", {"table": df.to_dict(orient="records"),
                                                   "dataset_version": runner.dataset_version})
        summary["datasets"][ds.name] = {"n": len(items), "version": runner.dataset_version,
                                        "failures": int(df["failures"].max()) if not df.empty else None,
                                        "verify": {k: len(v) for k, v in runner.store.verify().items()}}
    summary["stages"]["benchmark"] = summary["stages"]["report"] = "done"

    manifest = {"created_at": datetime.now(UTC).isoformat(), "config_hash": cfg_hash,
                "config": cfg.model_dump(), "python": sys.version.split()[0], "platform": platform.platform(),
                "hardware": hardware_info(), "package_versions": _versions(), "summary": summary,
                "methods_run": sorted(factories)}
    atomic_write_json(root / "experiment_manifest.json", manifest)
    return summary
