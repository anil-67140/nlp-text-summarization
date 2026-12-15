#!/usr/bin/env python
"""Run (or resume) the summarization benchmark.

  python scripts/run_benchmark.py --config configs/benchmark.yaml --limit 20
  python scripts/run_benchmark.py --config configs/benchmark.yaml --local-jsonl data/tiny.jsonl --methods textrank lexrank
  python scripts/run_benchmark.py --workdir experiments/benchmark --verify-only
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from textSummarizer.benchmarking.checkpoint import CheckpointStore
from textSummarizer.benchmarking.config import load_config
from textSummarizer.benchmarking.datasets import load_benchmark, load_jsonl
from textSummarizer.benchmarking.methods import build_factory
from textSummarizer.benchmarking.report import save_charts, to_markdown
from textSummarizer.benchmarking.runner import BenchmarkRunner
from textSummarizer.tracking import Tracker
from textSummarizer.utils.io import atomic_write_text
from textSummarizer.utils.logging import configure_logging


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/benchmark.yaml")
    ap.add_argument("--workdir", default=None)
    ap.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="max items per dataset")
    ap.add_argument("--local-jsonl", default=None, help="use a local JSONL ({id?, source, reference}) instead of HF")
    ap.add_argument("--methods", nargs="*", default=None, help="subset of method names to run")
    args = ap.parse_args(argv)
    configure_logging("INFO", json_logs=False)
    cfg = load_config(args.config)
    workdir = Path(args.workdir or cfg.workdir)
    if args.verify_only:
        report = CheckpointStore(workdir).verify()
        print({k: len(v) for k, v in report.items()})
        for k in report["corrupted"] + report["missing"]:
            print("PROBLEM:", k)
        return 1 if report["corrupted"] or report["missing"] else 0
    specs = [m for m in cfg.methods if m.enabled and (not args.methods or m.name in args.methods)]
    methods = {m.name: build_factory(m) for m in specs}
    tracker = Tracker()
    for ds in ([None] if args.local_jsonl else cfg.datasets):
        if ds is None:
            name, items = "local", load_jsonl(args.local_jsonl)
        else:
            name, items = ds.name, load_benchmark(ds.name, ds.split, min(ds.n, args.limit or ds.n), cfg.seed)
        if args.limit:
            items = items[: args.limit]
        runner = BenchmarkRunner(str(workdir / name), items, methods, cfg.summary_options(),
                                 set(cfg.metrics) if cfg.metrics else None, tracker=tracker)
        df = runner.run(resume=args.resume)
        out = Path(cfg.reports_dir) / name
        out.mkdir(parents=True, exist_ok=True)
        atomic_write_text(out / "results.md", f"# {name} (n={len(items)}, dataset version {runner.dataset_version})\n\n"
                          + to_markdown(df) + "\n")
        save_charts(df, out / "figures", f"[{name}]")
        print(f"\n== {name} (n={len(items)}) ==\n{to_markdown(df)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
