from __future__ import annotations

import os
import platform
import shutil
import subprocess  # noqa: S404
from pathlib import Path
from typing import Any

import pandas as pd


def hardware_info() -> dict[str, Any]:
    gpu = "none"
    try:
        import torch
        if torch.cuda.is_available():
            gpu = torch.cuda.get_device_name(0)
    except Exception:  # noqa: BLE001
        if shutil.which("nvidia-smi"):
            try:
                gpu = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],  # noqa: S603,S607
                                     capture_output=True, text=True, timeout=10).stdout.strip() or "none"
            except Exception:  # noqa: BLE001
                gpu = "unknown"
    ram = None
    try:
        ram = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9, 1)
    except (ValueError, OSError, AttributeError):
        pass
    return {"platform": platform.platform(), "python": platform.python_version(), "cpu_count": os.cpu_count(),
            "ram_gb": ram, "gpu": gpu}


def aggregate(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """One row per (method, metric): mean, std, n (pairs where the metric was available) and failures."""
    out = []
    methods = sorted({r["method"] for r in rows})
    for m in methods:
        mr = [r for r in rows if r["method"] == m]
        failures = sum(1 for r in mr if r.get("error"))
        ok = [r for r in mr if not r.get("error")]
        names = sorted({k for r in ok for k in r.get("metrics", {})})
        for name in names:
            vals = [r["metrics"][name] for r in ok if r["metrics"].get(name) is not None]
            if vals:
                s = pd.Series(vals, dtype=float)
                out.append({"method": m, "metric": name, "mean": s.mean(), "std": s.std(ddof=1) if len(s) > 1 else 0.0,
                            "n": len(s), "failures": failures})
        for name in ("elapsed_s", "input_tokens", "output_tokens", "est_cost_usd", "peak_mem_mb"):
            vals = [r[name] for r in ok if r.get(name) is not None]
            if vals:
                s = pd.Series(vals, dtype=float)
                out.append({"method": m, "metric": f"sys:{name}", "mean": s.mean(),
                            "std": s.std(ddof=1) if len(s) > 1 else 0.0, "n": len(s), "failures": failures})
    return pd.DataFrame(out, columns=["method", "metric", "mean", "std", "n", "failures"])


def to_markdown(df: pd.DataFrame) -> str:
    if df.empty:
        return "_No results._"
    wide = df.assign(cell=lambda d: d.apply(lambda r: f"{r['mean']:.3f} ± {r['std']:.3f} (n={int(r['n'])})", axis=1)
                     ).pivot(index="method", columns="metric", values="cell").fillna("—")
    fails = df.groupby("method")["failures"].max()
    wide.insert(0, "failures", fails.astype(int))
    return wide.reset_index().to_markdown(index=False)


def save_charts(df: pd.DataFrame, outdir: str | Path, title_suffix: str = "") -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    if df.empty:
        return paths
    piv = df.pivot(index="method", columns="metric", values="mean")
    n = int(df["n"].max())
    for metric in [c for c in ("rougeL", "rouge1", "rougeLsum") if c in piv.columns][:1]:
        fig, ax = plt.subplots(figsize=(8, 0.5 * len(piv) + 2))
        piv[metric].sort_values().plot.barh(ax=ax)
        ax.set_title(f"{metric} by method (n={n}) {title_suffix}".strip())
        ax.set_xlabel(f"{metric} (higher is better; never judge on one metric)")
        fig.tight_layout()
        p = out / f"{metric}_by_method.png"
        fig.savefig(p, dpi=130)
        plt.close(fig)
        paths.append(p)
        if "sys:elapsed_s" in piv.columns:
            fig, ax = plt.subplots(figsize=(7, 5))
            ax.scatter(piv["sys:elapsed_s"], piv[metric])
            for m, row in piv.iterrows():
                ax.annotate(str(m), (row["sys:elapsed_s"], row[metric]), fontsize=7)
            ax.set_xlabel("mean seconds per document")
            ax.set_ylabel(metric)
            ax.set_title(f"Quality vs latency (n={n}) {title_suffix}".strip())
            fig.tight_layout()
            p = out / f"{metric}_vs_latency.png"
            fig.savefig(p, dpi=130)
            plt.close(fig)
            paths.append(p)
    return paths


def side_by_side(rows: list[dict[str, Any]], item_id: str) -> list[dict[str, Any]]:
    return [{"method": r["method"], "summary": r.get("summary", ""), "error": r.get("error"),
             "metrics": r.get("metrics", {})} for r in rows if r["item_id"] == item_id]
