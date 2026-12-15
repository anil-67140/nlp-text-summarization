"""Benchmark dataset registry and loaders. Licences come from configs/licenses.yaml (verified there), never
guessed here. `path_verified=False` means the Hugging Face id is our best knowledge but was not confirmed."""
from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from textSummarizer.core.errors import ConfigurationError
from textSummarizer.core.types import sha256_text


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    hf_path: str
    hf_config: str | None
    text_col: str
    summary_col: str
    domain: str
    language: str = "en"
    approx_size: str = ""
    path_verified: bool = False
    notes: str = ""

    @property
    def license(self) -> str | None:
        return dataset_license(self.name)


@dataclass(frozen=True)
class BenchItem:
    item_id: str
    source: str
    reference: str


DATASETS: dict[str, DatasetSpec] = {s.name: s for s in (
    DatasetSpec("cnn_dailymail", "abisee/cnn_dailymail", "3.0.0", "article", "highlights", "news",
                "~287k train", True, "References are bullet highlights; strong lead bias."),
    DatasetSpec("xsum", "EdinburghNLP/xsum", None, "document", "summary", "news", "~204k train", False,
                "One-sentence references that often contain facts absent from the article."),
    DatasetSpec("samsum", "knkarthick/samsum", None, "dialogue", "summary", "dialogue", "~14.7k train", False,
                "Chat dialogues. Licence restricts commercial use and derivatives; see configs/licenses.yaml."),
    DatasetSpec("multi_news", "Awesome075/multi_news_parquet", None, "document", "summary", "multi-document news",
                "~45k train", False, "Documents are concatenated with a separator; licence limits use to research."),
    DatasetSpec("billsum", "FiscalNote/billsum", None, "text", "summary", "legal", "~23k", True,
                "US Congressional bills; long inputs."),
    DatasetSpec("arxiv-summarization", "ccdv/arxiv-summarization", "section", "article", "abstract", "scientific",
                "~215k", False, "Very long inputs; abstract as reference."),
    DatasetSpec("pubmed-summarization", "ccdv/pubmed-summarization", "section", "article", "abstract",
                "biomedical", "~133k", False, "Very long inputs; abstract as reference."),
    DatasetSpec("gov_report", "ccdv/govreport-summarization", None, "report", "summary", "government reports",
                "~19.5k", False, "Very long inputs."),
)}


def dataset_license(name: str) -> str | None:
    import yaml
    for p in (Path("configs/licenses.yaml"), Path(__file__).resolve().parents[3] / "configs" / "licenses.yaml"):
        if p.exists():
            entry = (yaml.safe_load(p.read_text()) or {}).get("datasets", {}).get(name)
            return entry.get("license") if entry else None
    return None


def fingerprint(items: list[BenchItem]) -> str:
    """Dataset version: hash of the exact sampled ids and texts."""
    return sha256_text("\n".join(f"{i.item_id}\t{i.source}\t{i.reference}" for i in items))[:16]


def load_jsonl(path: str | Path, name: str = "local") -> list[BenchItem]:
    items = []
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        row = json.loads(line)
        items.append(BenchItem(row.get("id") or f"{name}:{n}", row["source"], row.get("reference", "")))
    return items


def load_benchmark(name: str, split: str = "test", n: int = 100, seed: int = 42,
                   cache_dir: str | Path | None = None) -> list[BenchItem]:
    if name not in DATASETS:
        raise ConfigurationError(f"Unknown dataset '{name}'. Known: {sorted(DATASETS)}")
    spec = DATASETS[name]
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ConfigurationError("Dataset download needs: pip install 'textSummarizer[eval]'") from exc
    try:
        ds: Any = load_dataset(spec.hf_path, spec.hf_config, split=split, cache_dir=str(cache_dir) if cache_dir else None)
    except Exception as exc:  # noqa: BLE001 - network/auth/path problems surface as one clear error
        raise ConfigurationError(
            f"Could not load '{spec.hf_path}' ({type(exc).__name__}). Check connectivity and the dataset id"
            f"{'' if spec.path_verified else ' (this id is unverified)'}.") from exc
    idx = sorted(random.Random(seed).sample(range(len(ds)), min(n, len(ds))))  # noqa: S311 - seeded sampling, not crypto
    return [BenchItem(f"{name}:{split}:{i}", str(ds[i][spec.text_col]), str(ds[i][spec.summary_col])) for i in idx]
