import json

import pytest
import yaml

from textSummarizer.benchmarking.checkpoint import CheckpointStore
from textSummarizer.benchmarking.config import BenchmarkConfig
from textSummarizer.benchmarking.pipeline import run_pipeline

DOCS = [{"id": f"t{i}", "source": " ".join(f"Sentence {j} about topic{j % 3} and the city budget {i}." for j in range(12)),
         "reference": f"City budget {i}."} for i in range(4)]
DOCS.append({"id": "dup", "source": DOCS[0]["source"], "reference": "dup"})
DOCS.append({"id": "empty", "source": "   ", "reference": "x"})


@pytest.fixture
def setup(tmp_path):
    p = tmp_path / "data.jsonl"
    p.write_text("\n".join(json.dumps(d) for d in DOCS))
    cfg = BenchmarkConfig.model_validate({
        "seed": 1, "datasets": [{"name": "demo", "n": 10}], "options": {"length": "short", "temperature": 0.0},
        "metrics": ["rouge1", "rougeL", "compression_ratio"],
        "methods": [{"name": "textrank", "group": "extractive"}, {"name": "lsa", "group": "extractive"}]})
    return tmp_path / "drive", {"demo": str(p)}, cfg


def test_full_run_writes_all_artifacts_and_manifest(setup):
    root, jl, cfg = setup
    out = run_pipeline(cfg, root, jsonl=jl)
    assert out["datasets"]["demo"]["n"] == 4  # duplicate + empty dropped, and reported
    pp = CheckpointStore(root / "processed").read("processed", "demo-test-10-1")
    assert pp["stats"]["n_raw"] == 6 and {d["reason"] for d in pp["stats"]["dropped"]} == {"empty source",
                                                                                          "duplicate source"}
    assert (root / "reports" / "demo" / "results.md").exists() and list((root / "reports" / "demo" / "figures").glob("*.png"))
    man = json.loads((root / "experiment_manifest.json").read_text())
    assert man["methods_run"] == ["lsa", "textrank"] and man["hardware"] and "python" in man
    assert out["datasets"]["demo"]["verify"]["corrupted"] == 0 and out["datasets"]["demo"]["verify"]["missing"] == 0


def test_resume_after_crash_reuses_finished_work(setup, monkeypatch):
    root, jl, cfg = setup
    import textSummarizer.summarization.extractive.methods as M
    calls = {"n": 0}
    orig = M.TextRankSummarizer.summarize

    def flaky(self, doc, options=None):
        calls["n"] += 1
        if calls["n"] == 3:
            raise KeyboardInterrupt  # simulates the Colab runtime dying mid-run (not an Exception subclass)
        return orig(self, doc, options)

    monkeypatch.setattr(M.TextRankSummarizer, "summarize", flaky)
    with pytest.raises(KeyboardInterrupt):
        run_pipeline(cfg, root, jsonl=jl)
    done_before = len(list((root / "experiments" / "demo" / "generation").glob("*.json")))
    assert done_before == 2
    monkeypatch.setattr(M.TextRankSummarizer, "summarize", orig)
    counted = {"n": 0}

    def counting(self, doc, options=None):
        counted["n"] += 1
        return orig(self, doc, options)

    monkeypatch.setattr(M.TextRankSummarizer, "summarize", counting)
    out = run_pipeline(cfg, root, jsonl=jl)
    assert counted["n"] == 2  # only the 2 unfinished textrank pairs were recomputed
    assert out["datasets"]["demo"]["failures"] == 0


def test_second_run_recomputes_nothing_and_fresh_start_does(setup, monkeypatch):
    root, jl, cfg = setup
    run_pipeline(cfg, root, jsonl=jl)
    import textSummarizer.summarization.extractive.methods as M
    orig, n = M.TextRankSummarizer.summarize, {"c": 0}

    def counting(self, doc, options=None):
        n["c"] += 1
        return orig(self, doc, options)

    monkeypatch.setattr(M.TextRankSummarizer, "summarize", counting)
    run_pipeline(cfg, root, jsonl=jl)
    assert n["c"] == 0
    run_pipeline(cfg, root, jsonl=jl, resume=False)
    assert n["c"] == 4


def test_method_subset_loader_injection_and_limit(setup):
    root, _, cfg = setup
    from textSummarizer.benchmarking.datasets import BenchItem
    seen = {}

    def loader(name, split, n, seed):
        seen["args"] = (name, split, n, seed)
        return [BenchItem(f"{name}:{i}", f"Alpha beta gamma delta {i}. Epsilon zeta eta theta {i}. "
                          f"Iota kappa lambda mu {i}. Nu xi omicron pi {i}.", "ref") for i in range(n)]

    out = run_pipeline(cfg, root, loader=loader, methods=["textrank"], limit=3)
    assert seen["args"] == ("demo", "test", 3, 1) and out["datasets"]["demo"]["n"] == 3
    assert json.loads((root / "experiment_manifest.json").read_text())["methods_run"] == ["textrank"]


def test_default_config_file_is_loadable_for_pipeline():
    from textSummarizer.benchmarking.config import load_config
    cfg = load_config("configs/benchmark.yaml")
    assert yaml.safe_load(open("configs/benchmark.yaml"))["seed"] == cfg.seed and cfg.datasets
