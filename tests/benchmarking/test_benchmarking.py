import json
import subprocess
import sys

import pytest
import yaml

from textSummarizer.benchmarking import BenchItem, BenchmarkRunner, CheckpointStore, load_jsonl
from textSummarizer.benchmarking.config import load_config
from textSummarizer.benchmarking.datasets import DATASETS, fingerprint
from textSummarizer.benchmarking.report import aggregate, side_by_side, to_markdown
from textSummarizer.core.errors import CheckpointError, ConfigurationError
from textSummarizer.core.types import SummaryOptions, SummaryResult, UsageStats
from textSummarizer.summarization.base import Summarizer

ITEMS = [BenchItem(f"d:{i}", f"The council approved budget number {i} on Monday. It adds routes. Taxes may rise.",
                   f"Council approved budget {i}.") for i in range(3)]


class Counting(Summarizer):
    name, category = "counting", "extractive"

    def __init__(self, fail_on=None):
        self.calls, self.fail_on = 0, fail_on

    def summarize(self, document, options=None):
        self.calls += 1
        if self.fail_on and self.fail_on in document.name:
            raise RuntimeError("boom with PRIVATE TEXT")
        return SummaryResult(text=document.text.split(".")[0] + ".", method=self.name, category="extractive",
                             usage=UsageStats(input_tokens=10, output_tokens=3, calls=1))


def runner(tmp_path, m=None, items=ITEMS, **kw):
    return BenchmarkRunner(str(tmp_path), items, m or {"c": lambda: Counting()}, SummaryOptions(max_words=20),
                           metrics={"rouge1", "rougeL", "compression_ratio"}, **kw)


def test_run_aggregate_and_fairness_metadata(tmp_path):
    df = runner(tmp_path).run()
    assert {"rouge1", "rougeL", "sys:elapsed_s"} <= set(df.metric) and (df.n == 3).all()
    assert "c" in to_markdown(df)


def test_resume_skips_completed_pairs(tmp_path):
    c1 = Counting()
    runner(tmp_path, {"c": lambda: c1}).run()
    assert c1.calls == 3
    c2 = Counting()
    runner(tmp_path, {"c": lambda: c2}).run(resume=True)
    assert c2.calls == 0
    c3 = Counting()
    runner(tmp_path, {"c": lambda: c3}).run(resume=False)
    assert c3.calls == 3


def test_failure_isolation_without_leaking_text(tmp_path):
    r = runner(tmp_path, {"c": lambda: Counting(fail_on="d:1")})
    df = r.run()
    bad = [x for x in r.rows if x.get("error")]
    assert len(bad) == 1 and bad[0]["error"] == "RuntimeError" and "PRIVATE" not in json.dumps(bad)
    assert df[df.metric == "rouge1"].n.iloc[0] == 2 and df.failures.max() == 1


def test_method_factory_failure_recorded_for_all_items(tmp_path):
    def broken():
        raise ConfigurationError("torch missing")
    r = runner(tmp_path, {"c": lambda: Counting(), "heavy": broken})
    r.run()
    assert sum(1 for x in r.rows if x["method"] == "heavy" and x["error"] == "ConfigurationError") == 3


def test_corruption_is_detected_and_recomputed(tmp_path):
    runner(tmp_path).run()
    store = CheckpointStore(tmp_path)
    key = next(k for k in store.manifest if k.startswith("generation/"))
    path = tmp_path / store.manifest[key]["path"]
    data = bytearray(path.read_bytes())
    data[10] ^= 0xFF
    path.write_bytes(bytes(data))
    assert key in CheckpointStore(tmp_path).verify()["corrupted"]
    c = Counting()
    runner(tmp_path, {"c": lambda: c}).run()
    assert c.calls == 1  # only the corrupted pair was regenerated
    assert not CheckpointStore(tmp_path).verify()["corrupted"]


def test_atomic_write_survives_crash_and_ignores_stale_tmp(tmp_path, monkeypatch):
    store = CheckpointStore(tmp_path)
    store.write("s", "k", {"v": 1})
    import os as _os
    real = _os.replace
    monkeypatch.setattr("textSummarizer.utils.io.os.replace", lambda *a: (_ for _ in ()).throw(OSError("crash")))
    with pytest.raises(OSError):
        store.write("s", "k", {"v": 2}, force=True)
    monkeypatch.setattr("textSummarizer.utils.io.os.replace", real)
    assert not list((tmp_path / "s").glob("*.tmp"))  # temp file cleaned up
    (tmp_path / "s" / ".junk.tmp").write_text("partial")  # a stale temp from an earlier crash is ignored
    fresh = CheckpointStore(tmp_path)
    assert fresh.verify() == {"ok": ["s/k"], "missing": [], "corrupted": []}
    assert fresh.read("s", "k") == {"v": 1}  # the crash did not damage the previous valid artifact


def test_force_archives_old_artifact_and_valid_artifact_not_overwritten(tmp_path):
    s = CheckpointStore(tmp_path)
    p = s.write("s", "k", {"v": 1})
    s.write("s", "k", {"v": 2})  # no force: kept
    assert s.read("s", "k") == {"v": 1}
    s.write("s", "k", {"v": 3}, force=True)
    assert s.read("s", "k") == {"v": 3} and list(p.parent.glob("*archived*"))
    with pytest.raises(CheckpointError):
        s.read("s", "missing")


def test_fairness_and_validation(tmp_path):
    with pytest.raises(ValueError):
        BenchmarkRunner(str(tmp_path), [], {})
    with pytest.raises(ValueError):
        BenchmarkRunner(str(tmp_path), [ITEMS[0], ITEMS[0]], {})
    other = [BenchItem("d:0", "different text", "ref")]
    assert fingerprint(ITEMS) != fingerprint(other)
    r1, r2 = runner(tmp_path / "a"), runner(tmp_path / "b", items=other)
    assert r1.dataset_version != r2.dataset_version


def test_side_by_side_and_aggregate_only_counts_available(tmp_path):
    r = runner(tmp_path)
    r.run()
    assert side_by_side(r.rows, "d:0")[0]["method"] == "c"
    assert aggregate([]).empty


def test_default_config_has_at_least_ten_valid_methods_and_rejects_unknown(tmp_path):
    cfg = load_config("configs/benchmark.yaml")
    assert len(cfg.methods) >= 10 and {m.group for m in cfg.methods} == {
        "extractive", "abstractive", "llm", "hybrid", "long_document"}
    assert next(m for m in cfg.methods if m.name == "llm").enabled is False
    bad = yaml.safe_load(open("configs/benchmark.yaml"))
    bad["methods"].append({"name": "nope", "group": "extractive"})
    p = tmp_path / "bad.yaml"
    p.write_text(yaml.safe_dump(bad))
    with pytest.raises(ConfigurationError):
        load_config(p)
    assert set(DATASETS) >= {"cnn_dailymail", "samsum", "billsum", "multi_news"}
    assert DATASETS["samsum"].license == "cc-by-nc-nd-4.0"


def test_cli_end_to_end_offline_with_real_extractive_methods(tmp_path):
    data = tmp_path / "tiny.jsonl"
    docs = [{"id": f"t{i}", "source": " ".join(f"Sentence {j} about topic{j % 3} and the city budget {i}."
                                                for j in range(14)), "reference": f"The city budget {i}."}
            for i in range(3)]
    data.write_text("\n".join(json.dumps(d) for d in docs))
    cfg = yaml.safe_load(open("configs/benchmark.yaml"))
    cfg.update(workdir=str(tmp_path / "wd"), reports_dir=str(tmp_path / "rep"), metrics=["rouge1", "rougeL",
               "compression_ratio", "redundancy"])
    cp = tmp_path / "cfg.yaml"
    cp.write_text(yaml.safe_dump(cfg))
    cmd = [sys.executable, "scripts/run_benchmark.py", "--config", str(cp), "--local-jsonl", str(data),
           "--methods", "textrank", "lexrank", "tfidf"]
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    assert out.returncode == 0, out.stderr[-2000:]
    assert "textrank" in out.stdout and (tmp_path / "rep" / "local" / "results.md").exists()
    assert list((tmp_path / "rep" / "local" / "figures").glob("*.png"))
    v = subprocess.run([sys.executable, "scripts/run_benchmark.py", "--config", str(cp), "--workdir",
                        str(tmp_path / "wd" / "local"), "--verify-only"], capture_output=True, text=True)
    assert v.returncode == 0, v.stdout + v.stderr


def test_load_jsonl_and_dvc_yaml_valid(tmp_path):
    p = tmp_path / "a.jsonl"
    p.write_text('{"source": "a b c", "reference": "a"}\n\n{"id": "x", "source": "d", "reference": "e"}\n')
    items = load_jsonl(p, "loc")
    assert [i.item_id for i in items] == ["loc:0", "x"]
    dvc = yaml.safe_load(open("dvc.yaml"))
    assert {"fetch_data", "benchmark", "report"} <= set(dvc["stages"]) and all("cmd" in s for s in dvc["stages"].values())
