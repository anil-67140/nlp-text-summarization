import csv
import json

import pytest

from dialogue_summarizer.cli import build_parser, main

pytest.importorskip("rouge_score")


def test_parser_requires_command():
    with pytest.raises(SystemExit):
        build_parser().parse_args([])


def test_summarize_file(tiny_bundle, tmp_path, capsys):
    f = tmp_path / "chat.txt"
    f.write_text("Anna: lunch tomorrow\nBen: yes at noon")
    assert main(["summarize", str(f), "--model", str(tiny_bundle), "--json"]) == 0
    assert "summary" in json.loads(capsys.readouterr().out)


def test_missing_model_exit_code(tmp_path, capsys):
    f = tmp_path / "chat.txt"
    f.write_text("Anna: hi")
    assert main(["summarize", str(f), "--model", str(tmp_path / "none")]) == 1
    assert "DS_MODEL_PATH" in capsys.readouterr().err


def test_evaluate_report(tiny_bundle, tmp_path, capsys):
    src = tmp_path / "eval.csv"
    with src.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["dialogue", "summary"])
        w.writeheader()
        for _ in range(5):
            w.writerow(
                {
                    "dialogue": "Anna: lunch tomorrow\nBen: yes at noon",
                    "summary": "Anna and Ben have lunch.",
                }
            )
    out = tmp_path / "r.json"
    assert main(["evaluate", str(src), "--model", str(tiny_bundle), "--out", str(out)]) == 0
    report = json.loads(out.read_text())
    assert report["n"] == 5
    assert {"lead3", "model"} <= set(report["systems"])
    assert "lead3" in capsys.readouterr().out


def test_evaluate_rejects_bad_csv(tiny_bundle, tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("a,b\n1,2\n")
    assert main(["evaluate", str(bad), "--model", str(tiny_bundle)]) == 2
