import os
import re
from pathlib import Path

import pytest

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
gr = pytest.importorskip("gradio")
pd = pytest.importorskip("pandas")

from dialogue_summarizer import ui  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DIALOGUE = "Anna: lunch tomorrow\nBen: yes at noon"


def test_results_json_matches_docs():
    """The dashboard numbers must agree with the written results (single source of truth check)."""
    res = ui.load_results()
    docs = (ROOT / "docs" / "results.md").read_text(encoding="utf-8")
    for s in res["systems"]:
        for key in ("rouge1", "rouge2", "rougeL"):
            assert f"{s[key]:.1f}" in docs, (
                f"{s['name']} {key}={s[key]} missing from docs/results.md"
            )
    for row in res["rougeL_by_length"]:
        assert f"{row['rougeL']:.1f}" in docs


def test_frames_and_kpis():
    res = ui.load_results()
    sf = ui.systems_frame(res)
    assert len(sf) == 9
    assert set(sf["system"]) == {"Lead-3", "Zero-shot", "Fine-tuned"}
    assert set(sf["metric"]) == {"ROUGE-1", "ROUGE-2", "ROUGE-L"}
    assert list(ui.length_frame(res)["ROUGE-L"]) == [r["rougeL"] for r in res["rougeL_by_length"]]
    html = ui.kpi_html(res)
    assert "40.4" in html
    assert "+2.7" in html
    assert "confidence intervals separate" in html


def test_kpi_flags_overlap():
    res = ui.load_results()
    res["systems"][2]["rougeL_lo"] = 30.0
    assert "unproven" in ui.kpi_html(res)


def test_run_single(tiny_summarizer):
    summary, lead, stats = ui.run_single(tiny_summarizer, DIALOGUE, 2, 8)
    assert isinstance(summary, str)
    assert lead == "Anna: lunch tomorrow Ben: yes at noon"
    assert "tokens" in stats
    assert ui.run_single(tiny_summarizer, "   ", 2, 8)[0] == ""


def test_run_single_truncation_warning(tiny_summarizer):
    long_text = "\n".join(f"Anna: lunch tomorrow {i}" for i in range(400))[:19_000]
    *_, stats = ui.run_single(tiny_summarizer, long_text, 1, 8)
    assert "cut off" in stats


def test_run_single_without_model():
    with pytest.raises(gr.Error, match="No model"):
        ui.run_single(None, DIALOGUE, 2, 8)


def _csv(tmp_path, rows, col="dialogue"):
    p = tmp_path / "in.csv"
    pd.DataFrame({col: rows}).to_csv(p, index=False)
    return str(p)


def test_run_batch_ok_and_progress(tiny_summarizer, tmp_path):
    seen = []
    table, out_path, status = ui.run_batch(
        tiny_summarizer,
        _csv(tmp_path, [DIALOGUE, "", DIALOGUE]),
        1,
        100,
        lambda *a, **k: seen.append(a),
    )
    assert list(table.columns) == ["dialogue", "summary"]
    assert len(table) == 3
    assert table["summary"].iloc[1] == ""
    assert "Summarised 3" in status
    assert pd.read_csv(out_path, keep_default_na=False).shape == (3, 2)
    assert seen


def test_run_batch_row_limit(tiny_summarizer, tmp_path):
    table, _, status = ui.run_batch(tiny_summarizer, _csv(tmp_path, [DIALOGUE] * 5), 1, 2)
    assert len(table) == 2
    assert "first 2 of 5" in status


def test_run_batch_errors(tiny_summarizer, tmp_path):
    assert ui.run_batch(tiny_summarizer, None, 1, 10)[0] is None
    with pytest.raises(gr.Error, match="'dialogue' column"):
        ui.run_batch(tiny_summarizer, _csv(tmp_path, ["x"], col="text"), 1, 10)
    bad = tmp_path / "bad.csv"
    bad.write_bytes(b"\xff\xfe\x00\x00 not csv \x00")
    with pytest.raises(gr.Error):
        ui.run_batch(tiny_summarizer, str(bad), 1, 10)
    with pytest.raises(gr.Error, match="No model"):
        ui.run_batch(None, _csv(tmp_path, ["x"]), 1, 10)


def test_overrides_validated(tiny_summarizer):
    with pytest.raises(ValueError, match=">= 1"):
        tiny_summarizer.summarize([DIALOGUE], num_beams=0)


def test_app_serves_end_to_end(tiny_summarizer):
    """Launch the real server and call the summarise endpoint through Gradio's own client."""
    from gradio_client import Client

    demo = ui.build_demo(tiny_summarizer)
    _, url, _ = demo.launch(
        prevent_thread_lock=True, server_name="127.0.0.1", server_port=None, quiet=True
    )
    try:
        client = Client(url, verbose=False)
        summary, lead, stats = client.predict(DIALOGUE, 2, 16, api_name="/_go")
        assert isinstance(summary, str)
        assert lead.startswith("Anna")
        assert re.search(r"\d+ tokens", stats)
    finally:
        demo.close()


def test_app_builds_without_model():
    assert ui.build_demo(None) is not None


def test_slider_defaults_clamped_for_extreme_settings(tiny_summarizer):
    from dialogue_summarizer.config import Settings

    extreme = Settings(
        model_path=tiny_summarizer.settings.model_path,
        max_new_tokens=8,
        num_beams=12,
        _env_file=None,
    )
    assert ui.build_demo(None, settings=extreme) is not None


def test_slider_default_values_are_inside_range():
    from dialogue_summarizer.config import Settings

    extreme = Settings(max_new_tokens=8, num_beams=12, _env_file=None)
    demo = ui.build_demo(None, settings=extreme)
    sliders = [b for b in demo.blocks.values() if isinstance(b, gr.Slider)]
    assert len(sliders) == 3
    for sl in sliders:
        assert sl.minimum <= sl.value <= sl.maximum, (sl.label, sl.value)
