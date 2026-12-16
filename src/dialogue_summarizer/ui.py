"""Gradio dashboard: try the model, batch-summarise a CSV, and inspect the measured results.

Run with ``dialogue-summarizer ui`` (needs ``pip install -e ".[demo]"``).
"""

from __future__ import annotations

import json
import tempfile
from importlib.resources import files
from pathlib import Path
from typing import Any

import gradio as gr
import pandas as pd

from dialogue_summarizer.config import Settings, get_settings
from dialogue_summarizer.errors import SummarizerError
from dialogue_summarizer.model import Summarizer
from dialogue_summarizer.text import lead_k

EXAMPLES = [
    [
        "Anna: Are we still on for lunch tomorrow?\nBen: Yes! 12:30 at the usual place?\n"
        "Anna: Perfect. I'll book a table.\nBen: Great, see you then."
    ],
    [
        "Tom: The printer on floor 2 is jammed again\nLisa: Did you try opening the back tray?\n"
        "Tom: Yes, still stuck\nLisa: I'll call IT, they said they'd come by this afternoon\n"
        "Mark: Please use floor 3 until it's fixed"
    ],
    [
        "Sara: Did you finish the slides?\nOmar: Almost, I still need the budget chart\n"
        "Sara: The meeting is at 10 tomorrow\nOmar: I'll send them tonight\nSara: Thanks!"
    ],
]

PRIVACY_NOTE = (
    "Text you enter is processed by the model running on this machine. It is not stored by this app. "
    "Do not use it for confidential conversations on a shared deployment."
)


def load_results() -> dict[str, Any]:
    """Measured results shipped with the package (copied from the executed training notebook)."""
    raw = files("dialogue_summarizer").joinpath("assets/results.json").read_text(encoding="utf-8")
    data: dict[str, Any] = json.loads(raw)
    return data


# --------------------------------------------------------------------------- pure helpers (tested)
SHORT_NAMES = {
    "Lead-3 (rule-based)": "Lead-3",
    "Zero-shot FLAN-T5-small": "Zero-shot",
    "Fine-tuned FLAN-T5-small": "Fine-tuned",
}
SYSTEM_COLORS = {"Lead-3": "#8E9AAF", "Zero-shot": "#F2A541", "Fine-tuned": "#2F7DE1"}


def systems_frame(results: dict[str, Any]) -> pd.DataFrame:
    rows = [
        {"system": SHORT_NAMES.get(s["name"], s["name"]), "metric": label, "score": s[key]}
        for s in results["systems"]
        for key, label in (("rouge1", "ROUGE-1"), ("rouge2", "ROUGE-2"), ("rougeL", "ROUGE-L"))
    ]
    return pd.DataFrame(rows)


def length_frame(results: dict[str, Any]) -> pd.DataFrame:
    return pd.DataFrame(results["rougeL_by_length"]).rename(columns={"rougeL": "ROUGE-L"})


def kpi_html(results: dict[str, Any]) -> str:
    by_name = {s["name"]: s for s in results["systems"]}
    ft, zs = by_name["Fine-tuned FLAN-T5-small"], by_name["Zero-shot FLAN-T5-small"]
    gain = ft["rougeL"] - zs["rougeL"]
    separate = ft["rougeL_lo"] > zs["rougeL_hi"]
    eff, mdl, tr = results["efficiency"], results["model"], results["training"]
    cards = [
        (
            "ROUGE-L (test)",
            f"{ft['rougeL']:.1f}",
            f"95% CI {ft['rougeL_lo']:.1f} to {ft['rougeL_hi']:.1f}",
        ),
        (
            "Gain vs un-tuned",
            f"{gain:+.1f}",
            "confidence intervals separate" if separate else "intervals overlap: unproven",
        ),
        ("Model size", f"{mdl['params_millions']:.0f}M", f"{mdl['size_mb']} MB on disk"),
        (
            "CPU latency",
            f"{eff['cpu']['latency_p50_ms'] / 1000:.1f} s",
            f"median; p95 {eff['cpu']['latency_p95_ms'] / 1000:.1f} s (1 thread)",
        ),
        (
            "Training",
            f"{tr['minutes']:.0f} min",
            f"{tr['device']}, {tr['train_examples']:,} dialogues",
        ),
    ]
    style = (
        "flex:1 1 150px;padding:14px 16px;border-radius:10px;"
        "background:var(--background-fill-secondary);border:1px solid var(--border-color-primary);"
    )
    body = "".join(
        f'<div style="{style}"><div style="font-size:12px;opacity:.7">{label}</div>'
        f'<div style="font-size:26px;font-weight:700;line-height:1.3">{value}</div>'
        f'<div style="font-size:12px;opacity:.7">{note}</div></div>'
        for label, value, note in cards
    )
    return f'<div style="display:flex;gap:12px;flex-wrap:wrap">{body}</div>'


def summary_stats(result: Any, dialogue: str, summary: str) -> str:
    words_in, words_out = len(dialogue.split()), len(summary.split())
    lines = [
        f"**Input:** {result.input_tokens} tokens, {words_in} words  |  "
        f"**Summary:** {words_out} words  |  **Latency:** {result.latency_ms:.0f} ms"
    ]
    if result.truncated:
        lines.append(
            "\n⚠️ The dialogue is longer than the model's input limit; the end was cut off."
        )
    return "\n".join(lines)


def run_single(
    summarizer: Summarizer | None, text: str, beams: int, max_tokens: int
) -> tuple[str, str, str]:
    """Return (model summary, Lead-3 baseline, stats markdown)."""
    if summarizer is None:
        raise gr.Error("No model is loaded. Put the model bundle in models/ or set DS_MODEL_PATH.")
    if not (text or "").strip():
        return "", "", "Paste a dialogue or pick an example."
    try:
        res = summarizer.summarize_one(text, num_beams=int(beams), max_new_tokens=int(max_tokens))
    except SummarizerError as exc:
        raise gr.Error(str(exc)) from exc
    return res.summary, lead_k(text), summary_stats(res, text, res.summary)


def run_batch(
    summarizer: Summarizer | None,
    file_path: str | None,
    beams: int,
    max_rows: int,
    progress: Any = None,
) -> tuple[pd.DataFrame | None, str | None, str]:
    """Summarise the ``dialogue`` column of an uploaded CSV. Returns (table, csv path, status)."""
    if summarizer is None:
        raise gr.Error("No model is loaded. Put the model bundle in models/ or set DS_MODEL_PATH.")
    if not file_path:
        return None, None, "Upload a CSV file with a `dialogue` column."
    try:
        df = pd.read_csv(file_path)
    except Exception as exc:
        raise gr.Error(f"Could not read the file as CSV: {exc}") from exc
    if "dialogue" not in df.columns:
        raise gr.Error(
            f"The CSV needs a 'dialogue' column. Found: {', '.join(map(str, df.columns))}"
        )
    note = ""
    if len(df) > max_rows:
        note = (
            f" Only the first {max_rows} of {len(df)} rows were processed (limit for this machine)."
        )
        df = df.head(max_rows)
    texts = df["dialogue"].fillna("").astype(str).tolist()
    step = summarizer.settings.batch_size
    out: list[str] = []
    truncated = 0
    try:
        for i in range(0, len(texts), step):
            part = summarizer.summarize(texts[i : i + step], num_beams=int(beams))
            out.extend(r.summary for r in part)
            truncated += sum(r.truncated for r in part)
            if progress is not None:
                progress((min(i + step, len(texts)), len(texts)), desc="Summarising")
    except SummarizerError as exc:
        raise gr.Error(str(exc)) from exc
    result = df.copy()
    result["summary"] = out
    dest = Path(tempfile.mkdtemp(prefix="summaries_")) / "summaries.csv"
    result.to_csv(dest, index=False)
    status = f"Summarised {len(result)} dialogues." + note
    if truncated:
        status += f" {truncated} were longer than the input limit and were truncated."
    return result, str(dest), status


# --------------------------------------------------------------------------------------- the app
def build_demo(
    summarizer: Summarizer | None,
    results: dict[str, Any] | None = None,
    *,
    settings: Settings | None = None,
    max_batch_rows: int = 100,
) -> gr.Blocks:
    cfg = settings or (summarizer.settings if summarizer else get_settings())
    res = results or load_results()
    by_name = {s["name"]: s for s in res["systems"]}
    ft = by_name["Fine-tuned FLAN-T5-small"]
    # sliders have fixed ranges; keep the configured defaults inside them
    default_beams = min(8, max(1, cfg.num_beams))
    default_tokens = min(128, max(16, cfg.max_new_tokens))

    with gr.Blocks(title="Dialogue Summarizer") as demo:
        gr.Markdown(
            "# 💬 Dialogue Summarizer\n"
            f"FLAN-T5-small fine-tuned on SAMSum. Test ROUGE-L **{ft['rougeL']:.1f}** "
            f"(n = {res['test_examples']})."
        )
        if summarizer is None:
            gr.Markdown(
                "⚠️ **No model is loaded**, so the summarising tabs are disabled. "
                "The *Results* tab still works. Put the trained bundle in `models/` or set `DS_MODEL_PATH`."
            )

        with gr.Tabs():
            # ---------------------------------------------------------------- summarise
            with gr.Tab("Summarise"):
                with gr.Row():
                    with gr.Column(scale=3):
                        box = gr.Textbox(
                            label="Dialogue (one message per line, e.g. 'Anna: hi')",
                            lines=10,
                            placeholder="Anna: Are we still on for lunch tomorrow?\nBen: Yes! 12:30?",
                        )
                        with gr.Accordion("Generation settings", open=False):
                            beams = gr.Slider(
                                1, 8, value=default_beams, step=1, label="Beams (1 = fastest)"
                            )
                            max_tok = gr.Slider(
                                16,
                                128,
                                value=default_tokens,
                                step=8,
                                label="Max summary tokens",
                            )
                        with gr.Row():
                            go = gr.Button("Summarise", variant="primary")
                            clear = gr.Button("Clear")
                        gr.Examples(examples=EXAMPLES, inputs=[box], label="Examples")
                    with gr.Column(scale=2):
                        out = gr.Textbox(label="Model summary", lines=4, interactive=False)
                        stats = gr.Markdown()
                        with gr.Accordion("Compare: rule-based Lead-3 baseline", open=False):
                            lead = gr.Textbox(
                                label="First 3 messages (no ML)", lines=3, interactive=False
                            )

                def _go(t: str, b: int, m: int) -> tuple[str, str, str]:
                    return run_single(summarizer, t, b, m)

                go.click(_go, [box, beams, max_tok], [out, lead, stats], concurrency_limit=1)
                clear.click(lambda: ("", "", "", ""), None, [box, out, lead, stats])

            # -------------------------------------------------------------------- batch
            with gr.Tab("Batch (CSV)"):
                gr.Markdown(
                    "Upload a CSV with a **`dialogue`** column (one dialogue per row, messages separated "
                    f"by new lines). Up to {max_batch_rows} rows per run on this machine."
                )
                upload = gr.File(label="CSV file", file_types=[".csv"], type="filepath")
                b_beams = gr.Slider(1, 8, value=default_beams, step=1, label="Beams (1 = fastest)")
                run_b = gr.Button("Summarise file", variant="primary")
                b_status = gr.Markdown()
                b_table = gr.Dataframe(label="Results", wrap=True, interactive=False)
                b_file = gr.File(label="Download results (CSV)", interactive=False)

                def _batch(
                    path: str | None, b: int, progress: Any = gr.Progress()
                ) -> tuple[pd.DataFrame | None, str | None, str]:
                    return run_batch(summarizer, path, b, max_batch_rows, progress)

                run_b.click(
                    _batch, [upload, b_beams], [b_table, b_file, b_status], concurrency_limit=1
                )

            # ------------------------------------------------------------------ results
            with gr.Tab("Results"):
                gr.HTML(kpi_html(res))
                gr.Markdown(
                    f"### Test-set ROUGE (n = {res['test_examples']}, full run)\n"
                    "Higher is better. Measured once on the held-out SAMSum test split."
                )
                frame = systems_frame(res)
                with gr.Row():
                    for metric in ("ROUGE-1", "ROUGE-2", "ROUGE-L"):
                        gr.BarPlot(
                            frame[frame["metric"] == metric],
                            x="system",
                            y="score",
                            color="system",
                            color_map=SYSTEM_COLORS,
                            sort=list(SYSTEM_COLORS),
                            y_lim=[0, 60],
                            title=metric,
                            x_title="",
                            y_title="score",
                            height=300,
                            show_label=False,
                        )
                gr.Markdown(
                    f"Fine-tuned ROUGE-L **{ft['rougeL']:.1f}** [{ft['rougeL_lo']:.1f}, {ft['rougeL_hi']:.1f}] vs "
                    f"un-tuned **{by_name['Zero-shot FLAN-T5-small']['rougeL']:.1f}** "
                    f"[{by_name['Zero-shot FLAN-T5-small']['rougeL_lo']:.1f}, "
                    f"{by_name['Zero-shot FLAN-T5-small']['rougeL_hi']:.1f}] (95% bootstrap intervals)."
                )
                gr.Markdown("### Quality drops on longer dialogues")
                gr.BarPlot(
                    length_frame(res),
                    x="bucket",
                    y="ROUGE-L",
                    sort=[r["bucket"] for r in res["rougeL_by_length"]],
                    y_lim=[0, 60],
                    title="Fine-tuned ROUGE-L by dialogue length (quartiles)",
                    height=300,
                )
                eff = res["efficiency"]
                gr.Markdown(
                    "### Speed\n"
                    "| | Latency p50 | Latency p95 |\n|---|---|---|\n"
                    f"| {eff['gpu']['device']} | {eff['gpu']['latency_p50_ms']} ms | {eff['gpu']['latency_p95_ms']} ms |\n"
                    f"| {eff['cpu']['device']} | {eff['cpu']['latency_p50_ms']} ms | {eff['cpu']['latency_p95_ms']} ms |"
                )
                hal = res["hallucination_heuristic_pct"]
                gr.Markdown(
                    "### Known limitations\n"
                    "- ROUGE measures word overlap, **not factual correctness**.\n"
                    "- Summaries can focus on a side detail, or attribute an action to the wrong person.\n"
                    "- The model can copy crude wording from the chat.\n"
                    f"- Crude hallucination heuristic (names not in the dialogue): model {hal['model']}% "
                    f"vs human references {hal['human_references']}%.\n"
                    "- Single training seed; English only; SAMSum is licensed for non-commercial use."
                )

        gr.Markdown(f"<small>{PRIVACY_NOTE}</small>")

    demo.queue(default_concurrency_limit=1)  # the model wrapper is not thread-safe
    return demo
