"""Gradio application. Run: python -m app.main  (or `summarizer-ui`). Gradio was chosen over Flask because this is an
ML tool that needs file upload, progress, side-by-side outputs and streaming without a hand-written JS frontend."""
from __future__ import annotations

import os

import gradio as gr

from app.services.ui_logic import (
    AI_NOTICE,
    History,
    benchmark_tables,
    compare,
    export_summary,
    load_inputs,
    make_options,
    provenance_notice,
    reports_table,
    source_html,
    sources_table,
    usage_line,
)
from textSummarizer.core.errors import SummarizerError
from textSummarizer.core.settings import get_settings
from textSummarizer.evaluation.human_eval import RUBRIC
from textSummarizer.service import SummarizationService
from textSummarizer.utils.logging import configure_logging

LENGTHS = ["short", "medium", "detailed"]
STYLES = ["general", "executive", "technical", "academic", "simplified", "news"]
FORMATS = ["paragraph", "bullets"]
CSS = ".notice{padding:.6rem .9rem;border-left:4px solid #c8a200;background:rgba(200,162,0,.10);border-radius:6px}"


def build_app() -> gr.Blocks:
    settings = get_settings()
    service = SummarizationService(settings)
    methods = service.methods()
    usable = [m.name for m in methods if m.available]
    unavailable = {m.name: m.note for m in methods if not m.available}
    history = History()

    def err(msg: str) -> gr.Warning:
        raise gr.Error(msg)

    def settings_panel(prefix: str):
        with gr.Accordion("Model, strategy and customization", open=False):
            method = gr.Dropdown(usable, value="textrank" if "textrank" in usable else usable[0], label="Method / model",
                                 info="Extractive methods run anywhere; abstractive/hybrid need torch + a model download.")
            with gr.Row():
                length = gr.Radio(LENGTHS, value="medium", label="Length")
                fmt = gr.Radio(FORMATS, value="paragraph", label="Format")
                style = gr.Dropdown(STYLES, value="general", label="Style")
            with gr.Row():
                audience = gr.Textbox(label="Audience (optional)", placeholder="e.g. school students")
                language = gr.Textbox(label="Output language (optional)", placeholder="same as source")
                max_words = gr.Number(label="Max words (overrides length)", value=None, precision=0)
            with gr.Row():
                takeaways = gr.Checkbox(label="Key takeaways")
                actions = gr.Checkbox(label="Action items")
                entities = gr.Checkbox(label="Entities and dates")
                sections = gr.Checkbox(label="Section by section")
                temp = gr.Slider(0, 1.0, value=0.2, step=0.05, label="Temperature (LLM)")
            gr.Markdown("**External LLM providers** send your text to a third party. They are off unless the server "
                        "admin enabled them, and you must tick consent below.")
            with gr.Row():
                provider = gr.Dropdown(["ollama", "openai", "groq"], value="ollama", label="LLM provider")
                model = gr.Textbox(label="LLM model name", placeholder="only for method = llm")
                consent = gr.Checkbox(label="I consent to sending this text to the selected external provider")
        return [method, length, style, fmt, audience, language, max_words, takeaways, actions, entities, sections,
                temp, provider, model, consent]

    def do_summarize(text, files, url, ocr, method, length, style, fmt, audience, language, max_words, takeaways,
                     actions, entities, sections, temp, provider, model, consent, progress=gr.Progress()):
        progress(0.05, desc="Reading input")
        loaded = load_inputs(text, files, url, settings, ocr)
        if not loaded.docs:
            raise gr.Error("; ".join(loaded.errors) or "Please provide some text, a file or a URL.")
        opts = make_options(length, style, fmt, audience, language, takeaways, actions, entities, sections, temp,
                            max_words)
        kw = dict(consent=consent, provider=provider, model=model or None)
        try:
            progress(0.35, desc=f"Summarizing with {method}")
            out = service.summarize_collection(loaded.docs, method, opts, **kw)
        except SummarizerError as exc:
            raise gr.Error(exc.user_message) from exc
        res = out["overall"]
        for (name, r) in out["documents"]:
            history.add(r, name)
        doc = loaded.docs[0]
        warn = "\n".join(f"- {w}" for w in (res.warnings + loaded.errors))
        notice = f"<div class='notice'>{provenance_notice(res)}</div>"
        progress(1.0, desc="Done")
        per_doc = "\n\n".join(f"**{n}**\n\n{r.text}" for n, r in out["documents"]) if len(out["documents"]) > 1 else ""
        return (res.text, notice, usage_line(res), warn or "None", reports_table(loaded.reports),
                sources_table(res), source_html(doc, res) if len(loaded.docs) == 1 else "", per_doc,
                export_summary(res, doc, "md"), history.rows)

    result_outputs = lambda: (  # noqa: E731
        gr.Textbox(label="Summary", lines=10, buttons=["copy"]),
        gr.HTML(), gr.Textbox(label="Run details", interactive=False), gr.Markdown(),
        gr.Dataframe(headers=["File", "Type", "Pages", "Characters", "Status", "Warnings/errors"],
                     label="Extraction report", wrap=True),
        gr.Dataframe(headers=["Page", "Score", "Source sentence"], label="Supporting source passages", wrap=True),
        gr.HTML(label="Source with highlights"), gr.Markdown(), gr.File(label="Download summary report (.md)"),
        gr.State())

    with gr.Blocks(title="Text Summarizer & Document Intelligence") as demo:
        gr.Markdown("# Text Summarizer & Document Intelligence")
        hist_state = gr.State(history.rows)
        with gr.Tabs():
            with gr.Tab("Home"):
                gr.Markdown(
                    "Summarize text, PDFs, DOCX files, web pages and whole document collections with extractive, "
                    "transformer and LLM methods, then **compare** them side by side.\n\n"
                    f"- **{len(usable)} methods available** in this environment. " +
                    ("Unavailable here: " + "; ".join(sorted({v for v in unavailable.values()})) if unavailable else "") +
                    "\n- Extractive summaries copy sentences from the source; generated summaries are marked as such.\n"
                    f"- {AI_NOTICE}\n- Documents are processed in memory and not stored; uploaded text is never "
                    "sent to an external provider without your consent.")
            for title, kind in (("Text", "text"), ("PDF", "pdf"), ("DOCX", "docx"), ("URL", "url"),
                                ("Multiple documents", "multi")):
                with gr.Tab(title):
                    text = gr.Textbox(label="Text", lines=10, placeholder="Paste text here", visible=kind == "text")
                    files = gr.File(label=f"Upload {title}", file_count="multiple" if kind == "multi" else "single",
                                    file_types={"pdf": [".pdf"], "docx": [".docx"], "multi": [".pdf", ".docx", ".txt",
                                                                                              ".html"]}.get(kind),
                                    visible=kind in ("pdf", "docx", "multi"))
                    url = gr.Textbox(label="Web page URL", placeholder="https://…", visible=kind == "url")
                    ocr = gr.Checkbox(label="Try OCR for scanned pages (needs Tesseract)", visible=kind in ("pdf", "multi"))
                    controls = settings_panel(kind)
                    go = gr.Button("Summarize", variant="primary")
                    outs = result_outputs()
                    in_files = (lambda f: ([f] if isinstance(f, str) else (f or []))) if kind != "multi" else (
                        lambda f: f or [])

                    def runner(text, files, url, ocr, *rest, _in=in_files, **kw):
                        return do_summarize(text, _in(files), url, ocr, *rest, **kw)

                    go.click(runner, [text, files, url, ocr, *controls], list(outs))
            with gr.Tab("Compare models"):
                gr.Markdown("Run several methods on the **same** text and options. Compare the outputs yourself; "
                            "length and speed alone do not tell you which summary is better.")
                ctext = gr.Textbox(label="Text", lines=8)
                cmethods = gr.CheckboxGroup(usable, value=[m for m in ("textrank", "lexrank", "lsa") if m in usable],
                                            label="Methods")
                clength = gr.Radio(LENGTHS, value="medium", label="Length")
                cgo = gr.Button("Compare", variant="primary")
                cout = gr.Dataframe(headers=["Method", "Words", "Run details", "Summary", "Error"], wrap=True)

                def do_compare(t, ms, ln):
                    loaded = load_inputs(t, settings=settings)
                    if not loaded.docs or not ms:
                        raise gr.Error("Provide text and choose at least one method.")
                    rows = compare(loaded.docs[0], ms, make_options(ln, "general", "paragraph", "", "", False, False,
                                                                    False, False, 0.0, None), service)
                    return [[r["method"], r["words"], r["usage"], r["summary"], r["error"] or ""] for r in rows]

                cgo.click(do_compare, [ctext, cmethods, clength], cout)
            with gr.Tab("Document insights"):
                itext = gr.Textbox(label="Text", lines=8)
                ifile = gr.File(label="…or upload a file")
                igo = gr.Button("Analyse")
                iout = gr.JSON(label="Insights (heuristic where labelled)")

                def do_insights(t, f):
                    from textSummarizer.nlp.insights import document_insights
                    loaded = load_inputs(t, [f] if isinstance(f, str) else None, settings=settings)
                    if not loaded.docs:
                        raise gr.Error("; ".join(loaded.errors) or "Provide text or a file.")
                    return document_insights(loaded.docs[0])

                igo.click(do_insights, [itext, ifile], iout)
            with gr.Tab("Ask your documents"):
                gr.Markdown("Answers come only from your documents and cite the passages they use. If the documents "
                            "do not contain the answer, you will be told so.")
                qtext = gr.Textbox(label="Document text", lines=6)
                qfiles = gr.File(label="…or upload files", file_count="multiple")
                qq = gr.Textbox(label="Question")
                qgo = gr.Button("Ask")
                qa_ans = gr.Markdown()

                def do_qa(t, fs, q):
                    from textSummarizer.qa import DocumentIndex, answer_question
                    loaded = load_inputs(t, fs or [], settings=settings)
                    if not loaded.docs or not q.strip():
                        raise gr.Error("Provide documents and a question.")
                    a = answer_question(q, DocumentIndex.build(loaded.docs))
                    cites = "\n".join(f"- [{c.number}] {c.doc_name}, page {c.page if c.page is not None else 'n/a'}: "
                                      f"“{c.text[:200]}…”" for c in a.citations)
                    return f"**{a.text}**\n\n{cites}\n\n_{' '.join(a.warnings)}_"

                qgo.click(do_qa, [qtext, qfiles, qq], qa_ans)
            with gr.Tab("Evaluation dashboard"):
                gr.Markdown("**Benchmark results** are shown only if a benchmark was actually run "
                            "(`scripts/run_benchmark.py` or the Colab notebook). Automatic metrics are not human "
                            "judgements; ROUGE alone does not measure factual accuracy.")
                tables = benchmark_tables()
                if tables:
                    for _name, md in tables.items():
                        gr.Markdown(md)
                else:
                    gr.Markdown("_No benchmark results found yet._")
                with gr.Accordion("Score one summary", open=False):
                    es, er, esrc = (gr.Textbox(label="Summary"), gr.Textbox(label="Reference (optional)"),
                                    gr.Textbox(label="Source (optional)"))
                    ego = gr.Button("Evaluate")
                    eout = gr.JSON()

                    def do_eval(s, r, src):
                        from textSummarizer.evaluation.metrics import evaluate_summary
                        return evaluate_summary(s, reference=r or None, source=src or None).to_dict()

                    ego.click(do_eval, [es, er, esrc], eout)
                with gr.Accordion("Human rating rubric", open=False):
                    gr.Markdown("\n".join(f"- **{k}**: {v}" for k, v in RUBRIC.items()))
            with gr.Tab("Experiment history"):
                gr.Markdown("This session's runs (metadata only; no document text is kept).")
                gr.Dataframe(value=lambda: history.rows, headers=["Time", "Document", "Method", "Seconds", "Tokens in",
                                                                  "Tokens out", "Words"], every=3)
            with gr.Tab("Export and download"):
                gr.Markdown("After summarizing, use the **Download summary report** file on the result page "
                            "(Markdown with the summary, method, extraction report and source passages). "
                            "Use *Copy* on the summary box to copy the text.")
        _ = hist_state
    return demo


def main() -> None:
    s = get_settings()
    configure_logging(s.log_level, s.log_json)
    build_app().queue(max_size=16).launch(css=CSS, server_name=os.environ.get("HOST", "127.0.0.1"),
                                          server_port=int(os.environ.get("PORT", "7860")))


if __name__ == "__main__":
    main()
