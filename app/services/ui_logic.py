"""UI-independent logic (tested without a browser). Nothing here touches Gradio."""
from __future__ import annotations

import json
import tempfile
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from html import escape
from pathlib import Path
from typing import Any

from textSummarizer.core.errors import SummarizerError
from textSummarizer.core.settings import Settings, get_settings
from textSummarizer.core.types import Document, ExtractionReport, SummaryOptions, SummaryResult
from textSummarizer.explainability import highlight_html
from textSummarizer.ingestion import ingest_bytes, ingest_text, ingest_url
from textSummarizer.service import SummarizationService

AI_NOTICE = ("AI-generated summary: it may omit or misstate details. Check important facts against the source.")
EXTRACT_NOTICE = "Extractive summary: every sentence is copied verbatim from the source."


@dataclass
class Loaded:
    docs: list[Document] = field(default_factory=list)
    reports: list[dict[str, Any]] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def load_inputs(text: str | None = None, files: list[str] | None = None, url: str | None = None,
                settings: Settings | None = None, ocr: bool = False) -> Loaded:
    """Ingest whatever was provided. Failures are returned as explicit messages, never swallowed."""
    s, out = settings or get_settings(), Loaded()
    if text and text.strip():
        d = ingest_text(text, settings=s)
        out.docs.append(d)
        out.reports.append(d.report.to_dict())
    for f in files or []:
        p = Path(f)
        try:
            d = ingest_bytes(p.read_bytes(), p.name, settings=s, ocr=ocr)
            out.reports.append(d.report.to_dict())
            if d.report.status == "failed":
                out.errors.append(f"{p.name}: " + "; ".join(d.report.errors))
            else:
                out.docs.append(d)
        except SummarizerError as exc:
            out.errors.append(f"{p.name}: {exc.user_message}")
            out.reports.append(ExtractionReport(p.name, "unknown", None, 0, "failed",
                                                errors=[exc.user_message]).to_dict())
    if url and url.strip():
        try:
            d = ingest_url(url.strip(), settings=s)
            out.docs.append(d)
            out.reports.append(d.report.to_dict())
        except SummarizerError as exc:
            out.errors.append(f"{url.strip()}: {exc.user_message}")
            out.reports.append(ExtractionReport(url.strip(), "url", None, 0, "failed",
                                                errors=[exc.user_message]).to_dict())
    return out


def make_options(length: str, style: str, fmt: str, audience: str, language: str, takeaways: bool, actions: bool,
                 entities: bool, sections: bool, temperature: float, max_words: int | None) -> SummaryOptions:
    return SummaryOptions(length=length, style=style, output_format=fmt, audience=(audience or "").strip() or None,
                          language=(language or "").strip() or None, key_takeaways=takeaways, action_items=actions,
                          entities_and_dates=entities, section_by_section=sections, temperature=temperature,
                          max_words=int(max_words) if max_words else None)  # type: ignore[arg-type]


def provenance_notice(res: SummaryResult) -> str:
    return EXTRACT_NOTICE if res.verbatim else AI_NOTICE


def usage_line(res: SummaryResult) -> str:
    u = res.usage
    cost = "unknown" if not res.metadata.get("cost_known", True) else f"${u.est_cost_usd:.4f}"
    return (f"{res.method} · {u.elapsed_s:.2f}s · {u.input_tokens} in / {u.output_tokens} out tokens · "
            f"{u.chunks or 1} chunk(s) · est. cost {cost}")


def source_html(doc: Document, res: SummaryResult) -> str:
    """Document text with the sentences used (extractive) highlighted. Generated text has no verbatim spans,
    so nothing is highlighted rather than inventing support."""
    if not res.sources:
        return ("<p><em>No verbatim source passages to highlight: this summary was generated, not extracted. "
                "Use the alignment view to see which source sentences are closest.</em></p>")
    return "<div style='line-height:1.6'>" + highlight_html(doc, res.sources) + "</div>"


def sources_table(res: SummaryResult) -> list[list[Any]]:
    return [[s.page if s.page is not None else "n/a", round(s.score, 4) if s.score is not None else "",
             s.text[:300]] for s in res.sources]


def reports_table(reports: list[dict[str, Any]]) -> list[list[Any]]:
    return [[r["file_name"], r["file_type"], r["pages"] if r["pages"] is not None else "n/a", r["text_length"],
             r["status"], "; ".join(r["warnings"] + r["errors"])[:400]] for r in reports]


def compare(doc: Document, methods: list[str], options: SummaryOptions, service: SummarizationService,
            **kw: Any) -> list[dict[str, Any]]:
    """Run several methods on the SAME document and options. A failing method becomes an error row."""
    rows = []
    for m in methods:
        t0 = time.perf_counter()
        try:
            r = service.summarize(doc, m, options, **kw)
            rows.append({"method": m, "summary": r.text, "usage": usage_line(r), "notice": provenance_notice(r),
                         "error": None, "words": len(r.text.split())})
        except SummarizerError as exc:
            rows.append({"method": m, "summary": "", "usage": f"{time.perf_counter() - t0:.2f}s", "notice": "",
                         "error": exc.user_message, "words": 0})
        except Exception as exc:  # noqa: BLE001
            rows.append({"method": m, "summary": "", "usage": "", "notice": "", "error": type(exc).__name__,
                         "words": 0})
    return rows


def export_summary(res: SummaryResult, doc: Document | None, fmt: str, insights: dict | None = None) -> str:
    """Write the export to a private temp file and return its path. Formats: md, txt, json."""
    d = Path(tempfile.mkdtemp(prefix="summary_export_"))
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    if fmt == "txt":
        p, body = d / f"summary-{stamp}.txt", res.text + "\n"
    elif fmt == "json":
        p = d / f"summary-{stamp}.json"
        body = json.dumps({"summary": res.text, "method": res.method, "model": res.model, "verbatim": res.verbatim,
                           "warnings": res.warnings, "sources": [s.__dict__ for s in res.sources],
                           "usage": res.usage.__dict__, "extraction": doc.report.to_dict() if doc else None,
                           "insights": insights}, indent=2, default=str, ensure_ascii=False)
    else:
        p, body = d / f"summary-{stamp}.md", build_report(res, doc, insights)
    p.write_text(body, encoding="utf-8")
    return str(p)


def build_report(res: SummaryResult, doc: Document | None, insights: dict | None = None) -> str:
    lines = ["# Summary report", "", f"_{provenance_notice(res)}_", "", "## Summary", "", res.text, "",
             "## How it was made", "", f"- Method: `{res.method}`", f"- Model: `{res.model or 'n/a'}`",
             f"- {usage_line(res)}"]
    if res.warnings:
        lines += ["", "## Warnings", ""] + [f"- {w}" for w in res.warnings]
    if doc:
        r = doc.report
        lines += ["", "## Source", "", f"- File: {r.file_name} ({r.file_type})", f"- Pages: {r.pages or 'n/a'}",
                  f"- Extracted characters: {r.text_length}", f"- Extraction status: {r.status}",
                  f"- SHA-256: `{r.sha256}`"]
    if res.sources:
        lines += ["", "## Supporting source passages", ""]
        lines += [f"- (page {s.page if s.page is not None else 'n/a'}) {escape(s.text[:300])}" for s in res.sources]
    if insights:
        lines += ["", "## Document insights", "", "```json", json.dumps(insights, indent=2, default=str,
                                                                         ensure_ascii=False)[:6000], "```"]
    return "\n".join(lines) + "\n"


def benchmark_tables(root: str | Path = "reports/evaluation") -> dict[str, str]:
    """Real benchmark result tables if they exist; empty dict otherwise. Never synthesises numbers."""
    out = {}
    for p in sorted(Path(root).glob("*/results.md")):
        out[p.parent.name] = p.read_text(encoding="utf-8")
    return out


class History:
    """Per-session run log. Stores metadata only — never document or summary text."""

    def __init__(self) -> None:
        self.rows: list[list[Any]] = []

    def add(self, res: SummaryResult, doc_name: str) -> None:
        self.rows.append([datetime.now(UTC).strftime("%H:%M:%S"), doc_name, res.method,
                          round(res.usage.elapsed_s, 2), res.usage.input_tokens, res.usage.output_tokens,
                          len(res.text.split())])
