"""Document ingestion. Policy violations raise; extraction problems become explicit report warnings/errors."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from textSummarizer.core.errors import FileTooLargeError, SummarizerError, UnsupportedFileTypeError
from textSummarizer.core.settings import Settings, get_settings
from textSummarizer.core.types import Document, ExtractionReport, Page, sha256_text
from textSummarizer.ingestion.dedupe import find_duplicates
from textSummarizer.ingestion.quality import quality_warnings
from textSummarizer.preprocessing.cleaning import clean_text
from textSummarizer.security.file_validation import validate_upload
from textSummarizer.utils.io import sha256_bytes

__all__ = ["ingest_bytes", "ingest_path", "ingest_text", "ingest_url", "ingest_many", "IngestionBatch"]


@dataclass
class IngestionBatch:
    documents: list[Document] = field(default_factory=list)
    reports: list[ExtractionReport] = field(default_factory=list)
    duplicates: list[tuple[str, str, float]] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)


def ingest_text(text: str, name: str = "pasted-text", settings: Settings | None = None) -> Document:
    s = settings or get_settings()
    if len(text) > s.max_text_chars:
        raise FileTooLargeError(f"Text is longer than {s.max_text_chars:,} characters.")
    return Document.from_text(text, name=name)


def ingest_bytes(data: bytes, filename: str, *, settings: Settings | None = None, ocr: bool = False) -> Document:
    from textSummarizer.ingestion.extractors.docx import extract_docx
    from textSummarizer.ingestion.extractors.html import extract_html
    from textSummarizer.ingestion.extractors.pdf import extract_pdf, sections_from_toc
    from textSummarizer.ingestion.extractors.txt import extract_txt

    s = settings or get_settings()
    name, ftype = validate_upload(data, filename, s)  # may raise: policy violation
    digest = sha256_bytes(data)
    report = ExtractionReport(file_name=name, file_type=ftype, pages=None, text_length=0, status="ok", sha256=digest)
    pages: list[Page] = []
    meta: dict = {}
    try:
        if ftype == "pdf":
            pages, meta = extract_pdf(data, report, s, ocr=ocr)
        elif ftype == "docx":
            pages, meta = extract_docx(data, report)
        elif ftype == "html":
            pages, meta = extract_html(data, report)
        else:
            pages, meta = extract_txt(data, report)
    except SummarizerError:
        raise
    except Exception as exc:  # noqa: BLE001 - never crash the batch; report it
        report.errors.append(f"Extraction failed unexpectedly ({type(exc).__name__}).")
        pages = []
    if ftype != "pdf":
        pages = [Page(p.number, clean_text(p.text)) for p in pages]
    doc = Document(doc_id=digest[:16], name=name, source_type=ftype, pages=pages, report=report, metadata=meta)
    text = doc.text
    if len(text) > s.max_extracted_chars:
        raise FileTooLargeError("The extracted text is larger than the allowed limit.")
    toc = meta.pop("_toc", None)
    if toc:
        doc.metadata["sections"] = sections_from_toc(toc, pages)
    report.text_length = len(text)
    if ftype == "pdf" and pages:
        report.pages = report.pages or len(pages)
    report.warnings.extend(quality_warnings(text))
    if not text.strip():
        report.status = "failed"
        if not report.errors:
            report.errors.append("No text could be extracted from this file.")
    elif report.errors or report.empty_pages or any("scanned" in w or "quality" in w.lower() or "garbled" in w
                                                    for w in report.warnings):
        report.status = "partial"
    elif report.warnings and any(w.startswith(("Low share", "Unusual", "More than half", "Very little"))
                                 for w in report.warnings):
        report.status = "partial"
    return doc


def ingest_path(path: str | Path, *, settings: Settings | None = None, ocr: bool = False) -> Document:
    p = Path(path)
    s = settings or get_settings()
    if p.stat().st_size > s.max_upload_mb * 1024 * 1024:
        raise FileTooLargeError(f"The file is larger than {s.max_upload_mb} MB.")
    return ingest_bytes(p.read_bytes(), p.name, settings=s, ocr=ocr)


def ingest_url(url: str, *, settings: Settings | None = None, fetcher=None) -> Document:
    from textSummarizer.security.url_guard import SafeFetcher

    s = settings or get_settings()
    fetcher = fetcher or SafeFetcher(s)
    res = fetcher.fetch(url)  # raises UnsafeURLError / RobotsDisallowedError / FetchError
    ext = {"application/pdf": "pdf", "text/plain": "txt"}.get(res.content_type, "html")
    doc = ingest_bytes(res.content, f"page.{ext}", settings=s)
    doc.name = res.url
    doc.source_type = "url"
    doc.report.file_name, doc.report.file_type = res.url, f"url/{ext}"
    doc.metadata["url"] = res.url
    return doc


def ingest_many(items, *, settings: Settings | None = None, ocr: bool = False) -> IngestionBatch:
    s = settings or get_settings()
    batch = IngestionBatch()
    seen: dict[str, str] = {}
    for item in items:
        if isinstance(item, tuple):
            fname, data = item
        else:
            fname, data = Path(item).name, Path(item).read_bytes()
        if len(batch.documents) + len(batch.skipped) >= s.max_files_per_request:
            batch.skipped.append(fname)
            batch.reports.append(ExtractionReport(fname, "unknown", None, 0, "failed",
                                                  errors=[f"Skipped: more than {s.max_files_per_request} files."]))
            continue
        try:
            doc = ingest_bytes(data, fname, settings=s, ocr=ocr)
        except (UnsupportedFileTypeError, FileTooLargeError, SummarizerError) as exc:
            batch.reports.append(ExtractionReport(fname, "unknown", None, 0, "failed", errors=[exc.user_message]))
            batch.skipped.append(fname)
            continue
        if doc.report.sha256 in seen:
            batch.duplicates.append((seen[doc.report.sha256], doc.name, 1.0))
            batch.reports.append(doc.report)
            batch.skipped.append(f"{doc.name} (exact duplicate of {seen[doc.report.sha256]})")
            continue
        seen[doc.report.sha256] = doc.name
        batch.documents.append(doc)
        batch.reports.append(doc.report)
    batch.duplicates.extend(find_duplicates(batch.documents))
    return batch


_ = sha256_text  # re-exported for convenience
