"""PDF extraction: PyMuPDF primary (block-sorted reading order), pdfplumber for tables/fallback, optional OCR."""
from __future__ import annotations

import re

from textSummarizer.core.settings import Settings
from textSummarizer.core.types import ExtractionReport, Page
from textSummarizer.preprocessing.cleaning import clean_text, remove_repeated_headers_footers


def _page_text_sorted(page) -> str:
    """Blocks sorted top-to-bottom within columns (left column first when two columns are detected)."""
    blocks = [b for b in page.get_text("blocks") if b[6] == 0 and b[4].strip()]
    if not blocks:
        return ""
    width = page.rect.width
    mid = width / 2
    left = [b for b in blocks if b[2] <= mid * 1.05]
    right = [b for b in blocks if b[0] >= mid * 0.95]
    spanning = [b for b in blocks if b not in left and b not in right]
    two_col = len(left) >= 3 and len(right) >= 3 and not spanning
    if two_col:
        ordered = sorted(left, key=lambda b: (b[1], b[0])) + sorted(right, key=lambda b: (b[1], b[0]))
    else:
        ordered = sorted(blocks, key=lambda b: (round(b[1] / 5), b[0]))
    return "\n".join(b[4].strip() for b in ordered)


def _ocr_page(page) -> str | None:
    try:
        import io

        import pytesseract
        from PIL import Image
        pix = page.get_pixmap(dpi=200)
        img = Image.open(io.BytesIO(pix.tobytes("png")))
        return pytesseract.image_to_string(img)
    except Exception:  # noqa: BLE001 - OCR is optional; absence is reported by the caller
        return None


def extract_pdf(data: bytes, report: ExtractionReport, settings: Settings, ocr: bool = False
                ) -> tuple[list[Page], dict]:
    import fitz  # PyMuPDF

    report.extractor = "pymupdf"
    meta: dict = {}
    try:
        doc = fitz.open(stream=data, filetype="pdf")
    except Exception as exc:  # noqa: BLE001
        report.errors.append(f"The PDF could not be opened ({type(exc).__name__}); it may be corrupt.")
        return [], meta
    with doc:
        if doc.needs_pass or doc.is_encrypted:
            report.errors.append("The PDF is password-protected; it was not opened.")
            report.pages = doc.page_count
            return [], meta
        report.pages = doc.page_count
        if doc.page_count > settings.max_pages:
            from textSummarizer.core.errors import FileTooLargeError
            raise FileTooLargeError(f"The PDF has {doc.page_count} pages; the limit is {settings.max_pages}.")
        md = doc.metadata or {}
        for k_src, k_dst in (("title", "title"), ("author", "author"), ("creationDate", "created")):
            if md.get(k_src):
                meta[k_dst] = md[k_src]
        texts: list[str] = []
        for i, page in enumerate(doc, start=1):
            try:
                t = _page_text_sorted(page)
            except Exception as exc:  # noqa: BLE001
                report.warnings.append(f"Page {i}: extraction error ({type(exc).__name__}).")
                t = ""
            if len(t.strip()) < 10:
                has_images = bool(page.get_images(full=True))
                if has_images:
                    if ocr:
                        o = _ocr_page(page)
                        if o and o.strip():
                            t, report.ocr_used = o, True
                        else:
                            report.warnings.append(f"Page {i} appears scanned; OCR is unavailable or found no text.")
                    else:
                        report.warnings.append(f"Page {i} appears scanned; OCR is disabled.")
                report.empty_pages.append(i) if not t.strip() else None
            texts.append(t)
        toc = doc.get_toc(simple=True)
    cleaned, removed = remove_repeated_headers_footers(texts)
    if removed:
        report.warnings.append(f"Removed {len(removed)} repeated header/footer line(s) across pages.")
    pages = [Page(i, clean_text(t)) for i, t in enumerate(cleaned, start=1)]
    _add_tables(data, pages, report)
    if toc:
        meta["_toc"] = [(title, pg) for _lvl, title, pg in toc]
    return pages, meta


def _add_tables(data: bytes, pages: list[Page], report: ExtractionReport) -> None:
    try:
        import io

        import pdfplumber
    except ImportError:
        return
    try:
        with pdfplumber.open(io.BytesIO(data)) as pdf:
            for i, pg in enumerate(pdf.pages[: len(pages)]):
                tables = pg.extract_tables() or []
                good = [t for t in tables if t and len(t) > 1 and len(t[0] or []) > 1]
                if not good:
                    continue
                report.tables_found += len(good)
                rendered = "\n".join(
                    "\n".join("\t".join((c or "").strip() for c in row) for row in t) for t in good)
                pages[i] = Page(pages[i].number, (pages[i].text + "\n\n[Table]\n" + rendered).strip())
    except Exception as exc:  # noqa: BLE001
        report.warnings.append(f"Table extraction failed ({type(exc).__name__}); text extraction is unaffected.")


def sections_from_toc(toc: list[tuple[str, int]], pages: list[Page]) -> list[dict]:
    """Map outline entries to offsets in Document.text (pages joined by 2 chars; empty pages skipped)."""
    starts, pos = {}, 0
    for p in pages:
        if p.text.strip():
            starts[p.number] = pos
            pos += len(p.text) + 2
    secs = []
    for title, pg in toc:
        if pg in starts:
            secs.append({"title": re.sub(r"\s+", " ", title).strip(), "start_char": starts[pg], "page": pg})
    for a, b in zip(secs, secs[1:] + [None], strict=True):
        a["end_char"] = b["start_char"] if b else pos - 2
    return [s for s in secs if s["end_char"] > s["start_char"]]
