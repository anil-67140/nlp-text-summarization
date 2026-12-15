from __future__ import annotations

from textSummarizer.core.types import ExtractionReport, Page


def extract_docx(data: bytes, report: ExtractionReport) -> tuple[list[Page], dict]:
    import io

    import docx
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    report.extractor = "python-docx"
    meta: dict = {}
    try:
        d = docx.Document(io.BytesIO(data))
    except Exception as exc:  # noqa: BLE001
        report.errors.append(f"The DOCX could not be opened ({type(exc).__name__}); it may be corrupt.")
        return [], meta
    cp = d.core_properties
    for src, dst in (("title", "title"), ("author", "author"), ("created", "created")):
        v = getattr(cp, src, None)
        if v:
            meta[dst] = str(v)
    parts: list[str] = []
    sections: list[dict] = []
    pos = 0
    for child in d.element.body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            para = Paragraph(child, d)
            text = para.text.strip()
            if not text:
                continue
            style = (para.style.name if para.style is not None else "") or ""
            if style.lower().startswith(("heading", "title")):
                sections.append({"title": text, "start_char": pos, "page": None})
            parts.append(text)
            pos += len(text) + 2
        elif tag == "tbl":
            tbl = Table(child, d)
            rows = ["\t".join(c.text.strip() for c in r.cells) for r in tbl.rows]
            text = "[Table]\n" + "\n".join(rows)
            report.tables_found += 1
            parts.append(text)
            pos += len(text) + 2
    full = "\n\n".join(parts)
    for a, b in zip(sections, sections[1:] + [None], strict=True):
        a["end_char"] = b["start_char"] if b else len(full)
    if sections:
        meta["sections"] = sections
    if any(s.header.paragraphs and any(p.text.strip() for p in s.header.paragraphs) for s in d.sections):
        report.warnings.append("Header/footer text was excluded from the extraction.")
    return [Page(1, full)], meta
