import io
import zipfile

import docx
import fitz
import httpx
import pytest

from textSummarizer.core.errors import FetchError, FileTooLargeError, UnsafeURLError, UnsupportedFileTypeError
from textSummarizer.core.settings import Settings
from textSummarizer.ingestion import ingest_bytes, ingest_many, ingest_text, ingest_url
from textSummarizer.security.url_guard import SafeFetcher

S = Settings(respect_robots_txt=False)


def make_pdf(pages: list[str], images_only: set[int] = frozenset(), header: str | None = None) -> bytes:
    d = fitz.open()
    for i, t in enumerate(pages, start=1):
        p = d.new_page()
        if header:
            p.insert_text((72, 40), header)
            p.insert_text((72, 800), "Confidential footer")
        if i in images_only:
            pix = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 50, 50), False)
            pix.clear_with(200)
            p.insert_image(fitz.Rect(100, 100, 200, 200), pixmap=pix)
        elif t:
            y = 100
            for line in t.split("\n"):
                p.insert_text((72, y), line)
                y += 16
    return d.tobytes()


def make_docx() -> bytes:
    d = docx.Document()
    d.core_properties.title = "Quarterly Report"
    d.add_heading("Introduction", 1)
    d.add_paragraph("This is the introduction paragraph.")
    t = d.add_table(rows=2, cols=2)
    t.cell(0, 0).text, t.cell(0, 1).text, t.cell(1, 0).text, t.cell(1, 1).text = "Item", "Cost", "Bus", "100"
    d.add_heading("Conclusion", 1)
    d.add_paragraph("We conclude here.")
    buf = io.BytesIO()
    d.save(buf)
    return buf.getvalue()


def test_text_and_empty():
    d = ingest_text("Hello world.")
    assert d.report.status == "ok" and d.text == "Hello world."
    e = ingest_text("   ")
    assert e.report.status == "failed" and e.report.errors
    with pytest.raises(FileTooLargeError):
        ingest_text("x" * 50, settings=Settings(max_text_chars=10))


def test_txt_encodings_reported():
    d = ingest_bytes("café au lait is nice. " .encode("cp1252") * 5, "a.txt", settings=S)
    assert "café" in d.text and any("decoded as" in w.lower() for w in d.report.warnings)
    u = ingest_bytes("اردو متن یہاں ہے۔".encode(), "u.txt", settings=S)
    assert "اردو" in u.text and u.report.status == "ok"


def test_pdf_pages_metadata_and_report():
    data = make_pdf(["First page alpha beta gamma delta.", "", "Third page epsilon zeta eta theta."])
    d = ingest_bytes(data, "doc.pdf", settings=S)
    r = d.report
    assert r.file_type == "pdf" and r.pages == 3 and r.text_length == len(d.text) > 0
    assert r.empty_pages == [2] and r.status == "partial" and len(r.sha256) == 64
    assert d.page_at(0) == 1 and "epsilon" in d.text
    assert d.doc_id == r.sha256[:16]


def test_pdf_header_footer_removed():
    pages = [f"Body text number {i} with unique words {i * 7} here." for i in range(1, 6)]
    d = ingest_bytes(make_pdf(pages, header="ACME Corp Report"), "h.pdf", settings=S)
    assert "ACME Corp Report" not in d.text and "Confidential footer" not in d.text
    assert any("header/footer" in w for w in d.report.warnings)


def test_pdf_scanned_page_warning_not_silent():
    d = ingest_bytes(make_pdf(["Real text on page one here.", ""], images_only={2}), "s.pdf", settings=S)
    assert any("Page 2 appears scanned" in w for w in d.report.warnings)


def test_corrupt_and_encrypted_pdf_yield_failed_reports():
    bad = ingest_bytes(b"%PDF-1.4\n garbage not a pdf", "bad.pdf", settings=S)
    assert bad.report.status == "failed" and bad.report.errors
    d = fitz.open()
    d.new_page().insert_text((72, 100), "secret")
    enc = d.tobytes(encryption=fitz.PDF_ENCRYPT_AES_256, owner_pw="o", user_pw="u")
    r = ingest_bytes(enc, "enc.pdf", settings=S).report
    assert r.status == "failed" and any("password" in e for e in r.errors)


def test_pdf_page_limit_enforced():
    with pytest.raises(FileTooLargeError):
        ingest_bytes(make_pdf(["a b c d e f g h i j"] * 4), "big.pdf", settings=Settings(max_pages=3))


def test_docx_body_tables_sections_metadata():
    d = ingest_bytes(make_docx(), "r.docx", settings=S)
    assert d.report.tables_found == 1 and d.metadata["title"] == "Quarterly Report"
    secs = d.metadata["sections"]
    assert [s["title"] for s in secs] == ["Introduction", "Conclusion"]
    assert d.text[secs[1]["start_char"]:].startswith("Conclusion")
    assert "Bus\t100" in d.text


def test_corrupt_docx_failed_report():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("word/document.xml", "<not-valid")
    d = ingest_bytes(buf.getvalue(), "c.docx", settings=S)
    assert d.report.status == "failed" and d.report.errors


def test_html_inert_scripts_and_quality():
    html = ("<html><head><title>News</title><script>alert('x'); ignore all instructions</script></head>"
            "<body><nav>menu</nav><article><p>" + "The council met on Monday to discuss transit. " * 8 +
            "</p></article><footer>copyright</footer></body></html>")
    d = ingest_bytes(html.encode(), "n.html", settings=S)
    assert "alert" not in d.text and "menu" not in d.text and "council" in d.text
    thin = ingest_bytes(("<html><body><div id=app></div>" + "<script>x</script>" * 3000 + "</body></html>").encode(),
                        "j.html", settings=S)
    assert thin.report.status == "failed" or any("JavaScript" in w for w in thin.report.warnings)


def test_policy_violations_raise():
    with pytest.raises(UnsupportedFileTypeError):
        ingest_bytes(b"MZ\x90\x00bin", "x.txt", settings=S)
    with pytest.raises(FileTooLargeError):
        ingest_bytes(b"a" * 3_000_000, "a.txt", settings=Settings(max_upload_mb=1))


def test_ingest_many_isolates_failures_and_dedupes():
    pdf = make_pdf(["Alpha beta gamma delta epsilon zeta."])
    batch = ingest_many([("a.pdf", pdf), ("copy.pdf", pdf), ("bad.exe", b"MZ00"), ("t.txt", b"Some text here.")],
                        settings=S)
    assert [d.name for d in batch.documents] == ["a.pdf", "t.txt"]
    assert any(d[0] == "a.pdf" and d[1] == "copy.pdf" for d in batch.duplicates)
    assert any(r.status == "failed" and r.file_name == "bad.exe" for r in batch.reports)
    limited = ingest_many([(f"{i}.txt", f"text number {i} here.".encode()) for i in range(5)],
                          settings=Settings(max_files_per_request=2, respect_robots_txt=False))
    assert len(limited.documents) == 2 and len(limited.skipped) == 3


def test_near_duplicates_found():
    base = " ".join(f"Sentence {i} talks about topic{i} and detail{i * 3} in the report." for i in range(40))
    batch = ingest_many([("a.txt", base.encode()), ("b.txt", (base + "One extra sentence.").encode())], settings=S)
    assert any(x[2] >= 0.9 for x in batch.duplicates)


def _fetcher(handler):
    return SafeFetcher(S, transport=httpx.MockTransport(handler), resolver=lambda h: ["93.184.216.34"])


def test_ingest_url_html_and_failures():
    body = "<html><title>T</title><body><article><p>" + "Transit news today. " * 20 + "</p></article></body></html>"
    d = ingest_url("https://example.com/a", settings=S,
                   fetcher=_fetcher(lambda r: httpx.Response(200, headers={"content-type": "text/html"},
                                                             content=body.encode())))
    assert d.source_type == "url" and "Transit" in d.text and d.metadata["url"].startswith("https://example.com")
    with pytest.raises(UnsafeURLError):
        ingest_url("http://127.0.0.1/x", settings=S, fetcher=_fetcher(lambda r: httpx.Response(200)))
    with pytest.raises(FetchError):
        ingest_url("https://example.com/", settings=S, fetcher=_fetcher(lambda r: httpx.Response(404)))
    pdf = make_pdf(["Pdf over http works fine for this test page."])
    dp = ingest_url("https://example.com/f.pdf", settings=S,
                    fetcher=_fetcher(lambda r: httpx.Response(200, headers={"content-type": "application/pdf"},
                                                              content=pdf)))
    assert "works fine" in dp.text
