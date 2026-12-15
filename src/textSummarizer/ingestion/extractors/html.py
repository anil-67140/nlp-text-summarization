from __future__ import annotations

from textSummarizer.core.types import ExtractionReport, Page
from textSummarizer.ingestion.extractors.txt import decode_bytes


def extract_html(data: bytes, report: ExtractionReport) -> tuple[list[Page], dict]:
    """Scripts are never executed: HTML is only parsed as data."""
    html = decode_bytes(data, report)
    meta: dict = {}
    text = ""
    try:
        import trafilatura

        text = trafilatura.extract(html, include_comments=False, include_tables=True, favor_recall=True) or ""
        md = trafilatura.extract_metadata(html)
        if md:
            for k in ("title", "author", "date"):
                if getattr(md, k, None):
                    meta["created" if k == "date" else k] = getattr(md, k)
        if text:
            report.extractor = "trafilatura"
    except Exception as exc:  # noqa: BLE001
        report.warnings.append(f"trafilatura failed ({type(exc).__name__}); used fallback parser.")
    if len(text.strip()) < 50:
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(html, "lxml")
        for tag in soup(["script", "style", "nav", "footer", "aside", "form", "noscript", "header", "svg"]):
            tag.decompose()
        if soup.title and soup.title.string and "title" not in meta:
            meta["title"] = soup.title.string.strip()
        root = soup.find("article") or soup.find("main") or soup.body or soup
        text = "\n\n".join(p.get_text(" ", strip=True) for p in root.find_all(["p", "li", "h1", "h2", "h3"])
                           if p.get_text(strip=True)) or root.get_text("\n", strip=True)
        report.extractor = "beautifulsoup"
    if len(text.strip()) < 200 and len(html) > 20_000:
        report.warnings.append(
            "Very little text was extracted from a large page; it may be JavaScript-rendered or paywalled, "
            "so the content may be incomplete.")
    return [Page(1, text)], meta
