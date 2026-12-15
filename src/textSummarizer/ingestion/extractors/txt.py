from __future__ import annotations

import codecs

from charset_normalizer import from_bytes

from textSummarizer.core.types import ExtractionReport, Page


def decode_bytes(data: bytes, report: ExtractionReport) -> str:
    if data.startswith(codecs.BOM_UTF8):
        report.warnings.append("Decoded as UTF-8 (BOM).")
        return data[len(codecs.BOM_UTF8):].decode("utf-8", errors="replace")
    if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        report.warnings.append("Decoded as UTF-16 (BOM).")
        return data.decode("utf-16", errors="replace")
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        pass
    best = from_bytes(data).best()
    if best is not None and best.encoding:
        report.warnings.append(f"Not valid UTF-8; decoded as {best.encoding} (detected).")
        return str(best)
    for enc in ("cp1252", "latin-1"):
        try:
            text = data.decode(enc)
            report.warnings.append(f"Not valid UTF-8; decoded as {enc} (fallback).")
            return text
        except UnicodeDecodeError:
            continue
    report.warnings.append("Encoding could not be determined; undecodable bytes were replaced.")
    return data.decode("utf-8", errors="replace")


def extract_txt(data: bytes, report: ExtractionReport) -> tuple[list[Page], dict]:
    report.extractor = "txt"
    text = decode_bytes(data, report).replace("\r\n", "\n").replace("\r", "\n")
    return [Page(1, text)], {}
