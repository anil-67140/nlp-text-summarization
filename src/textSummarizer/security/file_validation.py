"""Upload validation: magic-byte type detection, size/page limits, safe names, zip-bomb guards."""
from __future__ import annotations

import io
import re
import unicodedata
import zipfile

from textSummarizer.core.errors import FileTooLargeError, UnsupportedFileTypeError
from textSummarizer.core.settings import Settings, get_settings

ALLOWED_TYPES = ("txt", "pdf", "docx", "html")
_EXT = {"txt": "txt", "md": "txt", "text": "txt", "pdf": "pdf", "docx": "docx", "html": "html", "htm": "html"}
_RESERVED = {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(1, 10)), *(f"lpt{i}" for i in range(1, 10))}
_BINARY_MAGIC = (b"MZ", b"\x7fELF", b"PK\x03\x04", b"\x1f\x8b", b"Rar!", b"7z\xbc\xaf", b"\xca\xfe\xba\xbe",
                 b"\xd0\xcf\x11\xe0", b"\x89PNG", b"\xff\xd8\xff", b"GIF8")
MAX_DOCX_ENTRIES = 2000
MAX_DOCX_UNCOMPRESSED = 200 * 1024 * 1024
MAX_DOCX_RATIO = 100


def safe_filename(name: str) -> str:
    name = name.replace("\\", "/").split("/")[-1]
    name = unicodedata.normalize("NFKC", name)
    name = re.sub(r"[\x00-\x1f\x7f]", "", name).strip(" .")
    name = re.sub(r"[^\w.\- ]", "_", name, flags=re.UNICODE)[:120] or "upload"
    if name.split(".")[0].lower() in _RESERVED:
        name = "_" + name
    return name


def _ext(filename: str) -> str:
    return filename.rsplit(".", 1)[-1].lower() if "." in filename else ""


def _check_docx(data: bytes) -> bool:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            infos = zf.infolist()
            if "word/document.xml" not in {i.filename for i in infos}:
                return False
            if len(infos) > MAX_DOCX_ENTRIES:
                raise FileTooLargeError("The DOCX file contains too many internal entries.")
            total = sum(i.file_size for i in infos)
            comp = max(sum(i.compress_size for i in infos), 1)
            if total > MAX_DOCX_UNCOMPRESSED or total / comp > MAX_DOCX_RATIO:
                raise FileTooLargeError("The DOCX file expands to an unsafe size (possible zip bomb).")
            if any(i.filename.startswith(("/", "..")) or ".." in i.filename.split("/") for i in infos):
                raise UnsupportedFileTypeError("The DOCX file contains unsafe paths.")
            return True
    except zipfile.BadZipFile:
        return False


def detect_file_type(data: bytes, filename: str) -> str:
    """Detect by content, cross-check against the extension; raise if unsupported or mismatched."""
    ext = _EXT.get(_ext(filename))
    head = data[:2048].lstrip(b"\xef\xbb\xbf \t\r\n")
    if data[:5] == b"%PDF-":
        kind = "pdf"
    elif data[:4] == b"PK\x03\x04":
        if not _check_docx(data):
            raise UnsupportedFileTypeError("Archives other than DOCX are not accepted.")
        kind = "docx"
    elif any(data.startswith(m) for m in _BINARY_MAGIC):
        raise UnsupportedFileTypeError("Executable, archive or image content is not accepted.")
    elif head[:15].lower().startswith((b"<!doctype html", b"<html")) or b"<html" in head[:1024].lower():
        kind = "html"
    else:
        if b"\x00" in data[:8192]:
            raise UnsupportedFileTypeError("Binary content is not accepted.")
        kind = "txt"
    if ext is None:
        raise UnsupportedFileTypeError(f"Unsupported file extension '.{_ext(filename)}'.")
    if kind != ext and not (kind == "txt" and ext == "txt") and not (kind == "html" and ext == "txt"):
        raise UnsupportedFileTypeError(f"File content looks like {kind.upper()} but the name says .{_ext(filename)}.")
    return ext if kind == "txt" else kind


def validate_upload(data: bytes, filename: str, settings: Settings | None = None) -> tuple[str, str]:
    """Return (safe_filename, file_type) or raise. Page limits are enforced by the PDF extractor."""
    s = settings or get_settings()
    if not data:
        raise UnsupportedFileTypeError("The file is empty.")
    if len(data) > s.max_upload_mb * 1024 * 1024:
        raise FileTooLargeError(f"The file is larger than {s.max_upload_mb} MB.")
    name = safe_filename(filename)
    return name, detect_file_type(data, name)
