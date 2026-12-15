import io
import zipfile

import httpx
import pytest

from textSummarizer.core.errors import (
    FetchError,
    FileTooLargeError,
    RobotsDisallowedError,
    UnsafeURLError,
    UnsupportedFileTypeError,
)
from textSummarizer.core.settings import Settings
from textSummarizer.security.file_validation import detect_file_type, safe_filename, validate_upload
from textSummarizer.security.url_guard import SafeFetcher, is_public_ip, validate_url

PUBLIC = lambda host: ["93.184.216.34"]  # noqa: E731


@pytest.mark.parametrize("url", [
    "http://127.0.0.1/", "http://10.0.0.5/x", "http://192.168.1.1/", "http://172.16.0.1/",
    "http://169.254.169.254/latest/meta-data", "http://[::1]/", "http://[::ffff:127.0.0.1]/",
    "http://2130706433/", "http://0x7f000001/", "http://017700000001/", "http://100.64.0.1/",
    "http://0.0.0.0/", "http://localhost/", "http://svc.internal/", "http://user:pw@example.com/",
    "file:///etc/passwd", "gopher://example.com/", "ftp://example.com/", "http://example.com:8080/",
    "http://[fe80::1]/", "http://[fc00::1]/",
])
def test_blocked_urls(url):
    with pytest.raises(UnsafeURLError):
        validate_url(url, resolver=PUBLIC)


def test_dns_to_private_blocked_and_public_allowed():
    with pytest.raises(UnsafeURLError):
        validate_url("http://evil.example/", resolver=lambda h: ["93.184.216.34", "10.0.0.1"])
    assert validate_url("https://example.com/a", resolver=PUBLIC).startswith("https://example.com")


def test_is_public_ip():
    assert is_public_ip("8.8.8.8") and not is_public_ip("::ffff:10.0.0.1") and not is_public_ip("224.0.0.1")


def _fetcher(handler, **kw):
    s = Settings(respect_robots_txt=kw.pop("robots", False), **kw)
    return SafeFetcher(s, transport=httpx.MockTransport(handler), resolver=PUBLIC)


def test_fetch_ok_and_no_credentials_sent():
    seen = {}
    def h(req):
        seen.update(req.headers)
        return httpx.Response(200, headers={"content-type": "text/html; charset=utf-8"}, content=b"<html>hi</html>")
    r = _fetcher(h).fetch("https://example.com/")
    assert r.content == b"<html>hi</html>" and "cookie" not in seen and "authorization" not in seen


def test_redirect_to_internal_blocked():
    def h(req):
        return httpx.Response(302, headers={"location": "http://169.254.169.254/"})
    with pytest.raises(UnsafeURLError):
        _fetcher(h).fetch("https://example.com/")


def test_too_many_redirects():
    def h(req):
        return httpx.Response(302, headers={"location": "https://example.com/again"})
    with pytest.raises(FetchError):
        _fetcher(h, fetch_max_redirects=2).fetch("https://example.com/")


def test_oversized_body_rejected_not_truncated():
    def h(req):
        return httpx.Response(200, headers={"content-type": "text/plain"}, content=b"x" * 5000)
    with pytest.raises(FetchError):
        _fetcher(h, fetch_max_bytes=1000).fetch("https://example.com/")


def test_disallowed_content_type_and_access_denied():
    with pytest.raises(FetchError):
        _fetcher(lambda r: httpx.Response(200, headers={"content-type": "application/zip"}, content=b"x")
                 ).fetch("https://example.com/")
    with pytest.raises(FetchError, match="denied"):
        _fetcher(lambda r: httpx.Response(403, content=b"no")).fetch("https://example.com/")


def test_robots_disallow():
    def h(req):
        if req.url.path == "/robots.txt":
            return httpx.Response(200, text="User-agent: *\nDisallow: /private")
        return httpx.Response(200, headers={"content-type": "text/plain"}, content=b"secret")
    f = _fetcher(h, robots=True)
    with pytest.raises(RobotsDisallowedError):
        f.fetch("https://example.com/private/page")
    assert f.fetch("https://example.com/public").content == b"secret"


def test_file_type_detection_and_mismatch():
    assert detect_file_type(b"%PDF-1.7 ...", "a.pdf") == "pdf"
    assert detect_file_type("héllo".encode(), "a.txt") == "txt"
    assert detect_file_type(b"<!DOCTYPE html><html></html>", "a.html") == "html"
    with pytest.raises(UnsupportedFileTypeError):
        detect_file_type(b"%PDF-1.7", "a.txt")
    with pytest.raises(UnsupportedFileTypeError):
        detect_file_type(b"MZ\x90\x00", "a.txt")
    with pytest.raises(UnsupportedFileTypeError):
        detect_file_type(b"hello", "a.exe")


def _zip(entries: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for k, v in entries.items():
            z.writestr(k, v)
    return buf.getvalue()


def test_zip_bomb_and_non_docx_zip():
    bomb = _zip({"word/document.xml": b"0" * (150 * 1024 * 1024)})
    with pytest.raises(FileTooLargeError):
        detect_file_type(bomb, "a.docx")
    with pytest.raises(UnsupportedFileTypeError):
        detect_file_type(_zip({"x.txt": b"hi"}), "a.docx")
    assert detect_file_type(_zip({"word/document.xml": b"<w/>"}), "a.docx") == "docx"


def test_size_limit_and_filename_sanitising():
    with pytest.raises(FileTooLargeError):
        validate_upload(b"a" * (2 * 1024 * 1024), "a.txt", Settings(max_upload_mb=1))
    assert safe_filename("../../etc/passwd") == "passwd"
    assert safe_filename("a\x00b\r\n.txt") == "ab.txt"
    assert safe_filename("CON.txt").startswith("_")
    assert safe_filename("..") == "upload"
