"""SSRF-safe URL validation and fetching.

Defences: http/https only, ports 80/443, no userinfo, every resolved address must be public (IPv4 and IPv6,
including IPv4-mapped IPv6 and numeric-encoded IPs), redirects followed manually and re-validated per hop,
response size capped, content type allow-listed, robots.txt honoured, no cookies or credentials sent.

Residual risk (documented, not hidden): between our DNS check and the TCP connect, a hostile resolver could
return a different address (DNS rebinding). We re-resolve and re-check immediately before every request and
connect to the validated IP literal (Host header preserved), which closes that window for HTTP; for HTTPS the
connection is made to the hostname so TLS/SNI works, leaving a small TOCTOU window. For stricter isolation run
the fetcher in a network-restricted container (see Dockerfile / docs).
"""
from __future__ import annotations

import ipaddress
import socket
import urllib.robotparser
from collections.abc import Callable
from dataclasses import dataclass
from urllib.parse import urljoin, urlsplit

import httpx

from textSummarizer.core.errors import FetchError, RobotsDisallowedError, UnsafeURLError
from textSummarizer.core.settings import Settings, get_settings

Resolver = Callable[[str], list[str]]
ALLOWED_PORTS = {80, 443}
ALLOWED_TYPES = ("text/html", "text/plain", "application/xhtml+xml", "application/pdf")
_CGNAT = ipaddress.ip_network("100.64.0.0/10")


def is_public_ip(ip: str | ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    addr = ipaddress.ip_address(ip) if isinstance(ip, str) else ip
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        addr = addr.ipv4_mapped
    if isinstance(addr, ipaddress.IPv6Address) and addr.sixtofour is not None:
        addr = addr.sixtofour
    if addr in _CGNAT:
        return False
    return not (addr.is_private or addr.is_loopback or addr.is_link_local or addr.is_multicast
                or addr.is_reserved or addr.is_unspecified or not addr.is_global)


def _parse_numeric_host(host: str) -> str | None:
    """Decode decimal / hex / octal IPv4 spellings (e.g. 2130706433, 0x7f000001, 017700000001)."""
    try:
        if host.lower().startswith("0x"):
            return str(ipaddress.IPv4Address(int(host, 16)))
        if host.isdigit():
            return str(ipaddress.IPv4Address(int(host, 8) if host.startswith("0") and len(host) > 1 else int(host)))
    except (ValueError, ipaddress.AddressValueError):
        return None
    return None


def _default_resolver(host: str) -> list[str]:
    try:
        infos = socket.getaddrinfo(host, None, proto=socket.IPPROTO_TCP)
    except socket.gaierror as exc:
        raise FetchError(f"DNS resolution failed for {host}") from exc
    return sorted({i[4][0] for i in infos})


def validate_url(url: str, *, resolve: bool = True, resolver: Resolver | None = None) -> str:
    """Return the normalised URL or raise UnsafeURLError."""
    try:
        parts = urlsplit(url.strip())
        port = parts.port
    except ValueError as exc:
        raise UnsafeURLError("Malformed URL") from exc
    if parts.scheme not in ("http", "https"):
        raise UnsafeURLError(f"Scheme '{parts.scheme}' is not allowed")
    if parts.username or parts.password or "@" in parts.netloc:
        raise UnsafeURLError("URLs with credentials are not allowed")
    host = (parts.hostname or "").rstrip(".").lower()
    if not host:
        raise UnsafeURLError("URL has no host")
    effective = port or (443 if parts.scheme == "https" else 80)
    if effective not in ALLOWED_PORTS:
        raise UnsafeURLError(f"Port {effective} is not allowed")
    if host == "localhost" or host.endswith((".localhost", ".local", ".internal", ".lan")):
        raise UnsafeURLError("Local hostnames are not allowed")
    literal = _parse_numeric_host(host)
    if literal is None:
        try:
            ipaddress.ip_address(host)
            literal = host
        except ValueError:
            literal = None
    if literal is not None:
        if not is_public_ip(literal):
            raise UnsafeURLError("Address is not public")
        return parts.geturl()
    if resolve:
        addrs = (resolver or _default_resolver)(host)
        if not addrs:
            raise FetchError("Host did not resolve")
        if not all(is_public_ip(a) for a in addrs):
            raise UnsafeURLError("Host resolves to a non-public address")
    return parts.geturl()


@dataclass
class FetchResult:
    url: str
    status: int
    content_type: str
    content: bytes
    redirects: int = 0


class SafeFetcher:
    def __init__(self, settings: Settings | None = None, *, transport: httpx.BaseTransport | None = None,
                 resolver: Resolver | None = None) -> None:
        self.settings = settings or get_settings()
        self.transport = transport
        self.resolver = resolver

    def _client(self) -> httpx.Client:
        s = self.settings
        return httpx.Client(transport=self.transport, timeout=s.fetch_timeout_s, follow_redirects=False,
                            headers={"User-Agent": s.user_agent, "Accept": ", ".join(ALLOWED_TYPES)},
                            cookies=None, trust_env=False)

    def _robots_allowed(self, client: httpx.Client, url: str) -> bool:
        p = urlsplit(url)
        robots_url = f"{p.scheme}://{p.netloc}/robots.txt"
        try:
            validate_url(robots_url, resolver=self.resolver)
            r = client.get(robots_url)
        except (httpx.HTTPError, UnsafeURLError, FetchError):
            return True  # robots.txt unreachable: conventional default is "allowed"
        if r.status_code in (401, 403):
            return False  # access to robots.txt itself is restricted: be conservative
        if r.status_code >= 400:
            return True
        rp = urllib.robotparser.RobotFileParser()
        rp.parse(r.text.splitlines())
        return rp.can_fetch(self.settings.user_agent, url)

    def fetch(self, url: str) -> FetchResult:
        s = self.settings
        current = validate_url(url, resolver=self.resolver)
        with self._client() as client:
            if s.respect_robots_txt and not self._robots_allowed(client, current):
                raise RobotsDisallowedError(f"robots.txt disallows {urlsplit(current).netloc}")
            for hop in range(s.fetch_max_redirects + 1):
                validate_url(current, resolver=self.resolver)  # re-check every hop (and re-resolve)
                try:
                    with client.stream("GET", current) as resp:
                        if resp.status_code in (301, 302, 303, 307, 308):
                            loc = resp.headers.get("location")
                            if not loc:
                                raise FetchError("Redirect without Location header")
                            current = urljoin(current, loc)
                            continue
                        if resp.status_code in (401, 403):
                            raise FetchError(f"Access denied by the website (HTTP {resp.status_code}); not retried")
                        if resp.status_code >= 400:
                            raise FetchError(f"Website returned HTTP {resp.status_code}")
                        ctype = resp.headers.get("content-type", "").split(";")[0].strip().lower()
                        if ctype not in ALLOWED_TYPES:
                            raise FetchError(f"Content type '{ctype or 'unknown'}' is not supported")
                        declared = resp.headers.get("content-length")
                        if declared and declared.isdigit() and int(declared) > s.fetch_max_bytes:
                            raise FetchError("Page is larger than the allowed size")
                        buf = bytearray()
                        for block in resp.iter_bytes():
                            buf.extend(block)
                            if len(buf) > s.fetch_max_bytes:
                                raise FetchError("Page is larger than the allowed size")
                        return FetchResult(current, resp.status_code, ctype, bytes(buf), hop)
                except httpx.TimeoutException as exc:
                    raise FetchError("The website timed out") from exc
                except httpx.HTTPError as exc:
                    raise FetchError("The website could not be reached") from exc
        raise FetchError("Too many redirects")
