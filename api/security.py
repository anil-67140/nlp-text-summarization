from __future__ import annotations

import hashlib
import hmac
import time
from collections import defaultdict, deque

from fastapi import Header, HTTPException, Request

from textSummarizer.core.settings import get_settings


def require_api_key(x_api_key: str | None = Header(default=None)) -> str:
    """Auth is enforced when SUMMARIZER_API_KEYS is set; otherwise open (development only — logged at startup)."""
    keys = [k.get_secret_value() for k in get_settings().api_keys]
    if not keys:
        return "anonymous"
    if not x_api_key or not any(hmac.compare_digest(x_api_key, k) for k in keys):
        raise HTTPException(status_code=401, detail="Missing or invalid API key.")
    # identity = hash of the FULL key (never a prefix: prefixes collide and would merge different users)
    return "k_" + hashlib.sha256(x_api_key.encode()).hexdigest()[:16]


class RateLimiter:
    """Sliding-window limiter, in-memory (per process). Use a shared store (e.g. Redis) behind multiple workers."""

    def __init__(self, per_minute: int, clock=time.monotonic):
        self.per_minute, self.clock = per_minute, clock
        self.hits: dict[str, deque[float]] = defaultdict(deque)

    def check(self, key: str) -> None:
        now = self.clock()
        q = self.hits[key]
        while q and now - q[0] > 60:
            q.popleft()
        if len(q) >= self.per_minute:
            raise HTTPException(status_code=429, detail="Rate limit exceeded.",
                                headers={"Retry-After": str(int(60 - (now - q[0])) + 1)})
        q.append(now)


def client_key(request: Request, label: str) -> str:
    return f"{label}|{request.client.host if request.client else 'unknown'}"
