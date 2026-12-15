"""OpenAI-compatible chat client over httpx, with retries, rate limiting and provider fallback.

Security notes: API keys are held as ``SecretStr``, only placed in the Authorization header at request time,
and every message that leaves this module (exceptions, logs) is passed through ``redact`` and a literal
key replacement. 401/403 messages never include the response body.
"""
from __future__ import annotations

import json
import random
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from typing import Any, Literal, Protocol, runtime_checkable
from urllib.parse import urlparse

import httpx
from pydantic import SecretStr
from tenacity import RetryCallState, Retrying, retry_if_exception_type, stop_after_attempt

from textSummarizer.core.errors import ConfigurationError, ProviderError, TransientProviderError
from textSummarizer.utils.logging import get_logger, redact
from textSummarizer.utils.tokens import heuristic_token_count

log = get_logger("llm.client")

Role = Literal["system", "user", "assistant"]
Provider = Literal["openai", "groq", "ollama", "custom"]
_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1", "[::1]"}


@dataclass(frozen=True)
class ChatMessage:
    role: Role
    content: str

    def to_dict(self) -> dict[str, str]:
        return {"role": self.role, "content": self.content}


@dataclass
class LLMResponse:
    text: str
    input_tokens: int
    output_tokens: int
    model: str
    finish_reason: str | None = None
    # False when the provider sent no usage block and the token counts are our own estimates.
    raw_usage_present: bool = True


@runtime_checkable
class LLMClient(Protocol):
    name: str
    model: str
    external: bool
    context_tokens: int

    def chat(self, messages: Sequence[ChatMessage], *, temperature: float = 0.2,
             max_tokens: int | None = None, seed: int | None = None) -> LLMResponse: ...

    def stream(self, messages: Sequence[ChatMessage], *, temperature: float = 0.2,
               max_tokens: int | None = None, seed: int | None = None) -> Iterator[str]: ...


class RateLimiter:
    """Thread-safe token bucket: `rate_per_minute` sustained, `burst` immediate. Clock/sleep injectable."""

    def __init__(self, rate_per_minute: float, burst: int | None = None, *,
                 clock: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep):
        if rate_per_minute <= 0:
            raise ConfigurationError("rate_per_minute must be positive.")
        self.rate_per_s = rate_per_minute / 60.0
        self.capacity = float(burst if burst is not None else max(1, int(rate_per_minute // 6) or 1))
        self._tokens = self.capacity
        self._clock = clock
        self._sleep = sleep
        self._last = clock()
        self._lock = threading.Lock()

    def acquire(self) -> float:
        """Block until one token is available; returns total seconds waited."""
        waited = 0.0
        while True:
            with self._lock:
                now = self._clock()
                self._tokens = min(self.capacity, self._tokens + (now - self._last) * self.rate_per_s)
                self._last = now
                if self._tokens >= 1.0:
                    self._tokens -= 1.0
                    return waited
                need = (1.0 - self._tokens) / self.rate_per_s
            self._sleep(need)
            waited += need


class _Retryable(TransientProviderError):
    """Transient failure carrying the server's Retry-After hint (seconds)."""

    def __init__(self, message: str, retry_after: float | None = None):
        super().__init__(message)
        self.retry_after = retry_after


def parse_retry_after(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        dt = parsedate_to_datetime(value)
        return max(0.0, dt.timestamp() - time.time())
    except (TypeError, ValueError):
        return None


class OpenAICompatibleClient:
    """Chat-completions client for any OpenAI-compatible endpoint (OpenAI, Groq, Ollama, vLLM...)."""

    def __init__(self, base_url: str, api_key: str | SecretStr | None, model: str, *, external: bool,
                 context_tokens: int, timeout: float = 60.0, max_retries: int = 3,
                 transport: httpx.BaseTransport | None = None, rate_limiter: RateLimiter | None = None,
                 name: str = "openai-compatible", sleep: Callable[[float], None] = time.sleep,
                 backoff_base_s: float = 1.0, backoff_max_s: float = 60.0,
                 rng: random.Random | None = None, key_env_var: str | None = None):
        if context_tokens <= 0:
            raise ConfigurationError("context_tokens must be positive.")
        self.base_url = base_url.rstrip("/")
        self._key = api_key if isinstance(api_key, SecretStr) or api_key is None else SecretStr(api_key)
        self.model = model
        self.external = external
        self.context_tokens = context_tokens
        self.name = name
        self.max_retries = max(0, max_retries)
        self.rate_limiter = rate_limiter
        self._sleep = sleep
        self._base = backoff_base_s
        self._max = backoff_max_s
        self._rng = rng or random.Random()  # noqa: S311 - retry jitter
        self._key_env = key_env_var
        self._http = httpx.Client(transport=transport, timeout=timeout)

    def __repr__(self) -> str:  # never include the key
        return f"OpenAICompatibleClient(name={self.name!r}, model={self.model!r}, base_url={self.base_url!r})"

    def close(self) -> None:
        self._http.close()

    # ---- helpers ---------------------------------------------------------------------------------
    def _clean(self, text: str) -> str:
        out = redact(text)
        if self._key is not None:
            secret = self._key.get_secret_value()
            if secret:
                out = out.replace(secret, "[REDACTED]")
        return out

    def _headers(self) -> dict[str, str]:
        h = {"Content-Type": "application/json", "Accept": "application/json"}
        if self._key is not None:
            h["Authorization"] = f"Bearer {self._key.get_secret_value()}"
        return h

    def _payload(self, messages: Sequence[ChatMessage], temperature: float, max_tokens: int | None,
                 seed: int | None, stream: bool) -> dict[str, Any]:
        body: dict[str, Any] = {"model": self.model, "messages": [m.to_dict() for m in messages],
                                "temperature": temperature, "stream": stream}
        if max_tokens is not None:
            body["max_tokens"] = max_tokens
        if seed is not None:
            body["seed"] = seed
        if stream:
            body["stream_options"] = {"include_usage": True}
        return body

    def _raise_for_status(self, resp: httpx.Response) -> None:
        code = resp.status_code
        if code < 400:
            return
        retry_after = parse_retry_after(resp.headers.get("retry-after"))
        if code in (401, 403):
            hint = f" (check {self._key_env})" if self._key_env else ""
            raise ProviderError(f"Provider '{self.name}' rejected the credentials (HTTP {code}){hint}.",
                                user_message="The model provider rejected the configured credentials.")
        if code == 429 or code >= 500:
            raise _Retryable(f"Provider '{self.name}' returned HTTP {code}.", retry_after)
        try:
            detail = resp.text[:300]
        except httpx.ResponseNotRead:
            detail = ""
        raise ProviderError(f"Provider '{self.name}' rejected the request (HTTP {code}): {self._clean(detail)}")

    def _wait(self, state: RetryCallState) -> float:
        exc = state.outcome.exception() if state.outcome else None
        hint = getattr(exc, "retry_after", None)
        expo = min(self._max, self._base * (2 ** (state.attempt_number - 1)))
        delay = expo * (0.5 + self._rng.random() * 0.5)  # jitter in [0.5, 1.0) of the exponential step
        if hint is not None:
            delay = max(delay, float(hint))  # honour Retry-After, never sleep less than asked
        return delay

    def _retrying(self) -> Retrying:
        return Retrying(stop=stop_after_attempt(self.max_retries + 1), wait=self._wait,
                        retry=retry_if_exception_type(_Retryable), sleep=self._sleep, reraise=True)

    def _send(self, body: dict[str, Any], *, stream: bool) -> httpx.Response:
        if self.rate_limiter is not None:
            self.rate_limiter.acquire()
        try:
            req = self._http.build_request("POST", f"{self.base_url}/chat/completions", json=body,
                                           headers=self._headers())
            resp = self._http.send(req, stream=stream)
        except httpx.TimeoutException as exc:
            raise _Retryable(f"Provider '{self.name}' timed out.") from exc
        except httpx.TransportError as exc:
            raise _Retryable(f"Provider '{self.name}' connection failed: {type(exc).__name__}.") from exc
        try:
            self._raise_for_status(resp)
        except Exception:
            resp.close()
            raise
        return resp

    def _call(self, body: dict[str, Any], *, stream: bool) -> httpx.Response:
        try:
            return self._retrying()(self._send, body, stream=stream)
        except _Retryable as exc:
            raise TransientProviderError(
                f"Provider '{self.name}' still failing after {self.max_retries + 1} attempts: {exc}") from None

    # ---- public API ------------------------------------------------------------------------------
    def chat(self, messages: Sequence[ChatMessage], *, temperature: float = 0.2,
             max_tokens: int | None = None, seed: int | None = None) -> LLMResponse:
        body = self._payload(messages, temperature, max_tokens, seed, stream=False)
        resp = self._call(body, stream=False)
        try:
            data = resp.json()
            choice = data["choices"][0]
            text = choice["message"]["content"] or ""
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise ProviderError(f"Provider '{self.name}' returned a malformed response.") from exc
        usage = data.get("usage") or {}
        present = "prompt_tokens" in usage and "completion_tokens" in usage
        if present:
            tin, tout = int(usage["prompt_tokens"]), int(usage["completion_tokens"])
        else:
            tin = sum(heuristic_token_count(m.content) for m in messages)
            tout = heuristic_token_count(text)
        return LLMResponse(text=text, input_tokens=tin, output_tokens=tout, model=data.get("model", self.model),
                           finish_reason=choice.get("finish_reason"), raw_usage_present=present)

    def stream(self, messages: Sequence[ChatMessage], *, temperature: float = 0.2,
               max_tokens: int | None = None, seed: int | None = None) -> Iterator[str]:
        """Yield text deltas from an SSE stream. Connection setup is retried; a failure after the first
        byte is raised (a half-delivered answer cannot be safely replayed)."""
        body = self._payload(messages, temperature, max_tokens, seed, stream=True)
        resp = self._call(body, stream=True)
        try:
            for line in resp.iter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    obj = json.loads(data)
                except ValueError:
                    continue
                for choice in obj.get("choices") or []:
                    piece = (choice.get("delta") or {}).get("content")
                    if piece:
                        yield piece
        except httpx.TransportError as exc:
            raise TransientProviderError(f"Provider '{self.name}' stream interrupted.") from exc
        finally:
            resp.close()


class FallbackClient:
    """Try clients in order; a ProviderError from one moves on to the next. Failures are counted per provider."""

    def __init__(self, clients: Sequence[LLMClient]):
        if not clients:
            raise ConfigurationError("FallbackClient needs at least one client.")
        self.clients = list(clients)
        self.provider_failures: dict[str, int] = {c.name: 0 for c in self.clients}
        self.name = "fallback(" + ",".join(c.name for c in self.clients) + ")"
        self.model = self.clients[0].model
        self.external = any(c.external for c in self.clients)  # fail closed for consent purposes
        self.context_tokens = min(c.context_tokens for c in self.clients)  # safe for every member

    def _record(self, client: LLMClient, exc: Exception, errors: list[str]) -> None:
        self.provider_failures[client.name] = self.provider_failures.get(client.name, 0) + 1
        errors.append(f"{client.name}: {type(exc).__name__}")
        log.warning("provider %s failed (%s); trying next", client.name, type(exc).__name__)

    def _fail(self, errors: list[str], last: ProviderError) -> ProviderError:
        cls = TransientProviderError if isinstance(last, TransientProviderError) else ProviderError
        return cls(f"All providers failed ({'; '.join(errors)}).")

    def chat(self, messages: Sequence[ChatMessage], *, temperature: float = 0.2,
             max_tokens: int | None = None, seed: int | None = None) -> LLMResponse:
        errors: list[str] = []
        last: ProviderError | None = None
        for c in self.clients:
            try:
                return c.chat(messages, temperature=temperature, max_tokens=max_tokens, seed=seed)
            except ProviderError as exc:
                last = exc
                self._record(c, exc, errors)
        assert last is not None
        raise self._fail(errors, last) from last

    def stream(self, messages: Sequence[ChatMessage], *, temperature: float = 0.2,
               max_tokens: int | None = None, seed: int | None = None) -> Iterator[str]:
        errors: list[str] = []
        last: ProviderError | None = None
        for c in self.clients:
            started = False
            try:
                for piece in c.stream(messages, temperature=temperature, max_tokens=max_tokens, seed=seed):
                    started = True
                    yield piece
                return
            except ProviderError as exc:
                if started:  # cannot splice two providers' output
                    self._record(c, exc, errors)
                    raise
                last = exc
                self._record(c, exc, errors)
        assert last is not None
        raise self._fail(errors, last) from last


def _is_local(url: str) -> bool:
    return (urlparse(url).hostname or "") in _LOCAL_HOSTS


def make_client(provider: Provider, model: str, settings: Any | None = None, *, base_url: str | None = None,
                api_key: str | SecretStr | None = None, context_tokens: int = 8192,
                external: bool | None = None, transport: httpx.BaseTransport | None = None,
                sleep: Callable[[float], None] = time.sleep) -> OpenAICompatibleClient:
    """Build a client from Settings. `context_tokens` defaults to a conservative 8192: set it to the real
    window of your model, because this package does not know it. Missing key -> ConfigurationError."""
    if settings is None:
        from textSummarizer.core.settings import get_settings
        settings = get_settings()
    limiter = RateLimiter(settings.llm_requests_per_minute) if settings.llm_requests_per_minute > 0 else None
    common: dict[str, Any] = dict(context_tokens=context_tokens, timeout=settings.llm_timeout_s,
                                  max_retries=settings.llm_max_retries, transport=transport,
                                  rate_limiter=limiter, sleep=sleep, name=provider)
    if provider in ("openai", "groq"):
        key = getattr(settings, f"{provider}_api_key")
        env = f"SUMMARIZER_{provider.upper()}_API_KEY"
        if key is None or not key.get_secret_value():
            raise ConfigurationError(f"Missing API key for provider '{provider}': set {env}.")
        url = getattr(settings, f"{provider}_base_url")
        return OpenAICompatibleClient(url, key, model, external=True, key_env_var=env, **common)
    if provider == "ollama":
        url = settings.ollama_base_url
        return OpenAICompatibleClient(url, None, model, external=not _is_local(url), **common)
    if provider == "custom":
        if not base_url:
            raise ConfigurationError("Provider 'custom' requires base_url.")
        ext = external if external is not None else not _is_local(base_url)
        return OpenAICompatibleClient(base_url, api_key, model, external=ext, **common)
    raise ConfigurationError(f"Unknown provider '{provider}'. Use openai, groq, ollama or custom.")
