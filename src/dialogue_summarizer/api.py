"""FastAPI service. Model loads once at startup; /health = process alive, /ready = model loaded.

Note: no ``from __future__ import annotations`` here on purpose: FastAPI must resolve the locally
defined dependency alias ``model_dep`` at runtime.
"""

import hmac
import logging
import time
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field

from dialogue_summarizer import __version__
from dialogue_summarizer.config import Settings, get_settings
from dialogue_summarizer.errors import InputTooLongError, ModelNotFoundError
from dialogue_summarizer.model import Summarizer, SummaryResult

logger = logging.getLogger("dialogue_summarizer.api")


class SummarizeRequest(BaseModel):
    dialogue: str = Field(min_length=1, examples=["Anna: Lunch tomorrow?\nBen: Yes, 12:30."])


class BatchRequest(BaseModel):
    dialogues: list[str] = Field(min_length=1)


class SummaryOut(BaseModel):
    summary: str
    truncated: bool
    input_tokens: int
    latency_ms: float


class BatchOut(BaseModel):
    summaries: list[SummaryOut]


class HealthOut(BaseModel):
    status: str
    version: str
    model_loaded: bool


def _out(r: SummaryResult) -> SummaryOut:
    return SummaryOut(
        summary=r.summary,
        truncated=r.truncated,
        input_tokens=r.input_tokens,
        latency_ms=round(r.latency_ms, 1),
    )


def create_app(
    settings: Settings | None = None,
    summarizer_factory: Callable[[Settings], Summarizer] = Summarizer.from_settings,
) -> FastAPI:
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        logging.basicConfig(
            level=cfg.log_level, format="%(asctime)s %(levelname)s %(name)s %(message)s"
        )
        app.state.summarizer = None
        app.state.load_error = None
        try:
            app.state.summarizer = await run_in_threadpool(summarizer_factory, cfg)
        except (
            ModelNotFoundError
        ) as exc:  # stay up so /health works and /ready explains the problem
            app.state.load_error = str(exc)
            logger.error("model not loaded: %s", exc)
        yield

    app = FastAPI(title="Dialogue Summarizer", version=__version__, lifespan=lifespan)

    @app.middleware("http")
    async def request_context(request: Request, call_next: Callable) -> Response:  # type: ignore[type-arg]
        rid = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
        t0 = time.perf_counter()
        response: Response = await call_next(request)
        response.headers["X-Request-ID"] = rid
        logger.info(
            "request id=%s %s %s -> %s %.0fms",
            rid,
            request.method,
            request.url.path,
            response.status_code,
            (time.perf_counter() - t0) * 1000,
        )
        return response

    def require_key(x_api_key: Annotated[str | None, Header()] = None) -> None:
        if cfg.api_key is None:
            return
        expected = cfg.api_key.get_secret_value()
        if x_api_key is None or not hmac.compare_digest(x_api_key, expected):
            raise HTTPException(status_code=401, detail="invalid or missing X-API-Key")

    def get_model(request: Request) -> Summarizer:
        model: Summarizer | None = request.app.state.summarizer
        if model is None:
            raise HTTPException(
                status_code=503, detail=request.app.state.load_error or "model not loaded"
            )
        return model

    model_dep = Annotated[Summarizer, Depends(get_model)]

    @app.get("/", include_in_schema=False)
    async def root() -> RedirectResponse:
        return RedirectResponse(url="/docs")

    @app.get("/health", response_model=HealthOut, tags=["ops"])
    async def health(request: Request) -> HealthOut:
        return HealthOut(
            status="ok", version=__version__, model_loaded=request.app.state.summarizer is not None
        )

    @app.get("/ready", tags=["ops"])
    async def ready(request: Request) -> dict[str, str]:
        if request.app.state.summarizer is None:
            raise HTTPException(
                status_code=503, detail=request.app.state.load_error or "model not loaded"
            )
        return {"status": "ready"}

    async def _run(model: Summarizer, texts: list[str]) -> list[SummaryResult]:
        try:
            return await run_in_threadpool(model.summarize, texts)
        except InputTooLongError as exc:
            raise HTTPException(status_code=413, detail=str(exc)) from exc

    @app.post(
        "/v1/summarize",
        response_model=SummaryOut,
        dependencies=[Depends(require_key)],
        tags=["summarize"],
    )
    async def summarize(body: SummarizeRequest, model: model_dep) -> SummaryOut:
        return _out((await _run(model, [body.dialogue]))[0])

    @app.post(
        "/v1/summarize/batch",
        response_model=BatchOut,
        dependencies=[Depends(require_key)],
        tags=["summarize"],
    )
    async def summarize_batch(body: BatchRequest, model: model_dep) -> BatchOut:
        if len(body.dialogues) > cfg.max_batch_items:
            raise HTTPException(
                status_code=413, detail=f"at most {cfg.max_batch_items} dialogues per request"
            )
        return BatchOut(summaries=[_out(r) for r in await _run(model, body.dialogues)])

    return app


def app_from_env() -> FastAPI:
    """Entry point for ``uvicorn dialogue_summarizer.api:app_from_env --factory``."""
    return create_app()
