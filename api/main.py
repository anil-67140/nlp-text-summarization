"""FastAPI application. Run: uvicorn api.main:create_app --factory  (repo root on PYTHONPATH)."""
from __future__ import annotations

import time
import uuid
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api.jobs import JobStore
from api.schemas.models import (
    EvaluateRequest,
    JobOut,
    MethodOut,
    OptionsIn,
    SummaryOut,
    TextRequest,
    UrlRequest,
)
from api.security import RateLimiter, client_key, require_api_key
from textSummarizer.core.errors import (
    ConfigurationError,
    ConsentRequiredError,
    ContextOverflowError,
    ExtractionError,
    FetchError,
    FileTooLargeError,
    ProviderError,
    RobotsDisallowedError,
    SummarizerError,
    UnsafeURLError,
    UnsupportedFileTypeError,
)
from textSummarizer.core.settings import get_settings
from textSummarizer.core.types import Document, SummaryResult
from textSummarizer.ingestion import ingest_bytes, ingest_text, ingest_url
from textSummarizer.service import SummarizationService
from textSummarizer.utils.logging import configure_logging, get_logger

log = get_logger("api")
STATUS = {UnsupportedFileTypeError: 415, FileTooLargeError: 413, UnsafeURLError: 400, RobotsDisallowedError: 403,
          FetchError: 502, ConsentRequiredError: 403, ContextOverflowError: 422, ConfigurationError: 503,
          ProviderError: 502, ExtractionError: 422, SummarizerError: 422}
MAX_BODY_SLACK = 1_000_000  # multipart overhead


def to_out(res: SummaryResult, doc: Document | None = None) -> dict[str, Any]:
    return SummaryOut(
        summary=res.text, method=res.method, category=res.category, model=res.model, verbatim=res.verbatim,
        ai_generated=not res.verbatim, warnings=res.warnings,
        sources=[{"doc_id": s.doc_id, "text": s.text, "start_char": s.start_char, "end_char": s.end_char,
                  "page": s.page, "score": s.score} for s in res.sources],
        usage={"input_tokens": res.usage.input_tokens, "output_tokens": res.usage.output_tokens,
               "calls": res.usage.calls, "chunks": res.usage.chunks, "elapsed_s": round(res.usage.elapsed_s, 4),
               "est_cost_usd": res.usage.est_cost_usd if res.metadata.get("cost_known", True) else None},
        extraction=doc.report.to_dict() if doc else None,
        metadata={k: v for k, v in res.metadata.items() if k in ("path", "prompt_version", "n_chunks", "depth",
                                                                  "cost_known", "doc_id", "n_documents")},
    ).model_dump()


def create_app() -> FastAPI:
    settings = get_settings()
    configure_logging(settings.log_level, settings.log_json)
    service = SummarizationService(settings)
    limiter = RateLimiter(settings.api_rate_limit_per_minute)
    jobs = JobStore(str(settings.data_dir / "jobs.sqlite3") if _ensure(settings.data_dir) else ":memory:",
                    settings.retention_hours)
    max_bytes = settings.max_upload_mb * 1024 * 1024

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if not settings.api_keys:
            log.warning("API authentication is DISABLED (SUMMARIZER_API_KEYS is empty). Development use only.")
        yield

    app = FastAPI(title="Text Summarizer & Document Intelligence API", version="1.0.0", lifespan=lifespan,
                  docs_url="/docs", redoc_url=None)
    if settings.cors_origins:
        app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_methods=["GET", "POST", "DELETE"],
                           allow_headers=["x-api-key", "content-type"])

    @app.middleware("http")
    async def guard(request: Request, call_next):
        rid, t0 = uuid.uuid4().hex[:12], time.perf_counter()
        cl = request.headers.get("content-length")
        if cl and cl.isdigit() and int(cl) > max_bytes * settings.max_files_per_request + MAX_BODY_SLACK:
            return JSONResponse({"error": "request_too_large"}, status_code=413)
        response = await call_next(request)
        response.headers.update({"X-Request-ID": rid, "X-Content-Type-Options": "nosniff", "Cache-Control": "no-store"})
        log.info("request", extra={"rid": rid, "path": request.url.path, "status": response.status_code,
                                   "latency_ms": round((time.perf_counter() - t0) * 1000, 1)})
        return response

    @app.exception_handler(SummarizerError)
    async def handle(_: Request, exc: SummarizerError):
        code = next((c for t, c in STATUS.items() if isinstance(exc, t)), 422)
        return JSONResponse({"error": type(exc).__name__, "detail": exc.user_message}, status_code=code)

    def auth(request: Request, key: str = Depends(require_api_key)) -> str:
        limiter.check(client_key(request, key))
        return key

    def run(doc: Document, method: str, options: OptionsIn, body: Any) -> SummaryResult:
        return service.summarize(doc, method, options.to_options(), consent=getattr(body, "consent_external", False),
                                 provider=getattr(body, "provider", None), model=getattr(body, "model", None))

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "version": app.version}

    @app.get("/v1/models", response_model=list[MethodOut])
    def models(_: str = Depends(auth)):
        return [m.__dict__ for m in service.methods()]

    @app.post("/v1/summarize/text", response_model=SummaryOut)
    def summarize_text(body: TextRequest, _: str = Depends(auth)):
        doc = ingest_text(body.text, settings=settings)
        return to_out(run(doc, body.method, body.options, body), doc)

    @app.post("/v1/summarize/url", response_model=SummaryOut)
    def summarize_url(body: UrlRequest, _: str = Depends(auth)):
        doc = ingest_url(body.url, settings=settings)
        return to_out(run(doc, body.method, body.options, body), doc)

    async def read_upload(f: UploadFile) -> tuple[str, bytes]:
        data = await f.read(max_bytes + 1)  # bounded read: never buffers more than the limit
        if len(data) > max_bytes:
            raise FileTooLargeError(f"The file is larger than {settings.max_upload_mb} MB.")
        return f.filename or "upload", data

    @app.post("/v1/summarize/upload", response_model=SummaryOut)
    async def summarize_upload(request: Request, file: UploadFile = File(...), method: str = "textrank",
                               length: str = "medium", style: str = "general", _: str = Depends(auth)):
        name, data = await read_upload(file)
        doc = ingest_bytes(data, name, settings=settings)
        opts = OptionsIn(length=length, style=style)  # type: ignore[arg-type]
        return to_out(run(doc, method, opts, None), doc)

    @app.post("/v1/jobs/summarize/multi", response_model=JobOut, status_code=202)
    async def summarize_multi(request: Request, files: list[UploadFile] = File(...), method: str = "textrank",
                              length: str = "medium", key: str = Depends(auth)):
        if len(files) > settings.max_files_per_request:
            raise HTTPException(413, f"At most {settings.max_files_per_request} files per request.")
        from textSummarizer.ingestion import ingest_many
        items = [await read_upload(f) for f in files]
        batch = ingest_many(items, settings=settings)
        if not batch.documents:
            raise HTTPException(422, detail={"error": "no_extractable_documents",
                                             "reports": [r.to_dict() for r in batch.reports]})
        opts = OptionsIn(length=length).to_options()  # type: ignore[arg-type]

        def work() -> dict[str, Any]:
            out = service.summarize_collection(batch.documents, method, opts)
            return {"overall": to_out(out["overall"]), "documents": [{"name": n, **to_out(r)} for n, r in out["documents"]],
                    "reports": [r.to_dict() for r in batch.reports], "duplicates": batch.duplicates,
                    "skipped": batch.skipped}

        return {"job_id": jobs.submit(key, work), "status": "queued"}

    @app.get("/v1/jobs/{job_id}", response_model=JobOut)
    def job_status(job_id: str, key: str = Depends(auth)):
        j = jobs.get(job_id, key)
        if j is None:
            raise HTTPException(404, "Job not found.")
        return j

    @app.delete("/v1/jobs/{job_id}", status_code=204)
    def delete_job(job_id: str, key: str = Depends(auth)):
        if not jobs.delete(job_id, key):
            raise HTTPException(404, "Job not found.")

    @app.post("/v1/evaluate")
    def evaluate(body: EvaluateRequest, _: str = Depends(auth)):
        from textSummarizer.evaluation.metrics import evaluate_summary
        rep = evaluate_summary(body.summary, reference=body.reference, source=body.source,
                               metrics=set(body.metrics) if body.metrics else None)
        return rep.to_dict()

    return app


def _ensure(path) -> bool:
    try:
        path.mkdir(parents=True, exist_ok=True)
        return True
    except OSError:
        return False

