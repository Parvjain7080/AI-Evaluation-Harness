import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response

from backend import metrics
from backend.api import datasets, regression, runs
from backend.config import get_settings
from backend.exceptions import AppError
from backend.services.run_service import mark_interrupted_runs
from database.db import SessionLocal, init_db

logging.basicConfig(
    level=get_settings().log_level,
    format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
)
log = logging.getLogger("evalharness")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    stale = mark_interrupted_runs(SessionLocal)
    if stale:
        log.warning("closed %s run(s) left over from the last shutdown", stale)
    log.info("database ready")
    yield


app = FastAPI(
    title="AI Evaluation Harness",
    description="Automated testing for LLM and RAG applications using golden datasets.",
    version="0.5.0",
    lifespan=lifespan,
)
app.include_router(datasets.router)
app.include_router(runs.router)
app.include_router(regression.router)


@app.exception_handler(AppError)
async def handle_app_error(_request: Request, exc: AppError):
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.message, "errors": exc.details})


@app.middleware("http")
async def log_and_measure(request: Request, call_next):
    started = time.perf_counter()
    status_code = 500
    try:
        response = await call_next(request)
        status_code = response.status_code
        return response
    finally:
        elapsed = time.perf_counter() - started
        route = request.scope.get("route")
        template = getattr(route, "path", None) or "unmatched"     # "/runs/{run_id}", never the real id
        if template != "/metrics":
            metrics.record_http(request.method, template, status_code, elapsed)
        log.info("%s %s -> %s (%.0f ms)", request.method, request.url.path, status_code, elapsed * 1000)


@app.get("/health", tags=["system"])
def health():
    return {"status": "ok"}


@app.get("/metrics", tags=["system"], include_in_schema=False)
def prometheus_metrics():
    body, content_type = metrics.render()
    return Response(body, media_type=content_type)
