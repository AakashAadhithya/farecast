"""FastAPI application factory.

Run locally:   uvicorn farecast_api.main:app --reload --port 8000   (from backend/)
API docs:      http://localhost:8000/docs  (generated from the schemas)
"""

from __future__ import annotations

import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from farecast_api import __version__
from farecast_api.errors import APIError
from farecast_api.logging_config import configure_logging
from farecast_api.metrics import (
    BUILD_INFO,
    HTTP_LATENCY,
    HTTP_REQUESTS,
    StatusCollector,
    register_status_collector,
)
from farecast_api.routers import estimates, operations
from farecast_api.services.model_client import ModelClient
from farecast_api.services.pipeline_status import PipelineStatus
from farecast_api.services.registry_client import RegistryClient
from farecast_api.services.store import Store
from farecast_api.services.zones import ZoneService
from farecast_api.settings import Settings, get_settings

logger = configure_logging()


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build the app with its services. Tests pass custom settings or replace services."""
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        logger.info(
            "FareCast backend %s starting; model server at %s",
            __version__,
            settings.model_server_url,
        )
        yield
        logger.info("FareCast backend stopping")

    app = FastAPI(
        title="FareCast API",
        version=__version__,
        description="Estimate NYC taxi fares and trip times; operate the FareCast ML pipeline.",
        lifespan=lifespan,
    )
    app.state.settings = settings
    app.state.store = Store(settings.database_path)
    app.state.zones = ZoneService(settings.zones_csv)
    app.state.model_client = ModelClient(settings.model_server_url, settings.model_timeout_s)
    app.state.registry = RegistryClient(
        settings.mlflow_url, settings.model_name, settings.champion_alias, settings.previous_alias
    )
    app.state.pipeline = PipelineStatus(settings.project_dir)
    register_status_collector(
        StatusCollector(app.state.pipeline, app.state.store, settings.live_mae_window)
    )
    BUILD_INFO.info({"version": __version__, "model_name": settings.model_name})

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type", "X-API-Key", "Authorization"],
    )

    @app.middleware("http")
    async def observe_requests(request: Request, call_next):
        """Request ID, latency and status for every call (logs + Prometheus)."""
        request_id = request.headers.get("X-Request-ID", uuid.uuid4().hex[:12])
        request.state.request_id = request_id
        start = time.perf_counter()
        response = await call_next(request)
        elapsed = time.perf_counter() - start
        route = request.scope.get("route")
        endpoint = getattr(route, "path", "unmatched")
        if endpoint != "/metrics":
            HTTP_REQUESTS.labels(request.method, endpoint, str(response.status_code)).inc()
            HTTP_LATENCY.labels(endpoint).observe(elapsed)
            logger.info(
                "%s %s -> %s in %.1f ms [%s]",
                request.method,
                request.url.path,
                response.status_code,
                elapsed * 1000,
                request_id,
            )
        response.headers["X-Request-ID"] = request_id
        return response

    @app.exception_handler(APIError)
    async def api_error(request: Request, exc: APIError):
        log = logger.warning if exc.status_code < 500 else logger.error
        log("%s: %s (%s)", exc.code, exc.message, exc.detail)
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": exc.code,
                "message": exc.message,
                "detail": exc.detail,
                "request_id": getattr(request.state, "request_id", None),
            },
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        problems = [f"{'.'.join(str(p) for p in e['loc'][1:])}: {e['msg']}" for e in exc.errors()]
        return JSONResponse(
            status_code=422,
            content={
                "error": "invalid_input",
                "message": "Some inputs are not valid",
                "detail": "; ".join(problems),
                "request_id": getattr(request.state, "request_id", None),
            },
        )

    @app.exception_handler(Exception)
    async def unexpected_error(request: Request, exc: Exception):
        logger.exception("Unhandled error on %s %s", request.method, request.url.path)
        return JSONResponse(
            status_code=500,
            content={
                "error": "internal_error",
                "message": "Something went wrong on our side",
                "detail": None,
                "request_id": getattr(request.state, "request_id", None),
            },
        )

    @app.get("/metrics", include_in_schema=False)
    def metrics() -> PlainTextResponse:
        return PlainTextResponse(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.get("/", include_in_schema=False)
    def root() -> dict:
        return {"service": "FareCast API", "version": __version__, "docs": "/docs"}

    app.include_router(estimates.router)
    app.include_router(operations.router)
    return app


app = create_app()
