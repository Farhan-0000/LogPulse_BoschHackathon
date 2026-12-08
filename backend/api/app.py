"""FastAPI application factory with lifespan initialization, CORS, error handlers, and optional SPA mount."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from backend.api.context import APIError, AppContext
from backend.api.routes import advisor, analysis, cases, evaluation, logs, system
from backend.config import Settings, get_settings

logger = logging.getLogger(__name__)


def create_app(
    settings: Settings | None = None,
    db_path: Path | None = None,
    processed_dir: Path | None = None,
    models_dir: Path | None = None,
) -> FastAPI:
    """Create and configure the stateless LogPulse FastAPI application."""
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        application.state.ctx = AppContext(
            settings=cfg,
            db_path=db_path,
            processed_dir=processed_dir,
            models_dir=models_dir,
        )
        logger.info(
            "LogPulse API ready (orchestrator=%s, cases=%d, sha256_verified=%s)",
            application.state.ctx.orchestrator_mode,
            len(application.state.ctx.list_cases("all")),
            application.state.ctx.sha256_verified,
        )
        yield

    application = FastAPI(
        title="LogPulse: Predictive Incident Intelligence API",
        version="2.0.0",
        description="Stateless multi-agent predictive log analytics, causal RCA, TreeSHAP failure prediction, and safety-gated AI advisor API.",
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:3000",
            "http://127.0.0.1:3000",
            "http://localhost:8000",
            "http://127.0.0.1:8000",
        ],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Consistent JSON error envelope: {code, message, detail}
    @application.exception_handler(APIError)
    async def handle_api_error(_request: Request, exc: APIError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"code": exc.code, "message": exc.message, "detail": exc.detail},
        )

    @application.exception_handler(HTTPException)
    async def handle_http_exception(_request: Request, exc: HTTPException) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "code": f"HTTP_{exc.status_code}",
                "message": str(exc.detail),
                "detail": exc.detail,
            },
        )

    @application.exception_handler(RequestValidationError)
    async def handle_validation_error(_request: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={
                "code": "VALIDATION_ERROR",
                "message": "Invalid request payload or query parameter.",
                "detail": exc.errors(),
            },
        )

    @application.exception_handler(Exception)
    async def handle_unexpected_error(_request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled API exception: %s", exc)
        return JSONResponse(
            status_code=500,
            content={
                "code": "INTERNAL_ERROR",
                "message": "An unexpected internal server error occurred.",
                "detail": str(exc),
            },
        )

    # Register modular /api/* routers
    application.include_router(system.router, prefix="/api", tags=["system"])
    application.include_router(cases.router, prefix="/api", tags=["cases"])
    application.include_router(analysis.router, prefix="/api", tags=["analysis"])
    application.include_router(logs.router, prefix="/api", tags=["logs"])
    application.include_router(advisor.router, prefix="/api", tags=["advisor"])
    application.include_router(evaluation.router, prefix="/api", tags=["evaluation"])

    # Serve compiled React SPA from frontend/dist when present (Phase 5)
    frontend_dist = cfg.project_root / "frontend" / "dist"
    if frontend_dist.exists() and frontend_dist.is_dir():
        application.mount("/", StaticFiles(directory=str(frontend_dist), html=True), name="frontend")

    return application


# Default ASGI app instance for `uvicorn backend.api.app:app --port 8000` (zero import-time side effects)
app = create_app()
