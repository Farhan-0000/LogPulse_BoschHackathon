"""System health, telemetry, and runtime config routes."""

from __future__ import annotations

from fastapi import APIRouter, Request

from backend.api.context import AppContext
from backend.schemas import HealthResponse, RuntimeConfigPatch, SystemTelemetry

router = APIRouter()


def _ctx(request: Request) -> AppContext:
    return request.app.state.ctx


@router.get("/health", response_model=HealthResponse)
def get_health(request: Request) -> HealthResponse:
    ctx = _ctx(request)
    cfg = ctx.get_runtime_config()
    return HealthResponse(
        status="ok",
        orchestrator=ctx.orchestrator_mode,
        air_gap_mode=cfg["air_gap_mode"],
        ollama_reachable=ctx.check_ollama_fast(),
        ollama_model=cfg["ollama_model"],
        sha256_verified=ctx.sha256_verified,
        cases_loaded=len(ctx.list_cases("all")),
    )


@router.get("/system/telemetry", response_model=SystemTelemetry)
def get_system_telemetry(request: Request) -> SystemTelemetry:
    return _ctx(request).get_telemetry()


@router.patch("/system/config", response_model=SystemTelemetry)
def patch_system_config(patch: RuntimeConfigPatch, request: Request) -> SystemTelemetry:
    return _ctx(request).patch_config(patch)
