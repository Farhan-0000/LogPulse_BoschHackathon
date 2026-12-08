"""Tool-using Natural-Language AI Advisor query route."""

from __future__ import annotations

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field

from backend.api.context import AppContext
from backend.schemas import (
    AdvisorQueryRequest,
    AdvisorQueryResponse,
    CrewInvestigationRequest,
    CrewInvestigationResponse,
)

router = APIRouter()


class AdvisorQueryBody(BaseModel):
    """JSON body accepted by `POST /api/cases/{case_id}/advisor/query`."""

    question: str = Field(min_length=1, max_length=2000)
    window_index: int | None = Field(default=None, ge=0)
    service: str | None = None


def _ctx(request: Request) -> AppContext:
    return request.app.state.ctx


@router.post("/cases/{case_id}/advisor/query", response_model=AdvisorQueryResponse)
def query_advisor(case_id: str, body: AdvisorQueryBody, request: Request) -> AdvisorQueryResponse:
    ctx = _ctx(request)
    resolved_id = ctx.require_case(case_id).case_id
    cfg = ctx.get_runtime_config()

    req = AdvisorQueryRequest(
        case_id=resolved_id,
        window_index=body.window_index,
        question=body.question,
        service=body.service,
    )
    return ctx.orchestrator.answer_advisor_query(
        request=req,
        air_gap_mode=cfg["air_gap_mode"],
        ollama_model=cfg["ollama_model"],
        ollama_timeout_seconds=cfg["ollama_timeout_seconds"],
    )


@router.post("/cases/{case_id}/investigate", response_model=CrewInvestigationResponse)
def investigate_case_with_crew(
    case_id: str,
    body: CrewInvestigationRequest,
    request: Request,
) -> CrewInvestigationResponse:
    """Run the 5-Agent two-step LLM Crew + deterministic SafetyValidator on an incident window."""
    ctx = _ctx(request)
    resolved_id = ctx.require_case(case_id).case_id
    cfg = ctx.get_runtime_config()

    effective_model = (
        body.ollama_model.strip()
        if body.ollama_model and body.ollama_model.strip()
        else str(cfg["ollama_model"])
    )
    return ctx.crew_runner.investigate(
        case_id=resolved_id,
        request=body,
        air_gap_mode=bool(cfg["air_gap_mode"]),
        ollama_model=effective_model,
        ollama_timeout_seconds=float(ctx.settings.ollama_agent_timeout_seconds),
        safety_confidence_clamp=float(cfg["safety_confidence_clamp"]),
        restart_cooldown_minutes=int(cfg["restart_cooldown_minutes"]),
    )
