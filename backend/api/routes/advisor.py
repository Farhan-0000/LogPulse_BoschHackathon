"""Tool-using Natural-Language AI Advisor query route."""

from __future__ import annotations

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field

from backend.api.context import AppContext
from backend.schemas import AdvisorQueryRequest, AdvisorQueryResponse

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
