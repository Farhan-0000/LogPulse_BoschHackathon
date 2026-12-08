"""Read-only unified benchmark evaluation report route."""

from __future__ import annotations

from fastapi import APIRouter, Request

from backend.api.context import APIError, AppContext
from backend.schemas import UnifiedEvalReport

router = APIRouter()


def _ctx(request: Request) -> AppContext:
    return request.app.state.ctx


@router.get("/evaluation", response_model=UnifiedEvalReport)
def get_evaluation(request: Request) -> UnifiedEvalReport:
    ctx = _ctx(request)
    eval_path = ctx.processed_dir / "eval_unified.json"
    if not eval_path.exists():
        raise APIError(
            status_code=404,
            code="EVAL_REPORT_NOT_FOUND",
            message="Unified evaluation report has not been generated yet.",
            detail="Run: python -m backend.ml.splits && python -m backend.ml.train && python -m backend.ml.evaluate",
        )
    return UnifiedEvalReport.model_validate_json(eval_path.read_text(encoding="utf-8"))
