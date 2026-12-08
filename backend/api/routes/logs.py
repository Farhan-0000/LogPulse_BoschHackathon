"""Indexed SQLite log search and exact cited log_id lookup routes."""

from __future__ import annotations

from collections import Counter
from datetime import datetime

import pandas as pd
from fastapi import APIRouter, Query, Request

from backend.api.context import AppContext
from backend.schemas import LogSearchResponse, TopTemplateCount

router = APIRouter()


def _ctx(request: Request) -> AppContext:
    return request.app.state.ctx


@router.get("/cases/{case_id}/logs", response_model=LogSearchResponse)
def search_case_logs(
    case_id: str,
    request: Request,
    window: int | None = Query(default=None, ge=0, description="Optional 1-minute window index filter"),
    service: str | None = Query(default=None),
    severity: str | None = Query(default=None),
    template_id: str | None = Query(default=None),
    q: str | None = Query(default=None, description="Keyword search across message, template, and error code"),
    log_ids: str | None = Query(default=None, description="Optional comma-separated exact log_ids for citation lookup"),
    limit: int = Query(default=100, ge=1, le=500),
) -> LogSearchResponse:
    ctx = _ctx(request)
    case_id = ctx.require_case(case_id).case_id

    # Exact citation chip lookup takes priority when `log_ids` is provided
    if log_ids:
        requested_ids = [item.strip() for item in log_ids.split(",") if item.strip()]
        exact_events = ctx.store.get_logs_by_ids(case_id, requested_ids)[:limit]
        counts = Counter((ev.template_id, ev.template_text) for ev in exact_events)
        top_tpls = [
            TopTemplateCount(template_id=tid, template_text=ttext, count=cnt)
            for (tid, ttext), cnt in counts.most_common(8)
        ]
        return LogSearchResponse(
            case_id=case_id,
            total=len(exact_events),
            items=exact_events,
            top_templates=top_tpls,
        )

    w_start: datetime | None = None
    w_end: datetime | None = None
    if window is not None:
        entry = ctx.orchestrator.get_case_entry(case_id)
        match_w = entry.windows_df[entry.windows_df["window_index"] == window]
        if not match_w.empty:
            w_start = pd.Timestamp(match_w["window_start"].iloc[0]).to_pydatetime()
            w_end = pd.Timestamp(match_w["window_end"].iloc[0]).to_pydatetime()

    total, items = ctx.store.search_logs(
        case_id=case_id,
        service=service,
        severity=severity,
        template_id=template_id,
        q=q,
        window_start=w_start,
        window_end=w_end,
        limit=limit,
    )
    raw_top = ctx.store.get_top_templates(
        case_id=case_id,
        service=service,
        severity=severity,
        template_id=template_id,
        q=q,
        window_start=w_start,
        window_end=w_end,
        limit=8,
    )
    return LogSearchResponse(
        case_id=case_id,
        total=total,
        items=items,
        top_templates=[TopTemplateCount(**row) for row in raw_top],
    )
