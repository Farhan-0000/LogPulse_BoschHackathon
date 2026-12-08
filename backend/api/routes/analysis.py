"""Stateless playback snapshot and time-series analysis routes."""

from __future__ import annotations

import math

import pandas as pd
from fastapi import APIRouter, Query, Request

from backend.api.context import APIError, AppContext
from backend.schemas import (
    IncidentSnapshot,
    RiskTimelineResponse,
    TimeSeriesPoint,
    TimeSeriesResponse,
)

router = APIRouter()

CANDIDATE_METRICS = [
    "error_rate",
    "p95_latency_ms",
    "cpu_mean_pct",
    "mem_mean_pct",
    "log_volume",
    "warn_rate",
    "template_entropy",
    "anomaly_score",
]


def _ctx(request: Request) -> AppContext:
    return request.app.state.ctx


def _clean_float(val: object) -> float | None:
    if val is None or pd.isna(val):
        return None
    f = float(val)
    return None if math.isnan(f) else round(f, 4)


@router.get("/cases/{case_id}/snapshot", response_model=IncidentSnapshot)
def get_case_snapshot(
    case_id: str,
    request: Request,
    window: int = Query(default=0, ge=0, description="0-based 1-minute playback window index"),
) -> IncidentSnapshot:
    ctx = _ctx(request)
    resolved_id = ctx.require_case(case_id).case_id
    cfg = ctx.get_runtime_config()
    return ctx.orchestrator.run_window(
        case_id=resolved_id,
        window_index=window,
        air_gap_mode=cfg["air_gap_mode"],
        safety_confidence_clamp=cfg["safety_confidence_clamp"],
        restart_cooldown_minutes=cfg["restart_cooldown_minutes"],
    )


@router.get("/cases/{case_id}/timeseries", response_model=TimeSeriesResponse)
def get_case_timeseries(
    case_id: str,
    request: Request,
    service: str | None = Query(default=None, description="Optional service filter"),
    metric: str | None = Query(default=None, description="Metric name (e.g., error_rate, p95_latency_ms, cpu_mean_pct, mem_mean_pct, log_volume, anomaly_score)"),
    limit: int = Query(default=500, ge=1, le=5000),
) -> TimeSeriesResponse:
    ctx = _ctx(request)
    resolved_id = ctx.require_case(case_id).case_id
    entry = ctx.orchestrator.get_case_entry(resolved_id)

    df = entry.windows_df.copy()
    if df.empty:
        return TimeSeriesResponse(case_id=resolved_id, metric=metric or "error_rate")

    # Attach precomputed causal Agent 2 anomaly scores & flags
    if entry.findings_df is not None:
        df = df.merge(
            entry.findings_df[["window_index", "service", "anomaly_score", "is_anomalous"]],
            on=["window_index", "service"],
            how="left",
        )
        df["anomaly_score"] = df["anomaly_score"].fillna(0.0).astype(float)
        df["is_anomalous"] = df["is_anomalous"].fillna(0).astype(bool)
    else:
        anom_map = {
            (f.window_index, f.service): (float(f.anomaly_score), bool(f.is_anomalous))
            for f in entry.all_findings
        }
        df["anomaly_score"] = [
            anom_map.get((int(w), str(s)), (0.0, False))[0]
            for w, s in zip(df["window_index"], df["service"])
        ]
        df["is_anomalous"] = [
            anom_map.get((int(w), str(s)), (0.0, False))[1]
            for w, s in zip(df["window_index"], df["service"])
        ]

    all_services = sorted(df["service"].dropna().astype(str).unique().tolist())
    available_metrics = [
        m for m in CANDIDATE_METRICS if m in df.columns and pd.to_numeric(df[m], errors="coerce").notna().any()
    ]
    chosen_metric = metric or ("error_rate" if "error_rate" in available_metrics else (available_metrics[0] if available_metrics else "error_rate"))
    if chosen_metric not in available_metrics:
        raise APIError(
            status_code=400,
            code="UNAVAILABLE_METRIC",
            message=f"Metric '{chosen_metric}' is not available for case '{case_id}'.",
            detail={"available_metrics": available_metrics},
        )

    if service:
        if service not in all_services:
            raise APIError(
                status_code=404,
                code="SERVICE_NOT_FOUND",
                message=f"Service '{service}' not found in case '{case_id}'.",
                detail={"available_services": all_services},
            )
        df = df[df["service"] == service].copy()

    df = df.sort_values(["service", "window_index"]).reset_index(drop=True)
    df["obs_val"] = pd.to_numeric(df[chosen_metric], errors="coerce")

    # Strictly past-only rolling baseline median (window=10, min_periods=3) per service
    df["base_val"] = (
        df.groupby("service", sort=False)["obs_val"]
        .transform(lambda s: s.shift(1).rolling(window=10, min_periods=3).median())
    )

    df = df.sort_values(["window_index", "service"]).reset_index(drop=True)
    if len(df) > limit:
        # Even stride downsampling preserves full incident arc within limit
        stride = max(1, len(df) // limit)
        df = df.iloc[::stride].head(limit)

    points = [
        TimeSeriesPoint(
            window_index=int(r.window_index),
            timestamp=pd.Timestamp(r.window_start).to_pydatetime(),
            service=str(r.service),
            observed=_clean_float(r.obs_val),
            baseline=_clean_float(r.base_val),
            is_anomalous=bool(r.is_anomalous),
            heartbeat_missing=bool(r.heartbeat_missing),
        )
        for r in df.itertuples(index=False)
    ]

    return TimeSeriesResponse(
        case_id=case_id,
        metric=chosen_metric,
        services=all_services,
        available_metrics=available_metrics,
        points=points,
    )


@router.get("/cases/{case_id}/risk-timeline", response_model=RiskTimelineResponse)
def get_case_risk_timeline(
    case_id: str,
    request: Request,
    service: str | None = Query(default=None, description="Optional service filter"),
    limit: int = Query(default=500, ge=1, le=5000),
) -> RiskTimelineResponse:
    ctx = _ctx(request)
    resolved_id = ctx.require_case(case_id).case_id
    return ctx.orchestrator.compute_risk_timeline(case_id=resolved_id, service=service, limit=limit)
