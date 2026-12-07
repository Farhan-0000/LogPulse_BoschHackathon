"""Read-only API for the persisted Phase 3–6 anomaly pipeline artifacts."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, Query

from src.config import ROOT_DIR

router = APIRouter(prefix="/api/pipeline", tags=["anomaly-pipeline"])
FEATURES = ROOT_DIR / "data" / "processed" / "features"
SPLITS = ROOT_DIR / "data" / "processed" / "splits"
ARTIFACTS = ROOT_DIR / "models" / "anomaly"
RESULTS = ROOT_DIR / "data" / "processed" / "training"

METRIC_CANDIDATES = [
    ("log_volume", "Log volume", "records/min"), ("info_count", "INFO logs", "records/min"),
    ("warning_count", "WARNING logs", "records/min"), ("error_count", "ERROR logs", "records/min"),
    ("http_4xx_count", "HTTP 4xx", "requests/min"), ("http_5xx_count", "HTTP 5xx", "requests/min"),
    ("error_rate", "Error rate", "ratio"), ("timeout_count", "Timeouts", "events/min"),
    ("restart_count", "Restarts", "events/min"), ("latency_mean_ms", "Mean latency", "ms"),
    ("latency_p95_ms", "P95 latency", "ms"), ("trace_count", "Trace count", "traces/min"),
    ("trace_error_count", "Trace errors", "traces/min"), ("trace_latency_p95_ms", "Trace P95 duration", "ms"),
    ("container_cpu_load_average_10s_mean", "CPU load average", "load"),
    ("container_memory_usage_bytes_mean", "Memory usage", "bytes"),
]


def _json_value(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if pd.isna(value):
        return None
    return value


def _feature_path(dataset: str, scenario: str) -> Path:
    if dataset not in {"aiopsarena", "openstack"}:
        raise HTTPException(400, "dataset must be aiopsarena or openstack")
    if not scenario.replace("_", "").isalnum():
        raise HTTPException(400, "invalid scenario")
    if dataset == "aiopsarena":
        return FEATURES / dataset / f"{scenario}_features.parquet"
    if scenario == "openstack":
        return FEATURES / dataset / "openstack_features.parquet"
    return FEATURES / dataset / f"{scenario}_features.parquet"


def _catalog() -> list[dict]:
    items = []
    for dataset in ("aiopsarena", "openstack"):
        paths = sorted((FEATURES / dataset).glob("*_features.parquet")) if (FEATURES / dataset).exists() else []
        for path in paths:
            scenario = path.name.removesuffix("_features.parquet")
            frame = pd.read_parquet(path)
            time_col = "timestamp" if "timestamp" in frame else "window_start"
            metrics = [name for name, _, _ in METRIC_CANDIDATES if name in frame and frame[name].notna().any()]
            items.append({"dataset": dataset, "scenario": scenario, "records": len(frame),
                          "services": int(frame["service"].nunique()) if "service" in frame else 0,
                          "entities": int(frame.get("cmdb_ids_x", frame.get("instance_ids", pd.Series(dtype=object))).dropna().nunique()),
                          "start": _json_value(frame[time_col].min()), "end": _json_value(frame[time_col].max()),
                          "features": metrics, "columns": list(frame.columns),
                          "missingness": {m: float(frame[m].isna().mean()) for m in metrics}})
    return items


def _models() -> list[dict]:
    items = []
    for path in ARTIFACTS.glob("**/run_*"):
        meta_path = path / "metadata.json"
        if not meta_path.exists():
            continue
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        items.append({"dataset": meta.get("dataset"), "scenario": meta.get("scenario"),
                      "run_id": path.name, "trained_at": meta.get("trained_at"),
                      "status": "saved" if (path / "isolation_forest.joblib").exists() and (path / "preprocessor.joblib").exists() else "incomplete",
                      "rows": meta.get("rows"), "features": len(meta.get("feature_columns", [])),
                      "feature_columns": meta.get("feature_columns", []), "configuration": meta.get("configuration", {}),
                      "threshold": meta.get("threshold"), "threshold_source": meta.get("threshold_source"),
                      "training_seconds": meta.get("training_seconds"),
                      "artifact_path": str(path.relative_to(ROOT_DIR))})
    return sorted(items, key=lambda m: m.get("trained_at") or "", reverse=True)


def _training_active() -> bool:
    marker = ARTIFACTS / ".training.lock"
    if not marker.exists():
        return False
    try:
        os.kill(int(json.loads(marker.read_text(encoding="utf-8"))["pid"]), 0)
        return True
    except ProcessLookupError:
        return False
    except (OSError, ValueError, KeyError, TypeError):
        return True


@router.get("/overview")
def pipeline_overview() -> dict:
    catalog = _catalog()
    findings_path = RESULTS / "findings_latest.json"
    report_path = RESULTS / "evaluation_report.json"
    findings = json.loads(findings_path.read_text(encoding="utf-8")) if findings_path.exists() else {"findings": [], "counts": {}}
    report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else None
    models = _models()
    severity = findings.get("counts", {})
    return {"datasets": catalog, "findings": {"total": severity.get("total", len(findings.get("findings", []))),
            "high": severity.get("high", 0), "medium": severity.get("medium", 0), "low": severity.get("low", 0),
            "affected_services": len({f.get("service") for f in findings.get("findings", []) if f.get("service")}),
            "affected_entities": len({str(entity) for f in findings.get("findings", []) for entity in (f.get("entity_ids") or [])}),
            "generated_at": findings.get("generated_at")},
            "models": models, "training": {"trained": any(m["status"] == "saved" for m in models),
            "active": _training_active(), "last_completed": models[0]["trained_at"] if models else None}, "evaluation": report,
            "feature_dictionary": str((FEATURES / "feature_dictionary.json").relative_to(ROOT_DIR)) if (FEATURES / "feature_dictionary.json").exists() else None}


@router.get("/timeseries")
def pipeline_timeseries(dataset: str = Query(...), scenario: str = Query(...), service: str | None = None,
                        limit: int = Query(1000, ge=1, le=5000)) -> dict:
    path = _feature_path(dataset, scenario)
    if not path.exists():
        raise HTTPException(404, f"No processed features found for {dataset}/{scenario}")
    frame = pd.read_parquet(path)
    time_col = "timestamp" if "timestamp" in frame else "window_start"
    available_services = sorted(frame["service"].dropna().astype(str).unique().tolist()) if "service" in frame else []
    if service and "service" in frame:
        frame = frame[frame["service"].astype(str) == service]
    frame = frame.sort_values(time_col)
    finding_path = RESULTS / "findings_latest.json"
    saved_findings = json.loads(finding_path.read_text(encoding="utf-8")).get("findings", []) if finding_path.exists() else []
    scoped_findings = [f for f in saved_findings if f.get("dataset") == dataset and f.get("scenario") == scenario
                       and (not service or f.get("service") == service)]
    alert_starts = [pd.Timestamp(f["window_start"]) for f in scoped_findings if f.get("window_start")]
    metric_list = [{"key": key, "label": label, "unit": unit} for key, label, unit in METRIC_CANDIDATES
                   if key in frame.columns and frame[key].notna().any()]
    values = []
    history_by_metric = {m["key"]: {idx: group[m["key"]].shift(1).rolling(10, min_periods=3).median()
                         for idx, group in frame.groupby("service", sort=False)} for m in metric_list} if "service" in frame else {}
    for _, row in frame.tail(limit).iterrows():
        current_time = pd.Timestamp(row[time_col])
        obj = {"timestamp": _json_value(row[time_col]), "service": _json_value(row.get("service")),
               "anomalous": any(abs((current_time - t).total_seconds()) < 60 for t in alert_starts)}
        for metric in metric_list:
            obj[metric["key"]] = _json_value(row.get(metric["key"]))
            prior = history_by_metric.get(metric["key"], {}).get(row.get("service"))
            baseline = prior.loc[row.name] if prior is not None and row.name in prior.index else None
            obj[f"baseline_{metric['key']}"] = _json_value(baseline)
        values.append(obj)
    return {"dataset": dataset, "scenario": scenario, "service": service, "services": available_services,
            "metrics": metric_list, "records": values}


@router.get("/findings/{anomaly_id}")
def pipeline_finding_detail(anomaly_id: str) -> dict:
    path = RESULTS / "findings_latest.json"
    if not path.exists():
        raise HTTPException(404, "No saved anomaly findings")
    report = json.loads(path.read_text(encoding="utf-8"))
    finding = next((f for f in report.get("findings", []) if f.get("anomaly_id") == anomaly_id), None)
    if finding is None:
        raise HTTPException(404, "Finding not found")
    return finding


@router.get("/training-status")
def pipeline_training_status() -> dict:
    models = _models()
    return {"active": _training_active(), "trained": any(m["status"] == "saved" for m in models),
            "last_completed": models[0] if models else None,
            "logs": [{"run_id": m["run_id"], "scenario": m["scenario"], "trained_at": m["trained_at"],
                      "rows": m["rows"], "features": m["features"], "training_seconds": m["training_seconds"],
                      "configuration": m["configuration"], "artifact_path": m["artifact_path"]} for m in models]}
