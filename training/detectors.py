from __future__ import annotations

import json
import math
import re
from collections import Counter

import numpy as np
import pandas as pd


ID_COLUMNS = {
    "timestamp", "window_start", "service", "component", "case_id", "dataset_source", "sources",
    "log_ids", "cmdb_ids", "cmdb_ids_x", "cmdb_ids_y", "instance_ids", "request_ids",
    "tenant_ids", "user_ids", "trace_ids", "span_ids", "template_frequencies",
}


def numeric_features(frame: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    columns = columns or [c for c in frame.columns if c not in ID_COLUMNS]
    out = frame.reindex(columns=columns).select_dtypes(include=["number"]).copy()
    out = out.replace([np.inf, -np.inf], np.nan)
    return out


def statistical_scores(frame: pd.DataFrame, history: int = 30, min_history: int = 8) -> tuple[np.ndarray, list[dict]]:
    """Past-only rolling median/MAD score. Current observations never enter baseline."""
    data = frame.copy()
    time_col = "timestamp" if "timestamp" in data else "window_start"
    data[time_col] = pd.to_datetime(data[time_col], utc=True, errors="coerce")
    data = data.sort_values(["service", time_col], kind="stable")
    numeric = numeric_features(data)
    direct = {"log_volume", "error_count", "warning_count", "info_count", "error_rate", "timeout_count", "restart_count",
              "latency_mean_ms", "latency_median_ms", "latency_max_ms", "latency_p95_ms", "cpu_mean_pct", "mem_mean_pct",
              "trace_latency_mean_ms", "trace_latency_p95_ms", "trace_error_count"}
    eligible = [c for c in numeric if c in direct]
    for family in ("cpu", "memory", "network", "istio_tcp", "request_duration"):
        eligible.extend(c for c in numeric if family in c.lower() and c.lower().endswith(("_mean", "_p95", "_max")))
    eligible = list(dict.fromkeys(c for c in eligible if data[c].notna().sum() >= min_history))[:12]
    scores = np.zeros(len(data), dtype=float)
    evidence: list[dict] = [{} for _ in range(len(data))]
    for _, ids in data.groupby("service", dropna=False, sort=False).groups.items():
        group_ids = list(ids)
        for pos, idx in enumerate(group_ids):
            past_ids = group_ids[max(0, pos - history):pos]
            if len(past_ids) < min_history:
                continue
            deviations = []
            drivers = {}
            for col in eligible:
                vals = pd.to_numeric(data.loc[past_ids, col], errors="coerce").dropna()
                current = pd.to_numeric(pd.Series([data.loc[idx, col]]), errors="coerce").iloc[0]
                if len(vals) < min_history or pd.isna(current):
                    continue
                median = float(vals.median())
                mad = float((vals - median).abs().median())
                scale = 1.4826 * mad
                if scale <= 1e-12:
                    scale = max(abs(median) * 1e-6, 1e-9)
                robust_z = (float(current) - median) / scale
                if abs(robust_z) >= 3.5:
                    deviations.append(min(abs(robust_z) / 10.0, 1.0))
                    drivers[col] = {"baseline_median": median, "observed": float(current), "robust_z": round(robust_z, 3)}
            scores[data.index.get_loc(idx)] = max(deviations, default=0.0)
            evidence[data.index.get_loc(idx)] = drivers
    # Restore original frame order for labels and row evidence alignment.
    aligned = pd.Series(scores, index=data.index).reindex(frame.index).fillna(0).to_numpy()
    ev_map = {idx: e for idx, e in zip(data.index, evidence)}
    return aligned, [ev_map.get(idx, {}) for idx in frame.index]


def template_scores(frame: pd.DataFrame, history: int = 30, min_history: int = 8) -> tuple[np.ndarray, list[dict]]:
    """Detect unseen templates and error-template bursts using prior windows only."""
    if "template_frequencies" not in frame:
        return np.zeros(len(frame)), [{} for _ in range(len(frame))]
    ordered = frame.copy()
    tcol = "timestamp" if "timestamp" in ordered else "window_start"
    ordered[tcol] = pd.to_datetime(ordered[tcol], utc=True, errors="coerce")
    ordered["_source_index"] = frame.index
    ordered = ordered.sort_values(["service", tcol], kind="stable")
    scores, evidence = {}, {}
    by_service: dict[str, list[dict]] = {}
    for row in ordered.to_dict("records"):
        svc = str(row.get("service", "unknown"))
        try:
            freqs = json.loads(row.get("template_frequencies") or "{}")
        except (TypeError, ValueError):
            freqs = {}
        prior = by_service.setdefault(svc, [])
        known = set().union(*(set(x) for x in prior[-history:])) if len(prior) >= min_history else set()
        unseen = set(freqs) - known if len(prior) >= min_history else set()
        burst_templates = {}
        if len(prior) >= min_history:
            past_counts = Counter()
            for p in prior[-history:]:
                past_counts.update(p)
            for template, count in freqs.items():
                baseline = past_counts[template] / max(1, min(history, len(prior)))
                if count >= max(3, baseline * 4) and count > baseline:
                    burst_templates[template] = {"baseline_per_window": baseline, "observed": count}
        score = min(1.0, (len(unseen) > 0) * 0.55 + (bool(burst_templates)) * 0.45)
        idx = row["_source_index"]
        scores[idx] = score
        evidence[idx] = {"unseen_templates": sorted(unseen)[:10], "error_template_bursts": burst_templates}
        prior.append(freqs)
    return np.array([scores.get(idx, 0.0) for idx in frame.index]), [evidence.get(idx, {}) for idx in frame.index]


def consolidate(frame: pd.DataFrame, stat_scores: np.ndarray, if_scores: np.ndarray,
                tpl_scores: np.ndarray, stat_evidence: list[dict], tpl_evidence: list[dict],
                thresholds: dict | None = None) -> list[dict]:
    thresholds = thresholds or {"stat": 0.35, "isolation_forest": 0.5, "template": 0.5, "combined": 0.4}
    findings = []
    for i, row in enumerate(frame.to_dict("records")):
        votes = {"statistical": float(stat_scores[i]) >= thresholds["stat"],
                 "isolation_forest": float(if_scores[i]) >= thresholds["isolation_forest"],
                 "template": float(tpl_scores[i]) >= thresholds["template"]}
        # Each detector contributes one vote after its own validation threshold.
        score = sum(votes.values()) / 3
        if score < thresholds["combined"]:
            continue
        time = row.get("timestamp", row.get("window_start"))
        error_count = float(row.get("error_count") or 0)
        sev = "HIGH" if score >= .67 or error_count >= 5 else "MEDIUM" if score >= .34 else "LOW"
        cat = "ERROR_SPIKE" if error_count else "TEMPLATE_BURST" if tpl_scores[i] >= thresholds["template"] else "METRIC_DEVIATION"
        drivers = stat_evidence[i]
        findings.append({"anomaly_id": f"AN-{i:06d}-{pd.Timestamp(time).strftime('%Y%m%d%H%M')}", "_row_index": i,
                         "service": row.get("service"), "component": row.get("component"), "entity_ids": row.get("instance_ids", row.get("cmdb_ids_x", row.get("cmdb_ids"))),
                         "window_start": str(time), "category": cat, "severity": sev, "anomaly_score": round(score, 4),
                         "detectors": {"statistical": {"score": float(stat_scores[i]), "alert": votes["statistical"], "baseline_vs_observed": drivers},
                                       "isolation_forest": {"score": float(if_scores[i]), "alert": votes["isolation_forest"]},
                                       "template": {"score": float(tpl_scores[i]), "alert": votes["template"], "evidence": tpl_evidence[i]}},
                         "contributing_features": list(drivers)[:10] + (["template_frequencies"] if votes["template"] else []), "supporting_log_ids": row.get("log_ids"), "trace_ids": row.get("trace_ids"),
                         "explanation": f"{sum(votes.values())}/3 detectors exceeded their validation thresholds; {cat.lower().replace('_',' ')} evidence is attached."})
    return findings
