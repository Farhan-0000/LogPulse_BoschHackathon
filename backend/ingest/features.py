"""Dense (service, 1m) feature grid, entity-session builder, streaming LogHub/Hadoop builders, and AIOpsArena multimodal extractor.

Strictly zero label leakage: NEVER reads groundtruth.json, anomaly_labels.txt, anomaly_label.csv,
abnormal_label.txt, or BGL's leading alert column.
Never fabricates missing CPU/memory/latency defaults (leaves unobserved metrics as NaN/None).
"""

from __future__ import annotations

import json
import logging
import math
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from backend.ingest.parsers import (
    BGL_RE,
    HADOOP_RE,
    HDFS_BLOCK_RE,
    HDFS_RE,
    DrainTemplateMiner,
    LogParserAgent,
    _make_log_id,
    _parse_hadoop_timestamp,
    extract_error_code,
    infer_severity_from_message,
    normalize_aiops_cmdb_id,
    normalize_severity,
    resolve_hadoop_context,
)
from backend.schemas import NormalizedLogEvent, TelemetryWindow

logger = logging.getLogger(__name__)

TRACE_ID_KV_RE = re.compile(r"\btrace_id=\S+", re.IGNORECASE)
TIMEOUT_OR_RESTART_RE = re.compile(
    r"(?<![A-Za-z0-9_-])(?:oom[- ]?killer|oom|timeout|timed out|restart|restarting|restarted|killed|deadlock|connection refused|pool exhausted|crashloop|evicted|terminating)(?![A-Za-z0-9_-])",
    re.IGNORECASE,
)

SEV_RANK: dict[str, int] = {"FATAL": 0, "ERROR": 1, "WARN": 2, "INFO": 3, "DEBUG": 4}
LOG_DF_COLUMNS = [
    "log_id",
    "case_id",
    "timestamp",
    "service",
    "component",
    "severity",
    "error_code",
    "template_id",
    "template_text",
    "raw_message",
    "trace_id",
    "entity_id",
    "latency_ms",
    "cpu_pct",
    "mem_pct",
]
SESSION_COLUMNS = [
    "entity_id",
    "start_time",
    "end_time",
    "window_index",
    "service",
    "template_sequence",
    "duration_sec",
    "event_count",
    "sample_log_ids",
]


def has_timeout_or_restart(message: str) -> bool:
    """Return True if `message` contains a timeout/OOM/restart keyword outside `trace_id=...` tokens."""
    if not message:
        return False
    if "trace_id=" in message or "TRACE_ID=" in message or "Trace_id=" in message:
        cleaned = TRACE_ID_KV_RE.sub("", message)
    else:
        cleaned = message
    return bool(TIMEOUT_OR_RESTART_RE.search(cleaned))


def _series_timeout_or_restart(series: pd.Series) -> pd.Series:
    """Vectorized timeout/OOM/restart keyword check stripping `trace_id=...` tokens first."""
    return (
        series.fillna("")
        .astype(str)
        .str.replace(TRACE_ID_KV_RE, "", regex=True)
        .str.contains(TIMEOUT_OR_RESTART_RE)
    )

WINDOW_BASE_COLUMNS = [
    "window_index",
    "window_start",
    "window_end",
    "service",
    "log_volume",
    "error_count",
    "warn_count",
    "timeout_or_restart_count",
    "error_rate",
    "warn_rate",
    "p95_latency_ms",
    "cpu_mean_pct",
    "mem_mean_pct",
    "template_entropy",
    "unseen_template_count",
    "heartbeat_missing",
    "consecutive_silent_mins",
    "sample_log_ids",
]


def _shannon_entropy(counts: Iterable[int]) -> float:
    total = sum(counts)
    if total <= 0:
        return 0.0
    ent = 0.0
    for c in counts:
        if c > 0:
            p = c / total
            ent -= p * math.log2(p)
    return round(ent, 6)


def events_to_dataframe(events: list[NormalizedLogEvent]) -> pd.DataFrame:
    """Convert a list of `NormalizedLogEvent` models into a canonical pandas DataFrame."""
    if not events:
        return pd.DataFrame(
            columns=[
                "log_id",
                "case_id",
                "timestamp",
                "service",
                "component",
                "severity",
                "error_code",
                "template_id",
                "template_text",
                "raw_message",
                "trace_id",
                "entity_id",
                "latency_ms",
                "cpu_pct",
                "mem_pct",
            ]
        )
    df = pd.DataFrame([e.model_dump() for e in events])
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df


def _compute_consecutive_silence(df: pd.DataFrame) -> pd.DataFrame:
    """Compute `heartbeat_missing` and per-service `consecutive_silent_mins` on sorted dense grid."""
    df = df.sort_values(["service", "window_index"]).reset_index(drop=True)
    df["heartbeat_missing"] = df["log_volume"].astype(int) == 0

    silent_runs: list[int] = []
    for _, grp in df.groupby("service", sort=False):
        run = 0
        for missing in grp["heartbeat_missing"].tolist():
            if missing:
                run += 1
            else:
                run = 0
            silent_runs.append(run)
    df["consecutive_silent_mins"] = silent_runs
    return df


def build_telemetry_windows_df(
    logs_df: pd.DataFrame,
    all_services: list[str] | None = None,
    min_minute: pd.Timestamp | None = None,
    max_minute: pd.Timestamp | None = None,
    max_sample_ids: int = 8,
    max_dense_minutes: int = 10_080,
) -> pd.DataFrame:
    """Build a dense `(service, 1m)` telemetry window DataFrame from normalized logs.

    For continuous traces (span <= `max_dense_minutes`, default 7 days), reindexes every
    service across the full 1-minute grid so silent/crashed minutes set `heartbeat_missing=True`.
    For multi-month sparse sample files (e.g., BGL_2k spanning 200+ days), falls back to
    observed active minutes to avoid materializing millions of empty rows.
    """
    if logs_df.empty and not (all_services and min_minute is not None and max_minute is not None):
        return pd.DataFrame(columns=WINDOW_BASE_COLUMNS)

    work = logs_df.copy()
    if not work.empty:
        work["timestamp"] = pd.to_datetime(work["timestamp"], utc=True)
        work["window_start"] = work["timestamp"].dt.floor("min")
        work["is_error"] = work["severity"].isin(["ERROR", "FATAL"])
        work["is_warn"] = work["severity"] == "WARN"
        work["is_timeout_restart"] = _series_timeout_or_restart(work["raw_message"])

    observed_services = sorted(work["service"].dropna().astype(str).unique().tolist()) if not work.empty else []
    services = sorted(set(observed_services) | set(all_services or []))
    if not services:
        return pd.DataFrame(columns=WINDOW_BASE_COLUMNS)

    start_ts = min_minute if min_minute is not None else work["window_start"].min()
    end_ts = max_minute if max_minute is not None else work["window_start"].max()
    start_ts = pd.Timestamp(start_ts).tz_convert("UTC").floor("min") if pd.Timestamp(start_ts).tzinfo else pd.Timestamp(start_ts, tz="UTC").floor("min")
    end_ts = pd.Timestamp(end_ts).tz_convert("UTC").floor("min") if pd.Timestamp(end_ts).tzinfo else pd.Timestamp(end_ts, tz="UTC").floor("min")

    span_mins = int((end_ts - start_ts).total_seconds() // 60) + 1
    if span_mins <= max_dense_minutes or work.empty:
        full_minutes = pd.date_range(start=start_ts, end=end_ts, freq="1min", tz="UTC")
    else:
        logger.info(
            "Sparse multi-day log span (%d mins > %d limit); indexing observed active minutes only.",
            span_mins,
            max_dense_minutes,
        )
        full_minutes = pd.DatetimeIndex(sorted(work["window_start"].dropna().unique()), tz="UTC")
    minute_to_idx = {ts: idx for idx, ts in enumerate(full_minutes)}

    agg_rows: dict[tuple[str, pd.Timestamp], dict[str, object]] = {}
    if not work.empty:
        # Sort once by severity priority so sample_log_ids favor ERROR/FATAL -> WARN -> INFO
        sev_rank = {"FATAL": 0, "ERROR": 1, "WARN": 2, "INFO": 3, "DEBUG": 4}
        work["_sev_rank"] = work["severity"].map(sev_rank).fillna(3)

        for (svc, w_start), grp in work.groupby(["service", "window_start"], sort=True):
            vol = int(len(grp))
            err_cnt = int(grp["is_error"].sum())
            warn_cnt = int(grp["is_warn"].sum())
            tr_cnt = int(grp["is_timeout_restart"].sum())

            lat_vals = grp["latency_ms"].dropna().to_numpy(dtype=float)
            p95_lat = float(np.percentile(lat_vals, 95)) if len(lat_vals) > 0 else float("nan")

            cpu_vals = grp["cpu_pct"].dropna().to_numpy(dtype=float)
            cpu_mean = float(np.mean(cpu_vals)) if len(cpu_vals) > 0 else float("nan")

            mem_vals = grp["mem_pct"].dropna().to_numpy(dtype=float)
            mem_mean = float(np.mean(mem_vals)) if len(mem_vals) > 0 else float("nan")

            t_counts = Counter(grp["template_id"].astype(str).tolist())
            entropy = _shannon_entropy(t_counts.values())

            sample_ids = (
                grp.sort_values(["_sev_rank", "timestamp"])["log_id"].head(max_sample_ids).astype(str).tolist()
            )
            agg_rows[(str(svc), pd.Timestamp(w_start))] = {
                "log_volume": vol,
                "error_count": err_cnt,
                "warn_count": warn_cnt,
                "timeout_or_restart_count": tr_cnt,
                "error_rate": round(err_cnt / vol, 6) if vol > 0 else 0.0,
                "warn_rate": round(warn_cnt / vol, 6) if vol > 0 else 0.0,
                "p95_latency_ms": round(p95_lat, 3) if not math.isnan(p95_lat) else float("nan"),
                "cpu_mean_pct": round(cpu_mean, 3) if not math.isnan(cpu_mean) else float("nan"),
                "mem_mean_pct": round(mem_mean, 3) if not math.isnan(mem_mean) else float("nan"),
                "template_entropy": entropy,
                "_templates": set(t_counts.keys()),
                "sample_log_ids": json.dumps(sample_ids),
            }

    seen_templates: dict[str, set[str]] = defaultdict(set)
    initialized_service: set[str] = set()
    records: list[dict[str, object]] = []

    for svc in services:
        for w_start in full_minutes:
            w_idx = minute_to_idx[w_start]
            w_end = w_start + pd.Timedelta(minutes=1)
            row = agg_rows.get((svc, w_start))
            if row is None:
                records.append(
                    {
                        "window_index": w_idx,
                        "window_start": w_start,
                        "window_end": w_end,
                        "service": svc,
                        "log_volume": 0,
                        "error_count": 0,
                        "warn_count": 0,
                        "timeout_or_restart_count": 0,
                        "error_rate": 0.0,
                        "warn_rate": 0.0,
                        "p95_latency_ms": float("nan"),
                        "cpu_mean_pct": float("nan"),
                        "mem_mean_pct": float("nan"),
                        "template_entropy": 0.0,
                        "unseen_template_count": 0,
                        "sample_log_ids": "[]",
                    }
                )
            else:
                templates = row["_templates"]
                assert isinstance(templates, set)
                if svc not in initialized_service:
                    unseen = 0
                    initialized_service.add(svc)
                else:
                    unseen = len(templates - seen_templates[svc])
                seen_templates[svc].update(templates)
                records.append(
                    {
                        "window_index": w_idx,
                        "window_start": w_start,
                        "window_end": w_end,
                        "service": svc,
                        "log_volume": row["log_volume"],
                        "error_count": row["error_count"],
                        "warn_count": row["warn_count"],
                        "timeout_or_restart_count": row["timeout_or_restart_count"],
                        "error_rate": row["error_rate"],
                        "warn_rate": row["warn_rate"],
                        "p95_latency_ms": row["p95_latency_ms"],
                        "cpu_mean_pct": row["cpu_mean_pct"],
                        "mem_mean_pct": row["mem_mean_pct"],
                        "template_entropy": row["template_entropy"],
                        "unseen_template_count": unseen,
                        "sample_log_ids": row["sample_log_ids"],
                    }
                )

    dense = pd.DataFrame(records)
    dense = _compute_consecutive_silence(dense)
    return dense[WINDOW_BASE_COLUMNS].sort_values(["window_index", "service"]).reset_index(drop=True)


def dataframe_to_telemetry_windows(df: pd.DataFrame) -> list[TelemetryWindow]:
    """Convert a telemetry window DataFrame to validated Pydantic `TelemetryWindow` objects."""
    windows: list[TelemetryWindow] = []
    for row in df.to_dict(orient="records"):
        raw_ids = row.get("sample_log_ids", "[]")
        if isinstance(raw_ids, str):
            try:
                sample_ids = json.loads(raw_ids)
            except json.JSONDecodeError:
                sample_ids = []
        elif isinstance(raw_ids, list):
            sample_ids = [str(x) for x in raw_ids]
        else:
            sample_ids = []

        def _opt_float(val: object) -> float | None:
            if val is None or (isinstance(val, float) and math.isnan(val)):
                return None
            return float(val)

        windows.append(
            TelemetryWindow(
                window_index=int(row["window_index"]),
                window_start=pd.Timestamp(row["window_start"]).to_pydatetime(),
                window_end=pd.Timestamp(row["window_end"]).to_pydatetime(),
                service=str(row["service"]),
                log_volume=int(row["log_volume"]),
                error_count=int(row["error_count"]),
                warn_count=int(row["warn_count"]),
                timeout_or_restart_count=int(row["timeout_or_restart_count"]),
                error_rate=float(row["error_rate"]),
                warn_rate=float(row["warn_rate"]),
                p95_latency_ms=_opt_float(row.get("p95_latency_ms")),
                cpu_mean_pct=_opt_float(row.get("cpu_mean_pct")),
                mem_mean_pct=_opt_float(row.get("mem_mean_pct")),
                template_entropy=float(row.get("template_entropy", 0.0)),
                unseen_template_count=int(row.get("unseen_template_count", 0)),
                heartbeat_missing=bool(row.get("heartbeat_missing", False)),
                consecutive_silent_mins=int(row.get("consecutive_silent_mins", 0)),
                sample_log_ids=sample_ids,
            )
        )
    return windows


def build_entity_sessions_df(
    logs_df: pd.DataFrame,
    case_start_minute: pd.Timestamp | None = None,
    max_sample_ids: int = 8,
) -> pd.DataFrame:
    """Build per-`entity_id` (e.g., OpenStack `instance_id` or HDFS `block_id`) template sequences."""
    columns = [
        "entity_id",
        "start_time",
        "end_time",
        "window_index",
        "service",
        "template_sequence",
        "duration_sec",
        "event_count",
        "sample_log_ids",
    ]
    if logs_df.empty or "entity_id" not in logs_df.columns:
        return pd.DataFrame(columns=columns)

    valid = logs_df[logs_df["entity_id"].notna() & (logs_df["entity_id"].astype(str).str.len() > 0)].copy()
    if valid.empty:
        return pd.DataFrame(columns=columns)

    valid["timestamp"] = pd.to_datetime(valid["timestamp"], utc=True)
    if case_start_minute is None:
        ref_start = pd.to_datetime(logs_df["timestamp"], utc=True).min().floor("min")
    else:
        ref_start = pd.Timestamp(case_start_minute)
        ref_start = ref_start.tz_convert("UTC").floor("min") if ref_start.tzinfo else ref_start.tz_localize("UTC").floor("min")

    valid = valid.sort_values(["entity_id", "timestamp"])
    rows: list[dict[str, object]] = []
    for entity_id, grp in valid.groupby("entity_id", sort=False):
        start_t = grp["timestamp"].iloc[0]
        end_t = grp["timestamp"].iloc[-1]
        win_idx = max(0, int((start_t.floor("min") - ref_start).total_seconds() // 60))
        svc = str(Counter(grp["service"].tolist()).most_common(1)[0][0])
        seq = grp["template_id"].astype(str).tolist()
        sample_ids = grp["log_id"].head(max_sample_ids).astype(str).tolist()
        rows.append(
            {
                "entity_id": str(entity_id),
                "start_time": start_t,
                "end_time": end_t,
                "window_index": win_idx,
                "service": svc,
                "template_sequence": json.dumps(seq),
                "duration_sec": round((end_t - start_t).total_seconds(), 3),
                "event_count": int(len(grp)),
                "sample_log_ids": json.dumps(sample_ids),
            }
        )
    return pd.DataFrame(rows, columns=columns).sort_values(["window_index", "start_time"]).reset_index(drop=True)


def _diff_cumulative_counter(df: pd.DataFrame) -> pd.DataFrame:
    """Strictly backward-diff cumulative `*_total`/`*_sum` KPIs per `(cmdb_id, kpi_name)`.

    Deduplicates `(cmdb_id, kpi_name, timestamp)` first and converts counter resets (`delta < 0`)
    to NaN so pod restarts never inject negative artifacts.
    """
    work = (
        df.sort_values(["cmdb_id", "kpi_name", "timestamp"])
        .drop_duplicates(subset=["cmdb_id", "kpi_name", "timestamp"], keep="last")
        .copy()
    )
    grouped = work.groupby(["cmdb_id", "kpi_name"], sort=False)
    delta_val = grouped["value"].diff()
    delta_t = grouped["timestamp"].diff()
    valid = (delta_val >= 0) & (delta_t > 0)
    work["delta_value"] = np.where(valid, delta_val, np.nan)
    work["delta_t"] = np.where(valid, delta_t, np.nan)
    work["rate_per_sec"] = np.where(valid, delta_val / delta_t, np.nan)
    return work


def _load_aiops_container_metrics(metric_dir: Path, max_rows: int | None = None) -> pd.DataFrame:
    """Load and aggregate AIOpsArena container metrics into `(service, window_start)` features."""
    if not metric_dir.exists():
        return pd.DataFrame(columns=["service", "window_start"])

    def _read_kpi(filename: str) -> pd.DataFrame | None:
        path = metric_dir / filename
        if not path.exists():
            return None
        df = pd.read_csv(path, nrows=max_rows)
        if df.empty or not {"timestamp", "cmdb_id", "kpi_name", "value"}.issubset(df.columns):
            return None
        df["timestamp"] = pd.to_numeric(df["timestamp"], errors="coerce")
        df["value"] = pd.to_numeric(df["value"], errors="coerce")
        return df.dropna(subset=["timestamp", "cmdb_id", "value"])

    # CPU usage rate + quota/period -> cpu_mean_pct
    pod_frames: list[pd.DataFrame] = []

    def _attach_pod_minute(df: pd.DataFrame, val_col: str, out_col: str, agg: str = "mean") -> pd.DataFrame:
        tmp = df[["cmdb_id", "timestamp", val_col]].copy()
        tmp["window_start"] = pd.to_datetime(tmp["timestamp"], unit="s", utc=True).dt.floor("min")
        mapped = tmp["cmdb_id"].astype(str).map(lambda x: normalize_aiops_cmdb_id(x))
        tmp["service"] = [m[0] for m in mapped]
        tmp["pod"] = [m[1] for m in mapped]
        res = (
            tmp.groupby(["service", "pod", "window_start"], as_index=False)[val_col]
            .agg(agg)
            .rename(columns={val_col: out_col})
        )
        return res

    cpu_usage = _read_kpi("kpi_container_cpu_usage_seconds_total.csv")
    cpu_quota = _read_kpi("kpi_container_spec_cpu_quota.csv")
    cpu_period = _read_kpi("kpi_container_spec_cpu_period.csv")
    if cpu_usage is not None and not cpu_usage.empty:
        diffed = _diff_cumulative_counter(cpu_usage)
        cpu_df = _attach_pod_minute(diffed, "rate_per_sec", "cpu_cores_used", "mean")
        if cpu_quota is not None and cpu_period is not None and not cpu_quota.empty and not cpu_period.empty:
            q_df = _attach_pod_minute(cpu_quota, "value", "cpu_quota", "mean")
            p_df = _attach_pod_minute(cpu_period, "value", "cpu_period", "mean")
            cpu_df = cpu_df.merge(q_df, on=["service", "pod", "window_start"], how="left")
            cpu_df = cpu_df.merge(p_df, on=["service", "pod", "window_start"], how="left")
            cores_limit = np.where(
                (cpu_df["cpu_quota"] > 0) & (cpu_df["cpu_period"] > 0),
                cpu_df["cpu_quota"] / cpu_df["cpu_period"],
                1.0,
            )
            cpu_df["cpu_pct"] = (cpu_df["cpu_cores_used"] / cores_limit * 100.0).clip(0.0, 200.0)
        else:
            cpu_df["cpu_pct"] = (cpu_df["cpu_cores_used"] * 100.0).clip(0.0, 200.0)
        pod_frames.append(cpu_df[["service", "pod", "window_start", "cpu_pct"]])

    # CPU throttled ratio
    throt_per = _read_kpi("kpi_container_cpu_cfs_throttled_periods_total.csv")
    total_per = _read_kpi("kpi_container_cpu_cfs_periods_total.csv")
    if throt_per is not None and total_per is not None and not throt_per.empty and not total_per.empty:
        t_df = _attach_pod_minute(_diff_cumulative_counter(throt_per), "delta_value", "throt_d", "sum")
        p_df = _attach_pod_minute(_diff_cumulative_counter(total_per), "delta_value", "tot_d", "sum")
        m_df = t_df.merge(p_df, on=["service", "pod", "window_start"], how="inner")
        m_df["cpu_throttled_ratio"] = np.where(m_df["tot_d"] > 0, (m_df["throt_d"] / m_df["tot_d"]).clip(0.0, 1.0), 0.0)
        pod_frames.append(m_df[["service", "pod", "window_start", "cpu_throttled_ratio"]])

    # Memory working set / spec limit -> mem_mean_pct
    mem_ws = _read_kpi("kpi_container_memory_working_set_bytes.csv")
    if mem_ws is None or mem_ws.empty:
        mem_ws = _read_kpi("kpi_container_memory_usage_bytes.csv")
    mem_lim = _read_kpi("kpi_container_spec_memory_limit_bytes.csv")
    if mem_ws is not None and not mem_ws.empty:
        mw_df = _attach_pod_minute(mem_ws, "value", "mem_ws_bytes", "mean")
        if mem_lim is not None and not mem_lim.empty:
            ml_df = _attach_pod_minute(mem_lim, "value", "mem_lim_bytes", "mean")
            mw_df = mw_df.merge(ml_df, on=["service", "pod", "window_start"], how="left")
            mw_df["mem_pct"] = np.where(
                mw_df["mem_lim_bytes"] > 0,
                (mw_df["mem_ws_bytes"] / mw_df["mem_lim_bytes"] * 100.0).clip(0.0, 100.0),
                np.nan,
            )
            pod_frames.append(mw_df[["service", "pod", "window_start", "mem_pct"]])

    mem_rss = _read_kpi("kpi_container_memory_rss.csv")
    if mem_rss is not None and not mem_rss.empty:
        mr_df = _attach_pod_minute(mem_rss, "value", "mem_rss_bytes", "mean")
        mr_df["mem_rss_mb"] = mr_df["mem_rss_bytes"] / (1024.0 * 1024.0)
        pod_frames.append(mr_df[["service", "pod", "window_start", "mem_rss_mb"]])

    threads = _read_kpi("kpi_container_threads.csv")
    if threads is not None and not threads.empty:
        th_df = _attach_pod_minute(threads, "value", "threads_mean", "mean")
        pod_frames.append(th_df[["service", "pod", "window_start", "threads_mean"]])

    if not pod_frames:
        return pd.DataFrame(columns=["service", "window_start"])

    merged_pods = pod_frames[0]
    for nxt in pod_frames[1:]:
        merged_pods = merged_pods.merge(nxt, on=["service", "pod", "window_start"], how="outer")

    agg_spec: dict[str, object] = {"pod": "nunique"}
    rename_map: dict[str, str] = {"pod": "active_pod_count"}
    if "cpu_pct" in merged_pods.columns:
        agg_spec["cpu_pct"] = "mean"
        rename_map["cpu_pct"] = "cpu_mean_pct_metric"
    if "mem_pct" in merged_pods.columns:
        agg_spec["mem_pct"] = "mean"
        rename_map["mem_pct"] = "mem_mean_pct_metric"
    if "cpu_throttled_ratio" in merged_pods.columns:
        agg_spec["cpu_throttled_ratio"] = "mean"
    if "mem_rss_mb" in merged_pods.columns:
        agg_spec["mem_rss_mb"] = "mean"
    if "threads_mean" in merged_pods.columns:
        agg_spec["threads_mean"] = "mean"

    svc_df = (
        merged_pods.groupby(["service", "window_start"], as_index=False)
        .agg(agg_spec)
        .rename(columns=rename_map)
    )
    return svc_df


def _load_aiops_istio_metrics(istio_dir: Path, max_rows: int | None = None) -> pd.DataFrame:
    """Load and backward-diff key Istio cumulative counters into `(service, window_start)` metrics."""
    if not istio_dir.exists():
        return pd.DataFrame(columns=["service", "window_start"])

    req_path = istio_dir / "kpi_istio_requests_total.csv"
    dur_path = istio_dir / "kpi_istio_request_duration_milliseconds_sum.csv"
    if not req_path.exists():
        return pd.DataFrame(columns=["service", "window_start"])

    req_df = pd.read_csv(req_path, nrows=max_rows)
    if req_df.empty or not {"timestamp", "cmdb_id", "kpi_name", "value"}.issubset(req_df.columns):
        return pd.DataFrame(columns=["service", "window_start"])

    req_df["timestamp"] = pd.to_numeric(req_df["timestamp"], errors="coerce")
    req_df["value"] = pd.to_numeric(req_df["value"], errors="coerce")
    req_df = req_df.dropna(subset=["timestamp", "cmdb_id", "value"])
    req_diff = _diff_cumulative_counter(req_df)

    req_diff["window_start"] = pd.to_datetime(req_diff["timestamp"], unit="s", utc=True).dt.floor("min")
    req_diff["service"] = req_diff["cmdb_id"].astype(str).map(lambda x: normalize_aiops_cmdb_id(x)[0])

    # Identify error requests from kpi_name like `istio_requests_total.grpc.200.14` (grpc status != 0 or http >= 500)
    kpi_parts = req_diff["kpi_name"].astype(str).str.split(".")
    is_err = kpi_parts.map(
        lambda parts: (
            (len(parts) >= 3 and parts[2].isdigit() and int(parts[2]) >= 500)
            or (len(parts) >= 4 and parts[3].isdigit() and int(parts[3]) != 0)
        )
    )
    req_diff["delta_req"] = req_diff["delta_value"].fillna(0.0)
    req_diff["delta_err"] = np.where(is_err, req_diff["delta_req"], 0.0)

    istio_agg = req_diff.groupby(["service", "window_start"], as_index=False).agg(
        istio_requests=("delta_req", "sum"),
        istio_errors=("delta_err", "sum"),
    )
    istio_agg["istio_rps"] = istio_agg["istio_requests"] / 60.0
    istio_agg["istio_error_rate"] = np.where(
        istio_agg["istio_requests"] > 0,
        istio_agg["istio_errors"] / istio_agg["istio_requests"],
        0.0,
    )

    if dur_path.exists():
        dur_df = pd.read_csv(dur_path, nrows=max_rows)
        if not dur_df.empty and {"timestamp", "cmdb_id", "kpi_name", "value"}.issubset(dur_df.columns):
            dur_df["timestamp"] = pd.to_numeric(dur_df["timestamp"], errors="coerce")
            dur_df["value"] = pd.to_numeric(dur_df["value"], errors="coerce")
            dur_df = dur_df.dropna(subset=["timestamp", "cmdb_id", "value"])
            dur_diff = _diff_cumulative_counter(dur_df)
            dur_diff["window_start"] = pd.to_datetime(dur_diff["timestamp"], unit="s", utc=True).dt.floor("min")
            dur_diff["service"] = dur_diff["cmdb_id"].astype(str).map(lambda x: normalize_aiops_cmdb_id(x)[0])
            dur_agg = dur_diff.groupby(["service", "window_start"], as_index=False).agg(
                istio_dur_ms_sum=("delta_value", "sum")
            )
            istio_agg = istio_agg.merge(dur_agg, on=["service", "window_start"], how="left")
            istio_agg["istio_mean_latency_ms"] = np.where(
                istio_agg["istio_requests"] > 0,
                istio_agg["istio_dur_ms_sum"] / istio_agg["istio_requests"],
                np.nan,
            )
            istio_agg = istio_agg.drop(columns=["istio_dur_ms_sum"])

    return istio_agg[["service", "window_start", "istio_rps", "istio_error_rate"] + (
        ["istio_mean_latency_ms"] if "istio_mean_latency_ms" in istio_agg.columns else []
    )]


def extract_trace_edges_and_metrics(
    trace_csv: Path,
    case_id: str,
    max_rows: int | None = None,
    chunksize: int = 250_000,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stream AIOpsArena `trace.csv` to extract `service_edges` and per-`(service, 1m)` latency metrics.

    Handles both microsecond (`1e15`) and millisecond/second timestamps automatically.
    """
    edge_cols = ["case_id", "source_service", "target_service", "call_count", "error_count", "mean_latency_ms", "edge_source"]
    metric_cols = ["service", "window_start", "trace_span_count", "trace_error_count", "trace_p95_latency_ms"]
    if not trace_csv.exists():
        return pd.DataFrame(columns=edge_cols), pd.DataFrame(columns=metric_cols)

    usecols = ["timestamp", "cmdb_id", "span_id", "duration", "status_code", "parent_span"]
    effective_chunk = min(chunksize, max_rows) if max_rows is not None else chunksize

    edge_counts: dict[tuple[str, str], list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0])  # calls, errors, dur_sum_ms
    # Reservoir-bounded latencies per (service, minute) so p95 stays accurate in O(1) memory
    win_span_counts: dict[tuple[str, pd.Timestamp], int] = defaultdict(int)
    win_err_counts: dict[tuple[str, pd.Timestamp], int] = defaultdict(int)
    win_lat_samples: dict[tuple[str, pd.Timestamp], list[float]] = defaultdict(list)
    prev_span_map: dict[str, str] = {}
    rows_seen = 0

    reader = pd.read_csv(
        trace_csv,
        usecols=lambda c: c in usecols,
        chunksize=effective_chunk,
        dtype={"cmdb_id": "string", "span_id": "string", "parent_span": "string"},
        low_memory=True,
    )

    for chunk in reader:
        if max_rows is not None and rows_seen >= max_rows:
            break
        if max_rows is not None and rows_seen + len(chunk) > max_rows:
            chunk = chunk.iloc[: max_rows - rows_seen]
        if chunk.empty:
            continue
        rows_seen += len(chunk)

        ts_num = pd.to_numeric(chunk["timestamp"], errors="coerce")
        valid = ts_num.notna() & chunk["cmdb_id"].notna()
        chunk = chunk.loc[valid].copy()
        ts_num = ts_num.loc[valid]
        if chunk.empty:
            continue

        # Detect epoch unit: >=1e14 -> microseconds, >=1e11 -> milliseconds, else seconds
        median_ts = float(ts_num.iloc[0])
        if median_ts >= 1e14:
            ts_sec = ts_num / 1e6
        elif median_ts >= 1e11:
            ts_sec = ts_num / 1e3
        else:
            ts_sec = ts_num

        chunk["window_start"] = pd.to_datetime(ts_sec, unit="s", utc=True).dt.floor("min")
        chunk["service"] = chunk["cmdb_id"].astype(str).map(lambda x: normalize_aiops_cmdb_id(x)[0])
        # AIOpsArena trace `duration` is in microseconds -> convert to ms
        chunk["dur_ms"] = pd.to_numeric(chunk["duration"], errors="coerce").fillna(0.0) / 1000.0
        status_num = pd.to_numeric(chunk["status_code"], errors="coerce").fillna(0)
        chunk["is_err"] = (~status_num.isin([0, 200])).astype(int)

        # Resolve parent_span -> caller service using current chunk + boundary map from previous chunk
        cur_span_map = dict(zip(chunk["span_id"].astype(str), chunk["service"].astype(str)))
        combined_map = prev_span_map | cur_span_map

        has_parent = chunk["parent_span"].notna() & (chunk["parent_span"].astype(str) != "")
        if has_parent.any():
            sub = chunk.loc[has_parent, ["parent_span", "service", "is_err", "dur_ms"]].copy()
            sub["source_service"] = sub["parent_span"].astype(str).map(combined_map)
            sub = sub[sub["source_service"].notna() & (sub["source_service"] != sub["service"])]
            if not sub.empty:
                grouped_edges = sub.groupby(["source_service", "service"], as_index=False).agg(
                    calls=("dur_ms", "size"),
                    errs=("is_err", "sum"),
                    dur_sum=("dur_ms", "sum"),
                )
                for r in grouped_edges.itertuples(index=False):
                    acc = edge_counts[(str(r.source_service), str(r.service))]
                    acc[0] += float(r.calls)
                    acc[1] += float(r.errs)
                    acc[2] += float(r.dur_sum)

        # Retain tail of current chunk spans for cross-chunk parent lookup (bounded size)
        tail_n = min(len(chunk), 50_000)
        tail_df = chunk.iloc[-tail_n:]
        prev_span_map = dict(zip(tail_df["span_id"].astype(str), tail_df["service"].astype(str)))

        # Aggregate per-(service, window_start) span counts, error counts, and bounded latency samples
        for (svc, w_start), grp in chunk.groupby(["service", "window_start"], sort=False):
            key = (str(svc), pd.Timestamp(w_start))
            win_span_counts[key] += int(len(grp))
            win_err_counts[key] += int(grp["is_err"].sum())
            bucket = win_lat_samples[key]
            if len(bucket) < 1000:
                take = min(1000 - len(bucket), len(grp))
                bucket.extend(grp["dur_ms"].iloc[:take].tolist())

    edges_rows = [
        {
            "case_id": case_id,
            "source_service": src,
            "target_service": dst,
            "call_count": int(acc[0]),
            "error_count": int(acc[1]),
            "mean_latency_ms": round(acc[2] / acc[0], 3) if acc[0] > 0 else 0.0,
            "edge_source": "trace",
        }
        for (src, dst), acc in sorted(edge_counts.items())
    ]
    edges_df = pd.DataFrame(edges_rows, columns=edge_cols)

    metric_rows = []
    for key, cnt in sorted(win_span_counts.items()):
        svc, w_start = key
        lats = win_lat_samples.get(key, [])
        p95 = round(float(np.percentile(lats, 95)), 3) if lats else float("nan")
        metric_rows.append(
            {
                "service": svc,
                "window_start": w_start,
                "trace_span_count": cnt,
                "trace_error_count": win_err_counts.get(key, 0),
                "trace_p95_latency_ms": p95,
            }
        )
    metrics_df = pd.DataFrame(metric_rows, columns=metric_cols)
    return edges_df, metrics_df


def build_aiops_case_features(
    case_dir: Path,
    case_id: str,
    parser: LogParserAgent | None = None,
    max_rows: int | None = None,
    max_db_logs_per_window_service: int = 6,
    max_info_per_window_service: int = 2,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build dense `(service, 1m)` telemetry windows, indexed logs sample, and trace edges for AIOpsArena.

    Strictly ignores label files (zero label leakage).
    Returns `(windows_df, sampled_logs_df, service_edges_df)`.
    """
    agent = parser or LogParserAgent()
    log_csv = case_dir / "log" / "log.csv"
    container_dir = case_dir / "metric" / "container"
    istio_dir = case_dir / "metric" / "istio"
    trace_csv = case_dir / "trace" / "trace.csv"

    # 1. Stream logs in chunks and aggregate per-(service, window_start) + bounded indexed log sample
    vol_map: dict[tuple[str, pd.Timestamp], int] = defaultdict(int)
    err_map: dict[tuple[str, pd.Timestamp], int] = defaultdict(int)
    warn_map: dict[tuple[str, pd.Timestamp], int] = defaultdict(int)
    tr_map: dict[tuple[str, pd.Timestamp], int] = defaultdict(int)
    tmpl_map: dict[tuple[str, pd.Timestamp], Counter[str]] = defaultdict(Counter)
    # Per-bucket priority-bounded sample rows: list of (sev_rank, ts_ns, row_dict)
    bucket_samples: dict[tuple[str, pd.Timestamp], list[tuple[int, int, dict[str, Any]]]] = defaultdict(list)
    bucket_info_counts: dict[tuple[str, pd.Timestamp], int] = defaultdict(int)

    all_services_set: set[str] = set()
    min_minute: pd.Timestamp | None = None
    max_minute: pd.Timestamp | None = None

    if log_csv.exists():
        for chunk in agent.parse_aiops_log_csv_chunks(log_csv, case_id=case_id, max_rows=max_rows):
            chunk["window_start"] = chunk["timestamp"].dt.floor("min")
            chunk["is_error"] = chunk["severity"].isin(["ERROR", "FATAL"])
            chunk["is_warn"] = chunk["severity"] == "WARN"
            chunk["is_tr"] = _series_timeout_or_restart(chunk["raw_message"])
            chunk["_sev_rank"] = chunk["severity"].map(SEV_RANK).fillna(3).astype(int)

            c_min = chunk["window_start"].min()
            c_max = chunk["window_start"].max()
            min_minute = c_min if min_minute is None or c_min < min_minute else min_minute
            max_minute = c_max if max_minute is None or c_max > max_minute else max_minute
            all_services_set.update(chunk["service"].unique().tolist())

            for (svc, w_start), grp in chunk.groupby(["service", "window_start"], sort=False):
                key = (str(svc), pd.Timestamp(w_start))
                vol_map[key] += int(len(grp))
                err_map[key] += int(grp["is_error"].sum())
                warn_map[key] += int(grp["is_warn"].sum())
                tr_map[key] += int(grp["is_tr"].sum())
                tmpl_map[key].update(grp["template_id"].tolist())

                # Prioritize FATAL/ERROR/WARN and cap INFO rows per (service, minute)
                prioritized = grp.sort_values(["_sev_rank", "timestamp"]).head(max_db_logs_per_window_service)
                bucket = bucket_samples[key]
                for row_dict in prioritized[LOG_DF_COLUMNS + ["_sev_rank"]].to_dict(orient="records"):
                    rank = int(row_dict.pop("_sev_rank"))
                    ts_ns = int(pd.Timestamp(row_dict["timestamp"]).value)
                    if rank >= 3:
                        if bucket_info_counts[key] >= max_info_per_window_service or len(bucket) >= max_db_logs_per_window_service:
                            continue
                        bucket.append((rank, ts_ns, row_dict))
                        bucket_info_counts[key] += 1
                    else:
                        if len(bucket) < max_db_logs_per_window_service:
                            bucket.append((rank, ts_ns, row_dict))
                        else:
                            worst_idx = max(range(len(bucket)), key=lambda i: (bucket[i][0], bucket[i][1]))
                            if bucket[worst_idx][0] > rank:
                                if bucket[worst_idx][0] >= 3:
                                    bucket_info_counts[key] -= 1
                                bucket[worst_idx] = (rank, ts_ns, row_dict)

    sample_id_map: dict[tuple[str, pd.Timestamp], list[str]] = {}
    stored_dicts: list[dict[str, Any]] = []
    for key, entries in bucket_samples.items():
        entries.sort(key=lambda item: (item[0], item[1]))
        sample_id_map[key] = [str(item[2]["log_id"]) for item in entries[:8]]
        stored_dicts.extend(item[2] for item in entries)

    sampled_logs_df = (
        pd.DataFrame(stored_dicts, columns=LOG_DF_COLUMNS)
        if stored_dicts
        else events_to_dataframe([])
    )
    if not sampled_logs_df.empty:
        sampled_logs_df["timestamp"] = pd.to_datetime(sampled_logs_df["timestamp"], utc=True)

    # 2. Load container metrics, istio metrics, and trace edges + latency
    container_df = _load_aiops_container_metrics(container_dir, max_rows=max_rows)
    istio_df = _load_aiops_istio_metrics(istio_dir, max_rows=max_rows)
    edges_df, trace_metrics_df = extract_trace_edges_and_metrics(
        trace_csv, case_id=case_id, max_rows=max_rows
    )

    for aux_df in (container_df, istio_df, trace_metrics_df):
        if not aux_df.empty:
            all_services_set.update(aux_df["service"].dropna().astype(str).unique().tolist())
            a_min = aux_df["window_start"].min()
            a_max = aux_df["window_start"].max()
            min_minute = a_min if min_minute is None or a_min < min_minute else min_minute
            max_minute = a_max if max_minute is None or a_max > max_minute else max_minute

    services = sorted(all_services_set)
    if not services or min_minute is None or max_minute is None:
        return pd.DataFrame(columns=WINDOW_BASE_COLUMNS), sampled_logs_df, edges_df

    full_minutes = pd.date_range(start=min_minute, end=max_minute, freq="1min", tz="UTC")
    minute_to_idx = {ts: idx for idx, ts in enumerate(full_minutes)}

    # 3. Assemble dense (service, 1m) log feature grid
    seen_templates: dict[str, set[str]] = defaultdict(set)
    initialized_service: set[str] = set()
    records: list[dict[str, object]] = []

    for svc in services:
        for w_start in full_minutes:
            key = (svc, w_start)
            vol = vol_map.get(key, 0)
            err = err_map.get(key, 0)
            warn = warn_map.get(key, 0)
            tr = tr_map.get(key, 0)
            t_counts = tmpl_map.get(key)
            if t_counts:
                entropy = _shannon_entropy(t_counts.values())
                t_set = set(t_counts.keys())
                if svc not in initialized_service:
                    unseen = 0
                    initialized_service.add(svc)
                else:
                    unseen = len(t_set - seen_templates[svc])
                seen_templates[svc].update(t_set)
            else:
                entropy = 0.0
                unseen = 0

            s_ids = sample_id_map.get(key, [])[:8]

            records.append(
                {
                    "window_index": minute_to_idx[w_start],
                    "window_start": w_start,
                    "window_end": w_start + pd.Timedelta(minutes=1),
                    "service": svc,
                    "log_volume": vol,
                    "error_count": err,
                    "warn_count": warn,
                    "timeout_or_restart_count": tr,
                    "error_rate": round(err / vol, 6) if vol > 0 else 0.0,
                    "warn_rate": round(warn / vol, 6) if vol > 0 else 0.0,
                    "p95_latency_ms": float("nan"),
                    "cpu_mean_pct": float("nan"),
                    "mem_mean_pct": float("nan"),
                    "template_entropy": entropy,
                    "unseen_template_count": unseen,
                    "sample_log_ids": json.dumps(s_ids),
                }
            )

    dense = pd.DataFrame(records)
    dense = _compute_consecutive_silence(dense)

    # 4. Merge container, istio, and trace metrics cleanly (zero duplicate cmdb_id columns)
    if not container_df.empty:
        dense = dense.merge(container_df, on=["service", "window_start"], how="left")
        if "cpu_mean_pct_metric" in dense.columns:
            dense["cpu_mean_pct"] = dense["cpu_mean_pct_metric"].round(3)
            dense = dense.drop(columns=["cpu_mean_pct_metric"])
        if "mem_mean_pct_metric" in dense.columns:
            dense["mem_mean_pct"] = dense["mem_mean_pct_metric"].round(3)
            dense = dense.drop(columns=["mem_mean_pct_metric"])

    if not istio_df.empty:
        dense = dense.merge(istio_df, on=["service", "window_start"], how="left")

    if not trace_metrics_df.empty:
        dense = dense.merge(trace_metrics_df, on=["service", "window_start"], how="left")

    # Populate p95_latency_ms strictly from real trace/istio observations (leave NaN if both absent)
    if "trace_p95_latency_ms" in dense.columns:
        dense["p95_latency_ms"] = dense["trace_p95_latency_ms"]
    if "istio_mean_latency_ms" in dense.columns:
        dense["p95_latency_ms"] = dense["p95_latency_ms"].fillna(dense["istio_mean_latency_ms"])
    dense["p95_latency_ms"] = dense["p95_latency_ms"].round(3)

    # Guardrail against accidental pandas suffix leakage (e.g. cmdb_ids_x / cmdb_ids_y)
    bad_cols = [c for c in dense.columns if c.endswith("_x") or c.endswith("_y") or "cmdb_id" in c]
    if bad_cols:
        raise ValueError(f"Unexpected merged/duplicate columns in AIOpsArena feature grid: {bad_cols}")

    extra_cols = [c for c in dense.columns if c not in WINDOW_BASE_COLUMNS]
    dense = dense[WINDOW_BASE_COLUMNS + extra_cols].sort_values(["window_index", "service"]).reset_index(drop=True)
    return dense, sampled_logs_df, edges_df


class _BucketLogSampler:
    """Bounded per-`(service, minute)` priority log sampler for multi-million-line streams.

    Prioritizes `FATAL` > `ERROR` > `WARN` > `INFO` > `DEBUG` while capping `INFO`/`DEBUG`
    rows so SQLite stays well under 300 MB and 100% of `TelemetryWindow.sample_log_ids`
    are guaranteed to exist in `normalized_logs.parquet` and SQLite.
    """

    def __init__(self, max_total_per_bucket: int = 6, max_info_per_bucket: int = 2) -> None:
        self.max_total = max_total_per_bucket
        self.max_info = max_info_per_bucket
        self._buckets: dict[tuple[str, int], list[tuple[int, float, tuple[Any, ...]]]] = defaultdict(list)
        self._info_counts: dict[tuple[str, int], int] = defaultdict(int)

    def consider(
        self,
        key: tuple[str, int],
        sev_rank: int,
        ts_epoch: float,
        row_tuple: tuple[Any, ...],
    ) -> bool:
        bucket = self._buckets[key]
        if sev_rank >= 3:
            if self._info_counts[key] >= self.max_info or len(bucket) >= self.max_total:
                return False
            bucket.append((sev_rank, ts_epoch, row_tuple))
            self._info_counts[key] += 1
            return True

        if len(bucket) < self.max_total:
            bucket.append((sev_rank, ts_epoch, row_tuple))
            return True

        worst_idx = 0
        worst_rank = bucket[0][0]
        worst_ts = bucket[0][1]
        for idx in range(1, len(bucket)):
            r_k, r_ts, _ = bucket[idx]
            if r_k > worst_rank or (r_k == worst_rank and r_ts > worst_ts):
                worst_idx = idx
                worst_rank = r_k
                worst_ts = r_ts
        if worst_rank > sev_rank:
            if worst_rank >= 3:
                self._info_counts[key] -= 1
            bucket[worst_idx] = (sev_rank, ts_epoch, row_tuple)
            return True
        return False

    def finalize(
        self,
        case_id: str,
        template_miner: DrainTemplateMiner,
        max_sample_ids: int = 6,
    ) -> tuple[pd.DataFrame, dict[tuple[str, int], list[str]]]:
        """Materialize kept tuples into `(sampled_logs_df, sample_id_map)`."""
        sample_id_map: dict[tuple[str, int], list[str]] = {}
        log_ids: list[str] = []
        ts_epochs: list[float] = []
        services: list[str] = []
        components: list[str] = []
        severities: list[str] = []
        error_codes: list[str | None] = []
        template_ids: list[str] = []
        template_texts: list[str] = []
        raw_messages: list[str] = []
        trace_ids: list[str | None] = []
        entity_ids: list[str | None] = []

        for key, entries in self._buckets.items():
            entries.sort(key=lambda item: (item[0], item[1]))
            bucket_ids: list[str] = []
            for _, _, tup in entries:
                line_num, ts_ep, svc, comp, sev, cid, msg, ent_id, tr_id = tup
                lid = _make_log_id(case_id, line_num)
                tid, ttext = template_miner.get_template_pair(cid)
                bucket_ids.append(lid)
                log_ids.append(lid)
                ts_epochs.append(ts_ep)
                services.append(svc)
                components.append(comp)
                severities.append(sev)
                error_codes.append(extract_error_code(msg))
                template_ids.append(tid)
                template_texts.append(ttext)
                raw_messages.append(msg)
                trace_ids.append(tr_id)
                entity_ids.append(ent_id)
            sample_id_map[key] = bucket_ids[:max_sample_ids]

        if not log_ids:
            return events_to_dataframe([]), sample_id_map

        logs_df = pd.DataFrame(
            {
                "log_id": log_ids,
                "case_id": case_id,
                "timestamp": pd.to_datetime(ts_epochs, unit="s", utc=True),
                "service": services,
                "component": components,
                "severity": severities,
                "error_code": error_codes,
                "template_id": template_ids,
                "template_text": template_texts,
                "raw_message": raw_messages,
                "trace_id": trace_ids,
                "entity_id": entity_ids,
                "latency_ms": float("nan"),
                "cpu_pct": float("nan"),
                "mem_pct": float("nan"),
            },
            columns=LOG_DF_COLUMNS,
        )
        return logs_df, sample_id_map


def _assemble_window_grid_from_stats(
    vol_map: dict[tuple[str, int], int],
    err_map: dict[tuple[str, int], int],
    warn_map: dict[tuple[str, int], int],
    tr_map: dict[tuple[str, int], int],
    tmpl_map: dict[tuple[str, int], Counter[int]],
    sample_id_map: dict[tuple[str, int], list[str]],
    all_services: set[str],
    observed_minutes: set[int],
    max_dense_minutes: int = 10_080,
) -> tuple[pd.DataFrame, dict[int, int]]:
    """Assemble dense or sparse-guarded `(service, 1m)` telemetry window DataFrame from streaming stats."""
    services = sorted(all_services)
    if not services or not observed_minutes:
        return pd.DataFrame(columns=WINDOW_BASE_COLUMNS), {}

    min_ep = min(observed_minutes)
    max_ep = max(observed_minutes)
    span_mins = (max_ep - min_ep) // 60 + 1

    if span_mins <= max_dense_minutes:
        minute_epochs = list(range(min_ep, max_ep + 60, 60))
    else:
        logger.info(
            "Sparse multi-day log span (%d mins > %d limit); indexing %d observed active minutes only.",
            span_mins,
            max_dense_minutes,
            len(observed_minutes),
        )
        minute_epochs = sorted(observed_minutes)

    minute_to_idx = {ep: idx for idx, ep in enumerate(minute_epochs)}
    win_starts = pd.to_datetime(minute_epochs, unit="s", utc=True)
    win_ends = win_starts + pd.Timedelta(minutes=1)

    n_mins = len(minute_epochs)
    n_total = len(services) * n_mins

    col_w_idx: list[int] = []
    col_w_start: list[Any] = []
    col_w_end: list[Any] = []
    col_svc: list[str] = []
    col_vol: list[int] = []
    col_err: list[int] = []
    col_warn: list[int] = []
    col_tr: list[int] = []
    col_err_rate: list[float] = []
    col_warn_rate: list[float] = []
    col_entropy: list[float] = []
    col_unseen: list[int] = []
    col_missing: list[bool] = []
    col_silent: list[int] = []
    col_samples: list[str] = []

    for svc in services:
        seen_cids: set[int] = set()
        initialized = False
        silent_run = 0
        for idx, ep in enumerate(minute_epochs):
            key = (svc, ep)
            vol = vol_map.get(key, 0)
            col_w_idx.append(idx)
            col_w_start.append(win_starts[idx])
            col_w_end.append(win_ends[idx])
            col_svc.append(svc)
            col_vol.append(vol)

            if vol == 0:
                silent_run += 1
                col_err.append(0)
                col_warn.append(0)
                col_tr.append(0)
                col_err_rate.append(0.0)
                col_warn_rate.append(0.0)
                col_entropy.append(0.0)
                col_unseen.append(0)
                col_missing.append(True)
                col_silent.append(silent_run)
                col_samples.append("[]")
            else:
                silent_run = 0
                err = err_map.get(key, 0)
                warn = warn_map.get(key, 0)
                tr = tr_map.get(key, 0)
                t_counts = tmpl_map.get(key)
                if t_counts:
                    ent = _shannon_entropy(t_counts.values())
                    if not initialized:
                        unseen = 0
                        initialized = True
                    else:
                        unseen = sum(1 for cid in t_counts if cid not in seen_cids)
                    seen_cids.update(t_counts.keys())
                else:
                    ent = 0.0
                    unseen = 0

                col_err.append(err)
                col_warn.append(warn)
                col_tr.append(tr)
                col_err_rate.append(round(err / vol, 6))
                col_warn_rate.append(round(warn / vol, 6))
                col_entropy.append(ent)
                col_unseen.append(unseen)
                col_missing.append(False)
                col_silent.append(0)
                s_ids = sample_id_map.get(key)
                col_samples.append(json.dumps(s_ids) if s_ids else "[]")

    nan_col = np.full(n_total, np.nan, dtype=float)
    dense = pd.DataFrame(
        {
            "window_index": col_w_idx,
            "window_start": col_w_start,
            "window_end": col_w_end,
            "service": col_svc,
            "log_volume": col_vol,
            "error_count": col_err,
            "warn_count": col_warn,
            "timeout_or_restart_count": col_tr,
            "error_rate": col_err_rate,
            "warn_rate": col_warn_rate,
            "p95_latency_ms": nan_col,
            "cpu_mean_pct": nan_col,
            "mem_mean_pct": nan_col,
            "template_entropy": col_entropy,
            "unseen_template_count": col_unseen,
            "heartbeat_missing": col_missing,
            "consecutive_silent_mins": col_silent,
            "sample_log_ids": col_samples,
        },
        columns=WINDOW_BASE_COLUMNS,
    )
    dense = dense.sort_values(["window_index", "service"]).reset_index(drop=True)
    return dense, minute_to_idx


def sample_logs_for_sqlite(
    logs_df: pd.DataFrame,
    windows_df: pd.DataFrame,
    max_total_per_bucket: int = 24,
    max_info_per_bucket: int = 8,
) -> pd.DataFrame:
    """Downsample a parsed logs DataFrame per `(service, minute)` for compact SQLite indexing.

    Always preserves 100% of `TelemetryWindow.sample_log_ids`, plus prioritizes
    `FATAL`/`ERROR`/`WARN` before capping `INFO`/`DEBUG` rows.
    """
    if logs_df.empty:
        return logs_df

    required_ids: set[str] = set()
    if not windows_df.empty and "sample_log_ids" in windows_df.columns:
        for raw_ids in windows_df["sample_log_ids"].tolist():
            if isinstance(raw_ids, str):
                try:
                    required_ids.update(json.loads(raw_ids))
                except json.JSONDecodeError:
                    pass
            elif isinstance(raw_ids, list):
                required_ids.update(str(x) for x in raw_ids)

    work = logs_df.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"], utc=True)
    work["_win_min"] = work["timestamp"].dt.floor("min")
    work["_sev_rank"] = work["severity"].map(SEV_RANK).fillna(3).astype(int)
    work["_is_req"] = work["log_id"].astype(str).isin(required_ids)

    kept_parts: list[pd.DataFrame] = []
    for _, grp in work.groupby(["service", "_win_min"], sort=False):
        req_rows = grp[grp["_is_req"]]
        non_req = grp[~grp["_is_req"]].sort_values(["_sev_rank", "timestamp"])

        high_pri = non_req[non_req["_sev_rank"] <= 2]
        low_pri = non_req[non_req["_sev_rank"] >= 3]

        rem_total = max(0, max_total_per_bucket - len(req_rows))
        take_high = high_pri.iloc[:rem_total]
        rem_after_high = max(0, rem_total - len(take_high))
        req_info = int((req_rows["_sev_rank"] >= 3).sum())
        rem_info = max(0, min(rem_after_high, max_info_per_bucket - req_info))
        take_low = low_pri.iloc[:rem_info]

        parts = [p for p in (req_rows, take_high, take_low) if not p.empty]
        if parts:
            kept_parts.append(pd.concat(parts, ignore_index=False))

    if not kept_parts:
        return events_to_dataframe([])
    out = pd.concat(kept_parts, ignore_index=True)
    return out[LOG_DF_COLUMNS].drop_duplicates(subset=["log_id"], keep="first").reset_index(drop=True)


def build_hdfs_stream_features(
    log_path: Path,
    case_id: str,
    template_miner: DrainTemplateMiner | None = None,
    max_lines: int | None = None,
    max_total_per_bucket: int = 6,
    max_info_per_bucket: int = 2,
    max_sample_ids: int = 6,
    max_session_sample_ids: int = 4,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Memory-safe streaming builder for full `HDFS_v1/HDFS.log` (11.1M+ lines).

    Streams line-by-line with a single shared `DrainTemplateMiner` without materializing
    Pydantic objects in RAM. Emits:
    - `windows_df`: continuous dense 1-minute `(service, 1m)` telemetry grid
    - `sampled_logs_df`: bounded representative logs (100% of `sample_log_ids` preserved)
    - `entity_sessions_df`: per-`blk_*` block lifecycle template sequences
    """
    miner = template_miner or DrainTemplateMiner()
    mine_id = miner.mine_id
    sampler = _BucketLogSampler(
        max_total_per_bucket=max_total_per_bucket,
        max_info_per_bucket=max_info_per_bucket,
    )

    vol_map: dict[tuple[str, int], int] = defaultdict(int)
    err_map: dict[tuple[str, int], int] = defaultdict(int)
    warn_map: dict[tuple[str, int], int] = defaultdict(int)
    tr_map: dict[tuple[str, int], int] = defaultdict(int)
    tmpl_map: dict[tuple[str, int], Counter[int]] = defaultdict(Counter)
    all_services: set[str] = set()
    observed_minutes: set[int] = set()

    # Single compact dict per blk_*: [start_ep, end_ep, seq_cids, sample_line_nums, dn_cnt, nn_cnt, core_cnt]
    blk_sessions: dict[str, list[Any]] = {}
    minute_cache: dict[tuple[str, str], int] = {}
    svc_cache: dict[str, tuple[str, int]] = {}
    svc_names = ("hdfs-datanode", "hdfs-namenode", "hdfs-core")

    match_hdfs = HDFS_RE.match
    search_blk = HDFS_BLOCK_RE.search
    search_tr = TIMEOUT_OR_RESTART_RE.search
    norm_sev = normalize_severity

    lines_parsed = 0
    with log_path.open("r", encoding="utf-8", errors="replace") as handle:
        for line_num, raw_line in enumerate(handle):
            if max_lines is not None and line_num >= max_lines:
                break
            m = match_hdfs(raw_line)
            if m is None:
                continue

            date_str = m.group("date")
            time_str = m.group("time")
            min_key = (date_str, time_str[:4])
            min_ep = minute_cache.get(min_key)
            if min_ep is None:
                min_ep = int(
                    datetime(
                        2000 + int(date_str[0:2]),
                        int(date_str[2:4]),
                        int(date_str[4:6]),
                        int(time_str[0:2]),
                        int(time_str[2:4]),
                        0,
                        tzinfo=timezone.utc,
                    ).timestamp()
                )
                minute_cache[min_key] = min_ep
            ts_ep = min_ep + int(time_str[4:6])

            comp = m.group("component")
            svc_pair = svc_cache.get(comp)
            if svc_pair is None:
                comp_lower = comp.lower()
                if "datanode" in comp_lower or "fsdataset" in comp_lower or "blockreceiver" in comp_lower:
                    svc_pair = ("hdfs-datanode", 0)
                elif "namesystem" in comp_lower or "namenode" in comp_lower:
                    svc_pair = ("hdfs-namenode", 1)
                else:
                    svc_pair = ("hdfs-core", 2)
                svc_cache[comp] = svc_pair
                all_services.add(svc_pair[0])
            svc, svc_idx = svc_pair

            sev = norm_sev(m.group("level"))
            sev_rank = SEV_RANK.get(sev, 3)
            message = m.group("message").strip()
            cid = mine_id(message)

            bkey = (svc, min_ep)
            observed_minutes.add(min_ep)
            vol_map[bkey] += 1
            if sev_rank <= 1:
                err_map[bkey] += 1
            elif sev_rank == 2:
                warn_map[bkey] += 1
            if search_tr(message):
                tr_map[bkey] += 1
            tmpl_map[bkey][cid] += 1

            blk_match = search_blk(message)
            blk_id = blk_match.group(1) if blk_match is not None else None
            if blk_id is not None:
                entry = blk_sessions.get(blk_id)
                if entry is None:
                    entry = [ts_ep, ts_ep, [cid], [line_num], 0, 0, 0]
                    entry[4 + svc_idx] = 1
                    blk_sessions[blk_id] = entry
                else:
                    if ts_ep < entry[0]:
                        entry[0] = ts_ep
                    if ts_ep > entry[1]:
                        entry[1] = ts_ep
                    entry[2].append(cid)
                    if len(entry[3]) < max_session_sample_ids:
                        entry[3].append(line_num)
                    entry[4 + svc_idx] += 1

            sampler.consider(
                bkey,
                sev_rank,
                float(ts_ep),
                (line_num, float(ts_ep), svc, comp, sev, cid, message, blk_id, None),
            )
            lines_parsed += 1
            if lines_parsed % 2_000_000 == 0:
                logger.info(
                    "HDFS stream progress: %dM lines parsed, %d blocks, %d Drain3 clusters...",
                    lines_parsed // 1_000_000,
                    len(blk_sessions),
                    miner.cluster_count,
                )

    sampled_logs_df, sample_id_map = sampler.finalize(
        case_id=case_id,
        template_miner=miner,
        max_sample_ids=max_sample_ids,
    )
    windows_df, minute_to_idx = _assemble_window_grid_from_stats(
        vol_map=vol_map,
        err_map=err_map,
        warn_map=warn_map,
        tr_map=tr_map,
        tmpl_map=tmpl_map,
        sample_id_map=sample_id_map,
        all_services=all_services,
        observed_minutes=observed_minutes,
        max_dense_minutes=10_080,
    )

    if not blk_sessions:
        sessions_df = pd.DataFrame(columns=SESSION_COLUMNS)
    else:
        cid_to_tid = {cid: miner.get_template_pair(cid)[0] for cid in miner._cluster_id_to_pair}
        ent_ids: list[str] = []
        start_eps: list[int] = []
        end_eps: list[int] = []
        win_idxs: list[int] = []
        sess_svcs: list[str] = []
        seq_jsons: list[str] = []
        durs: list[float] = []
        counts: list[int] = []
        sess_samples: list[str] = []

        for blk_id, entry in blk_sessions.items():
            s_ep, e_ep, seq_cids, sample_lns, c0, c1, c2 = entry
            dom_idx = 0 if (c0 >= c1 and c0 >= c2) else (1 if c1 >= c2 else 2)
            start_min = (s_ep // 60) * 60
            ent_ids.append(blk_id)
            start_eps.append(s_ep)
            end_eps.append(e_ep)
            win_idxs.append(minute_to_idx.get(start_min, 0))
            sess_svcs.append(svc_names[dom_idx])
            seq_jsons.append(json.dumps([cid_to_tid.get(c, f"T{c:04d}") for c in seq_cids]))
            durs.append(float(e_ep - s_ep))
            counts.append(len(seq_cids))
            sess_samples.append(json.dumps([_make_log_id(case_id, ln) for ln in sample_lns]))

        sessions_df = pd.DataFrame(
            {
                "entity_id": ent_ids,
                "start_time": pd.to_datetime(start_eps, unit="s", utc=True),
                "end_time": pd.to_datetime(end_eps, unit="s", utc=True),
                "window_index": win_idxs,
                "service": sess_svcs,
                "template_sequence": seq_jsons,
                "duration_sec": durs,
                "event_count": counts,
                "sample_log_ids": sess_samples,
            },
            columns=SESSION_COLUMNS,
        ).sort_values(["window_index", "start_time"]).reset_index(drop=True)

    return windows_df, sampled_logs_df, sessions_df


def build_bgl_stream_features(
    log_path: Path,
    case_id: str,
    template_miner: DrainTemplateMiner | None = None,
    max_lines: int | None = None,
    max_dense_minutes: int = 10_080,
    max_total_per_bucket: int = 4,
    max_info_per_bucket: int = 1,
    max_sample_ids: int = 4,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Memory-safe streaming builder for full `BGL/BGL.log` (4.75M+ lines, 214-day span).

    NEVER reads the leading BGL alert column (zero label leakage) and applies the
    sparse-span guard (`max_dense_minutes=10_080`) so observed active minutes are indexed
    cleanly without materializing 300k+ empty minutes.
    """
    miner = template_miner or DrainTemplateMiner()
    mine_id = miner.mine_id
    sampler = _BucketLogSampler(
        max_total_per_bucket=max_total_per_bucket,
        max_info_per_bucket=max_info_per_bucket,
    )

    vol_map: dict[tuple[str, int], int] = defaultdict(int)
    err_map: dict[tuple[str, int], int] = defaultdict(int)
    warn_map: dict[tuple[str, int], int] = defaultdict(int)
    tr_map: dict[tuple[str, int], int] = defaultdict(int)
    tmpl_map: dict[tuple[str, int], Counter[int]] = defaultdict(Counter)
    all_services: set[str] = set()
    observed_minutes: set[int] = set()
    svc_cache: dict[tuple[str, str], tuple[str, str]] = {}

    match_bgl = BGL_RE.match
    search_tr = TIMEOUT_OR_RESTART_RE.search
    norm_sev = normalize_severity

    lines_parsed = 0
    with log_path.open("r", encoding="utf-8", errors="replace") as handle:
        for line_num, raw_line in enumerate(handle):
            if max_lines is not None and line_num >= max_lines:
                break
            m = match_bgl(raw_line)
            if m is None:
                continue

            # Strictly ignore group("alert") to guarantee zero label leakage.
            ts_ep = int(m.group("epoch"))
            min_ep = (ts_ep // 60) * 60
            sub_raw = m.group("subsystem")
            comp_raw = m.group("component")
            sc_key = (sub_raw, comp_raw)
            sc_pair = svc_cache.get(sc_key)
            if sc_pair is None:
                comp_l = comp_raw.lower()
                svc_name = f"bgl-{sub_raw.lower()}-{comp_l}"
                sc_pair = (svc_name, comp_l)
                svc_cache[sc_key] = sc_pair
                all_services.add(svc_name)
            svc, comp = sc_pair

            node = m.group("node")
            sev = norm_sev(m.group("level"))
            sev_rank = SEV_RANK.get(sev, 3)
            message = m.group("message").strip()
            cid = mine_id(message)

            bkey = (svc, min_ep)
            observed_minutes.add(min_ep)
            vol_map[bkey] += 1
            if sev_rank <= 1:
                err_map[bkey] += 1
            elif sev_rank == 2:
                warn_map[bkey] += 1
            if search_tr(message):
                tr_map[bkey] += 1
            tmpl_map[bkey][cid] += 1

            sampler.consider(
                bkey,
                sev_rank,
                float(ts_ep),
                (line_num, float(ts_ep), svc, comp, sev, cid, message, node, None),
            )
            lines_parsed += 1
            if lines_parsed % 1_000_000 == 0:
                logger.info(
                    "BGL stream progress: %dM lines parsed, %d active mins, %d Drain3 clusters...",
                    lines_parsed // 1_000_000,
                    len(observed_minutes),
                    miner.cluster_count,
                )

    sampled_logs_df, sample_id_map = sampler.finalize(
        case_id=case_id,
        template_miner=miner,
        max_sample_ids=max_sample_ids,
    )
    windows_df, _ = _assemble_window_grid_from_stats(
        vol_map=vol_map,
        err_map=err_map,
        warn_map=warn_map,
        tr_map=tr_map,
        tmpl_map=tmpl_map,
        sample_id_map=sample_id_map,
        all_services=all_services,
        observed_minutes=observed_minutes,
        max_dense_minutes=max_dense_minutes,
    )
    return windows_df, sampled_logs_df


def build_hadoop_stream_features(
    hadoop_root: Path,
    case_id: str,
    template_miner: DrainTemplateMiner | None = None,
    max_lines: int | None = None,
    max_total_per_bucket: int = 12,
    max_info_per_bucket: int = 3,
    max_sample_ids: int = 8,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Memory-safe streaming builder for LogHub `Hadoop/` (`application_*/container_*.log`).

    Scans strictly `application_*` subdirectories and NEVER touches label files at root.
    Handles multiline Java stack traces by inheriting `_last_timestamp` and `ERROR` severity
    when following an `ERROR`/`FATAL` log line.
    """
    miner = template_miner or DrainTemplateMiner()
    mine_id = miner.mine_id
    sampler = _BucketLogSampler(
        max_total_per_bucket=max_total_per_bucket,
        max_info_per_bucket=max_info_per_bucket,
    )

    vol_map: dict[tuple[str, int], int] = defaultdict(int)
    err_map: dict[tuple[str, int], int] = defaultdict(int)
    warn_map: dict[tuple[str, int], int] = defaultdict(int)
    tr_map: dict[tuple[str, int], int] = defaultdict(int)
    tmpl_map: dict[tuple[str, int], Counter[int]] = defaultdict(Counter)
    all_services: set[str] = set()
    observed_minutes: set[int] = set()

    app_dirs = sorted(p for p in hadoop_root.glob("application_*") if p.is_dir())
    # In smoke mode, distribute line budget across multiple applications so smoke covers both roles
    per_app_cap = max(100, max_lines // 6) if max_lines is not None else None

    match_hadoop = HADOOP_RE.match
    norm_sev = normalize_severity
    global_line_num = 0
    total_lines_read = 0

    # Per-application completed session records (populated right after finishing each app dir)
    raw_app_sessions: list[dict[str, Any]] = []

    for app_dir in app_dirs:
        if max_lines is not None and total_lines_read >= max_lines:
            break
        app_id = app_dir.name
        app_lines_read = 0
        app_events: list[tuple[float, int, str, int, int]] = []  # (ts_ep, cid, svc, sev_rank, line_num)

        for container_path in sorted(app_dir.glob("container_*.log")):
            if max_lines is not None and total_lines_read >= max_lines:
                break
            if per_app_cap is not None and app_lines_read >= per_app_cap:
                break

            svc, comp, ent_id = resolve_hadoop_context(container_path)
            assert svc is not None and comp is not None
            entity_id = ent_id or app_id
            all_services.add(svc)

            last_ts_ep: float | None = None
            last_sev: str = "INFO"

            with container_path.open("r", encoding="utf-8", errors="replace") as handle:
                for raw_line in handle:
                    if max_lines is not None and total_lines_read >= max_lines:
                        break
                    if per_app_cap is not None and app_lines_read >= per_app_cap:
                        break
                    stripped = raw_line.strip()
                    if not stripped:
                        continue

                    m = match_hadoop(stripped)
                    if m is not None:
                        ts_ep = _parse_hadoop_timestamp(m.group("ts")).timestamp()
                        sev = norm_sev(m.group("level"))
                        message = m.group("message").strip()
                        last_ts_ep = ts_ep
                        last_sev = sev
                    else:
                        if last_ts_ep is None:
                            continue
                        ts_ep = last_ts_ep
                        if last_sev in {"ERROR", "FATAL"}:
                            sev = "ERROR"
                        else:
                            sev = infer_severity_from_message(stripped, default=last_sev)  # type: ignore[arg-type]
                        message = stripped

                    min_ep = (int(ts_ep) // 60) * 60
                    sev_rank = SEV_RANK.get(sev, 3)
                    cid = mine_id(message)
                    bkey = (svc, min_ep)

                    observed_minutes.add(min_ep)
                    vol_map[bkey] += 1
                    if sev_rank <= 1:
                        err_map[bkey] += 1
                    elif sev_rank == 2:
                        warn_map[bkey] += 1
                    if has_timeout_or_restart(message):
                        tr_map[bkey] += 1
                    tmpl_map[bkey][cid] += 1

                    sampler.consider(
                        bkey,
                        sev_rank,
                        ts_ep,
                        (global_line_num, ts_ep, svc, comp, sev, cid, message, entity_id, None),
                    )
                    app_events.append((ts_ep, cid, svc, sev_rank, global_line_num))

                    global_line_num += 1
                    total_lines_read += 1
                    app_lines_read += 1

        if app_events:
            app_events.sort(key=lambda item: item[0])
            start_ep = app_events[0][0]
            end_ep = app_events[-1][0]
            dom_svc = Counter(ev[2] for ev in app_events).most_common(1)[0][0]
            # Prioritize ERROR/WARN log lines for job session evidence
            pri_events = sorted(app_events, key=lambda item: (item[3], item[0]))[:max_sample_ids]
            raw_app_sessions.append(
                {
                    "entity_id": app_id,
                    "start_ep": start_ep,
                    "end_ep": end_ep,
                    "service": dom_svc,
                    "cids": [ev[1] for ev in app_events],
                    "sample_lns": [ev[4] for ev in pri_events],
                }
            )

    sampled_logs_df, sample_id_map = sampler.finalize(
        case_id=case_id,
        template_miner=miner,
        max_sample_ids=max_sample_ids,
    )
    windows_df, minute_to_idx = _assemble_window_grid_from_stats(
        vol_map=vol_map,
        err_map=err_map,
        warn_map=warn_map,
        tr_map=tr_map,
        tmpl_map=tmpl_map,
        sample_id_map=sample_id_map,
        all_services=all_services,
        observed_minutes=observed_minutes,
        max_dense_minutes=10_080,
    )

    if not raw_app_sessions:
        sessions_df = pd.DataFrame(columns=SESSION_COLUMNS)
    else:
        cid_to_tid = {cid: miner.get_template_pair(cid)[0] for cid in miner._cluster_id_to_pair}
        session_rows: list[dict[str, Any]] = []
        for rec in raw_app_sessions:
            start_min = (int(rec["start_ep"]) // 60) * 60
            session_rows.append(
                {
                    "entity_id": rec["entity_id"],
                    "start_time": pd.Timestamp(rec["start_ep"], unit="s", tz="UTC"),
                    "end_time": pd.Timestamp(rec["end_ep"], unit="s", tz="UTC"),
                    "window_index": minute_to_idx.get(start_min, 0),
                    "service": rec["service"],
                    "template_sequence": json.dumps([cid_to_tid.get(c, f"T{c:04d}") for c in rec["cids"]]),
                    "duration_sec": round(rec["end_ep"] - rec["start_ep"], 3),
                    "event_count": len(rec["cids"]),
                    "sample_log_ids": json.dumps([_make_log_id(case_id, ln) for ln in rec["sample_lns"]]),
                }
            )
        sessions_df = pd.DataFrame(session_rows, columns=SESSION_COLUMNS).sort_values(
            ["window_index", "start_time"]
        ).reset_index(drop=True)

    return windows_df, sampled_logs_df, sessions_df
