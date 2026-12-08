"""Dense (service, 1m) feature grid, entity-session builder, and AIOpsArena multimodal extractor.

Strictly zero label leakage: NEVER reads `groundtruth.json` or `anomaly_labels.txt`.
Never fabricates missing CPU/memory/latency defaults (leaves unobserved metrics as NaN/None).
"""

from __future__ import annotations

import json
import logging
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from backend.ingest.parsers import LogParserAgent, normalize_aiops_cmdb_id
from backend.schemas import NormalizedLogEvent, TelemetryWindow

logger = logging.getLogger(__name__)

TIMEOUT_OR_RESTART_RE = re.compile(
    r"(?<![A-Za-z0-9_-])(?:oom[- ]?killer|oom|timeout|timed out|restart|restarting|restarted|killed|deadlock|connection refused|pool exhausted|crashloop|evicted|terminating)(?![A-Za-z0-9_-])",
    re.IGNORECASE,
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
        work["is_timeout_restart"] = work["raw_message"].fillna("").astype(str).str.contains(
            TIMEOUT_OR_RESTART_RE
        )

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
    max_db_logs_per_window_service: int = 12,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build dense `(service, 1m)` telemetry windows, indexed logs sample, and trace edges for AIOpsArena.

    Strictly ignores `groundtruth/groundtruth.json` (zero label leakage).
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
    sample_id_map: dict[tuple[str, pd.Timestamp], list[tuple[int, str]]] = defaultdict(list)
    stored_log_rows: list[pd.DataFrame] = []
    stored_counts: dict[tuple[str, pd.Timestamp], int] = defaultdict(int)

    sev_rank = {"FATAL": 0, "ERROR": 1, "WARN": 2, "INFO": 3, "DEBUG": 4}
    all_services_set: set[str] = set()
    min_minute: pd.Timestamp | None = None
    max_minute: pd.Timestamp | None = None

    if log_csv.exists():
        for chunk in agent.parse_aiops_log_csv_chunks(log_csv, case_id=case_id, max_rows=max_rows):
            chunk["window_start"] = chunk["timestamp"].dt.floor("min")
            chunk["is_error"] = chunk["severity"].isin(["ERROR", "FATAL"])
            chunk["is_warn"] = chunk["severity"] == "WARN"
            chunk["is_tr"] = chunk["raw_message"].str.contains(TIMEOUT_OR_RESTART_RE)
            chunk["_sev_rank"] = chunk["severity"].map(sev_rank).fillna(3)

            c_min = chunk["window_start"].min()
            c_max = chunk["window_start"].max()
            min_minute = c_min if min_minute is None or c_min < min_minute else min_minute
            max_minute = c_max if max_minute is None or c_max > max_minute else max_minute
            all_services_set.update(chunk["service"].unique().tolist())

            keep_indices: list[int] = []
            for (svc, w_start), grp in chunk.groupby(["service", "window_start"], sort=False):
                key = (str(svc), pd.Timestamp(w_start))
                vol_map[key] += int(len(grp))
                err_map[key] += int(grp["is_error"].sum())
                warn_map[key] += int(grp["is_warn"].sum())
                tr_map[key] += int(grp["is_tr"].sum())
                tmpl_map[key].update(grp["template_id"].tolist())

                # Keep prioritized sample rows for SQLite indexing & TelemetryWindow.sample_log_ids
                prioritized = grp.sort_values(["_sev_rank", "timestamp"])
                already = stored_counts[key]
                if already < max_db_logs_per_window_service:
                    take = prioritized.iloc[: max_db_logs_per_window_service - already]
                    keep_indices.extend(take.index.tolist())
                    stored_counts[key] += len(take)
                    for r_rank, lid in zip(take["_sev_rank"].tolist(), take["log_id"].tolist()):
                        sample_id_map[key].append((int(r_rank), str(lid)))
                else:
                    # Ensure later-chunk ERROR/FATAL evidence is never dropped behind earlier INFO rows
                    err_rows = prioritized[prioritized["_sev_rank"] <= 1].iloc[:4]
                    if not err_rows.empty:
                        keep_indices.extend(err_rows.index.tolist())
                        for r_rank, lid in zip(err_rows["_sev_rank"].tolist(), err_rows["log_id"].tolist()):
                            sample_id_map[key].append((int(r_rank), str(lid)))

            if keep_indices:
                cols = [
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
                stored_log_rows.append(chunk.loc[keep_indices, cols])

    sampled_logs_df = (
        pd.concat(stored_log_rows, ignore_index=True)
        if stored_log_rows
        else events_to_dataframe([])
    )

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

            s_ids_ranked = sorted(sample_id_map.get(key, []), key=lambda pair: pair[0])[:8]
            s_ids = [lid for _, lid in s_ids_ranked]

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
