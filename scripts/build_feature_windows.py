"""Build leakage-safe, one-minute analytical feature tables for bundled datasets.

Outputs are written only below data/processed/features. Ground-truth files are
deliberately never read by the feature builders.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw_slices"
OUT = ROOT / "data" / "processed" / "features"
sys.path.insert(0, str(ROOT))
from scripts.export_openstack_csv import CONTEXT_RE, HTTP_RE, INSTANCE_RE, _chunks
from src.ingest.parser import ParserAgent, mine_template

_dictionary_path = OUT / "feature_dictionary.json"
FEATURES: dict[str, dict] = json.loads(_dictionary_path.read_text(encoding="utf-8")) if _dictionary_path.exists() else {}


def register(name: str, source: str, unit: str, aggregation: str, description: str = "") -> None:
    FEATURES[name] = {"source": source, "unit": unit, "aggregation": aggregation, "description": description}


for _name, _source in (("timestamp", "all sources"), ("service", "all sources"), ("component", "all sources"),
                       ("cmdb_ids", "AIOpsArena log/metric/trace"), ("request_ids", "OpenStack log context"),
                       ("trace_ids", "AIOpsArena trace / OpenStack log context"), ("instance_ids", "OpenStack log message")):
    register(_name, _source, "identifier", "preserved / distinct values")


def minute_key(series: pd.Series, unit: str = "s") -> pd.Series:
    return pd.to_datetime(series, unit=unit, utc=True, errors="coerce")


def write_frame(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False, engine="pyarrow", compression="zstd")


def build_aiops_case(case_dir: Path, window_seconds: int = 60, group_by: str = "service") -> dict[str, int]:
    case = case_dir.name.lower().replace("-", "")
    log_path = case_dir / "log" / "log.csv"
    logs = pd.read_csv(log_path, dtype={"log_id": "string", "cmdb_id": "string"})
    logs["timestamp"] = pd.to_datetime(logs["date"], utc=True, errors="coerce")
    logs = logs.dropna(subset=["timestamp", "cmdb_id", "message"])
    logs["window_start"] = logs["timestamp"].dt.floor(f"{window_seconds}s")
    logs["service"] = logs["cmdb_id"].str.replace(r"-\d+$", "", regex=True)
    logs["component"] = logs["cmdb_id"]
    if group_by == "service":
        logs["component"] = "*"
    logs["severity"] = np.select(
        [logs["message"].str.contains(r"\b(?:error|exception|failed|failure|timeout|timed out|unavailable)\b", case=False, regex=True),
         logs["message"].str.contains(r"\b(?:warn|warning|retry|slow)\b", case=False, regex=True)],
        ["ERROR", "WARNING"], default="INFO")
    logs["template"] = logs["message"].astype(str).map(lambda msg: mine_template(msg)[1])
    for sev in ("INFO", "WARNING", "ERROR"):
        logs[f"{sev.lower()}_count"] = (logs["severity"] == sev).astype("int32")
        register(f"{sev.lower()}_count", "AIOpsArena log.csv", "events/window", "count")
    logs["timeout_count"] = logs["message"].str.contains(r"timeout|timed out", case=False, regex=True).astype("int32")
    logs["restart_count"] = logs["message"].str.contains(r"restart|restarting", case=False, regex=True).astype("int32")
    log_keys = ["window_start", "service", "component"]
    log_agg = logs.groupby(log_keys, dropna=False).agg(
        log_volume=("log_id", "count"), info_count=("info_count", "sum"), warning_count=("warning_count", "sum"),
        error_count=("error_count", "sum"), timeout_count=("timeout_count", "sum"), restart_count=("restart_count", "sum"),
        template_frequencies=("template", lambda s: json.dumps(dict(Counter(s).most_common(50)))),
        log_ids=("log_id", lambda s: json.dumps(s.dropna().astype(str).head(100).tolist())),
        supporting_logs=("message", lambda s: json.dumps(s.dropna().astype(str).head(8).tolist())),
        cmdb_ids=("cmdb_id", lambda s: json.dumps(sorted(set(s.dropna().astype(str))))),
    ).reset_index()
    log_agg["error_rate"] = (log_agg["error_count"] / log_agg["log_volume"].where(log_agg["log_volume"] > 0))
    register("log_volume", "AIOpsArena log.csv", "events/window", "count")
    register("error_rate", "AIOpsArena log.csv", "ratio", "error_count / log_volume")
    register("timeout_count", "AIOpsArena log.csv", "events/window", "count")
    register("restart_count", "AIOpsArena log.csv", "events/window", "count")
    register("template_frequencies", "AIOpsArena log.csv", "JSON template:count", "frequency count (top 50)")
    write_frame(log_agg, OUT / "aiopsarena" / case / "logs.parquet")

    # Metrics are long-form source data. Counter deltas are computed strictly
    # from the current and immediately previous observation for each entity/KPI.
    metric_frames = []
    for path in sorted((case_dir / "metric").rglob("*.csv")):
        m = pd.read_csv(path)
        required = {"timestamp", "cmdb_id", "kpi_name", "value"}
        if not required.issubset(m.columns):
            continue
        m["timestamp"] = minute_key(m["timestamp"]).dt.floor(f"{window_seconds}s")
        m["value"] = pd.to_numeric(m["value"], errors="coerce")
        m = m.dropna(subset=["timestamp", "cmdb_id", "value"])
        m["service"] = m["cmdb_id"].astype(str).str.replace(r"-\d+.*$", "", regex=True)
        m["component"] = m["cmdb_id"].astype(str)
        if group_by == "service":
            m["component"] = "*"
        metric_ids = m.groupby(["timestamp", "service", "component"], dropna=False)["cmdb_id"].agg(
            lambda s: json.dumps(sorted(set(s.dropna().astype(str)))))
        metric_ids.name = "cmdb_ids"
        metric_ids = metric_ids.reset_index()
        # Monotonic counters become interval deltas; first observations and resets stay null.
        if any(token in path.stem for token in ("_total", "_sum")):
            m = m.sort_values(["cmdb_id", "kpi_name", "timestamp"])
            delta = m.groupby(["cmdb_id", "kpi_name"], sort=False)["value"].diff()
            m["value"] = delta.where(delta >= 0)
        dims = ["timestamp", "service", "component", "kpi_name"]
        a = m.groupby(dims)["value"].agg(["mean", "median", "max", "std", lambda x: x.quantile(.95)]).reset_index()
        a.columns = dims + ["mean", "median", "max", "std", "p95"]
        metric_frames.append(a)
    if metric_frames:
        metrics = pd.concat(metric_frames, ignore_index=True)
        metrics["feature"] = metrics["kpi_name"].str.replace(r"[^a-zA-Z0-9]+", "_", regex=True).str.strip("_").str.lower()
        metrics = metrics.drop(columns="kpi_name").melt(
            id_vars=["timestamp", "service", "component", "feature"], var_name="stat", value_name="value")
        metrics["feature_name"] = metrics["feature"] + "_" + metrics["stat"]
        metric_wide = metrics.pivot_table(index=["timestamp", "service", "component"], columns="feature_name", values="value", aggfunc="first").reset_index()
        metric_wide.columns.name = None
        metric_wide = metric_wide.merge(metric_ids, on=["timestamp", "service", "component"], how="left")
        for feature in metrics["feature_name"].unique():
            kpi = feature.rsplit("_", 1)[0]
            unit = "bytes" if "bytes" in kpi else "seconds" if "seconds" in kpi else "milliseconds" if "milliseconds" in kpi else "count or source unit"
            register(feature, "AIOpsArena metric CSV", unit, feature.rsplit("_", 1)[-1])
    else:
        metric_wide = pd.DataFrame(columns=["timestamp", "service", "component"])
    write_frame(metric_wide, OUT / "aiopsarena" / case / "metrics.parquet")

    trace_path = case_dir / "trace" / "trace.csv"
    traces = pd.read_csv(trace_path, dtype={"trace_id": "string", "span_id": "string", "parent_span": "string"})
    traces["window_start"] = minute_key(traces["timestamp"], unit="us").dt.floor(f"{window_seconds}s")
    traces["service"] = traces["cmdb_id"].astype(str).str.replace(r"-\d+$", "", regex=True)
    traces["component"] = traces["cmdb_id"].astype(str)
    if group_by == "service":
        traces["component"] = "*"
    traces["duration_ms"] = pd.to_numeric(traces["duration"], errors="coerce") / 1000.0
    traces["trace_error"] = pd.to_numeric(traces["status_code"], errors="coerce").gt(0)
    trace_agg = traces.groupby(["window_start", "service", "component"], dropna=False).agg(
        trace_count=("trace_id", "count"), trace_error_count=("trace_error", "sum"),
        trace_latency_mean_ms=("duration_ms", "mean"), trace_latency_median_ms=("duration_ms", "median"),
        trace_latency_max_ms=("duration_ms", "max"), trace_latency_std_ms=("duration_ms", "std"),
        trace_latency_p95_ms=("duration_ms", lambda s: s.quantile(.95)),
        trace_ids=("trace_id", lambda s: json.dumps(s.dropna().astype(str).head(100).tolist())),
        cmdb_ids=("cmdb_id", lambda s: json.dumps(sorted(set(s.dropna().astype(str))))),
        span_ids=("span_id", lambda s: json.dumps(s.dropna().astype(str).head(100).tolist())),
    ).reset_index()
    register("trace_count", "AIOpsArena trace.csv", "spans/window", "count")
    register("trace_error_count", "AIOpsArena trace.csv", "spans/window", "count(status_code > 0)")
    for stat in ("mean", "median", "max", "std", "p95"):
        register(f"trace_latency_{stat}_ms", "AIOpsArena trace.csv", "ms", stat)
    write_frame(trace_agg, OUT / "aiopsarena" / case / "traces.parquet")
    # Common keys but source-specific timestamps stay distinct and unavailable values stay null.
    combined = log_agg.rename(columns={"window_start": "timestamp"})
    combined = combined.merge(metric_wide, on=["timestamp", "service", "component"], how="outer")
    combined = combined.merge(trace_agg.rename(columns={"window_start": "timestamp"}), on=["timestamp", "service", "component"], how="outer")
    combined = combined.sort_values(["timestamp", "service", "component"]).reset_index(drop=True)
    combined["case_id"] = case
    write_frame(combined, OUT / "aiopsarena" / f"{case}_features.parquet")
    return {"logs": len(log_agg), "metrics": len(metric_wide), "traces": len(trace_agg), "combined": len(combined)}


def build_openstack(window_seconds: int = 60, group_by: str = "service") -> int:
    root = RAW / "OpenStack"
    frames = []
    parser = ParserAgent()
    for source in ("openstack_normal1.log", "openstack_normal2.log", "openstack_abnormal.log"):
        path = root / source
        if not path.exists():
            continue
        rows = []
        with path.open(encoding="utf-8", errors="replace") as f:
            for batch_num, batch in enumerate(_chunks(f, 5000)):
                for event in parser.parse_lines(batch, f"{source[:5]}-{batch_num}"):
                    # ParserAgent assigns a deterministic 2026 timestamp to
                    # unrecognized lines; exclude those sentinel events from
                    # dated benchmark features instead of fabricating chronology.
                    if event.timestamp.year >= 2020:
                        continue
                    msg = event.raw_message
                    ctx, inst, http = CONTEXT_RE.search(msg), INSTANCE_RE.search(msg), HTTP_RE.search(msg)
                    status = int(http.group(4)) if http else None
                    rows.append({"timestamp": event.timestamp, "service": event.service, "component": event.component,
                        "log_id": event.log_id, "raw_message": msg, "template_text": event.template_text,
                        "instance_id": inst.group(1) if inst else None, "request_id": ctx.group(1) if ctx else None,
                        "tenant_id": ctx.group(2) if ctx else None, "user_id": ctx.group(3) if ctx else None,
                        "trace_id": event.trace_id, "severity": event.severity, "template": event.template_id,
                        "latency_ms": event.latency_ms, "http_status": status,
                        "timeout": bool(re.search(r"timeout|timed out", msg, re.I)),
                        "restart": bool(re.search(r"restart|restarting", msg, re.I)), "source": source})
        if rows:
            frame = pd.DataFrame(rows)
            frame["window_start"] = pd.to_datetime(frame["timestamp"], utc=True).dt.floor(f"{window_seconds}s")
            frames.append(frame)
    if not frames:
        raise FileNotFoundError(f"No OpenStack logs found in {root}")
    data = pd.concat(frames, ignore_index=True)
    group = ["window_start", "service", "component"] if group_by == "component" else ["window_start", "service"]

    def aggregate_openstack(frame: pd.DataFrame) -> pd.DataFrame:
        agg = frame.groupby(group, dropna=False).agg(
        log_volume=("severity", "size"), info_count=("severity", lambda s: s.eq("INFO").sum()),
        warning_count=("severity", lambda s: s.eq("WARN").sum()), error_count=("severity", lambda s: s.isin(["ERROR", "FATAL"]).sum()),
        http_4xx_count=("http_status", lambda s: int(s.between(400, 499).sum()) if s.notna().any() else np.nan), http_5xx_count=("http_status", lambda s: int(s.between(500, 599).sum()) if s.notna().any() else np.nan),
        timeout_count=("timeout", "sum"), restart_count=("restart", "sum"), latency_mean_ms=("latency_ms", "mean"),
        latency_median_ms=("latency_ms", "median"), latency_max_ms=("latency_ms", "max"), latency_std_ms=("latency_ms", "std"),
        latency_p95_ms=("latency_ms", lambda s: s.quantile(.95)), template_frequencies=("template", lambda s: json.dumps(dict(Counter(s).most_common(50)))),
        instance_ids=("instance_id", lambda s: json.dumps(sorted(set(s.dropna())))),
        log_ids=("log_id", lambda s: json.dumps(s.dropna().astype(str).head(100).tolist())),
        supporting_logs=("raw_message", lambda s: json.dumps(s.dropna().astype(str).head(8).tolist())),
        request_ids=("request_id", lambda s: json.dumps(s.dropna().head(100).tolist())),
        tenant_ids=("tenant_id", lambda s: json.dumps(sorted(set(s.dropna())))), user_ids=("user_id", lambda s: json.dumps(sorted(set(s.dropna())))),
        trace_ids=("trace_id", lambda s: json.dumps(s.dropna().head(100).tolist())), sources=("source", lambda s: json.dumps(sorted(set(s)))),
        ).reset_index()
        agg["error_rate"] = agg["error_count"] / agg["log_volume"].where(agg["log_volume"] > 0)
        return agg

    source_tables = []
    for source, source_data in data.groupby("source", sort=True):
        source_agg = aggregate_openstack(source_data)
        source_agg["dataset_source"] = source.removesuffix(".log")
        write_frame(source_agg, OUT / "openstack" / f"{source.removesuffix('.log')}_features.parquet")
        source_tables.append(source_agg)
    agg = pd.concat(source_tables, ignore_index=True).sort_values(["window_start", "service"]).reset_index(drop=True)
    write_frame(agg, OUT / "openstack" / "openstack_features.parquet")
    for name, unit, method in [("log_volume","events/window","count"),("error_rate","ratio","error_count / log_volume"),("http_4xx_count","responses/window","count"),("http_5xx_count","responses/window","count"),("timeout_count","events/window","count"),("restart_count","events/window","count"),("template_frequencies","JSON template:count","frequency (top 50)"),("latency_mean_ms","ms","mean"),("latency_median_ms","ms","median"),("latency_max_ms","ms","max"),("latency_std_ms","ms","standard deviation"),("latency_p95_ms","ms","P95")]:
        register(name,"OpenStack parsed log","varies",method)
    return len(agg)


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--window-seconds", type=int, default=60)
    cli.add_argument("--group-by", choices=("service", "component"), default="service")
    cli.add_argument("--dataset", choices=("all", "aiopsarena", "openstack"), default="all")
    args = cli.parse_args()
    if args.window_seconds <= 0:
        cli.error("--window-seconds must be positive")
    summary = {}
    if args.dataset in ("all", "aiopsarena"):
        for case in sorted((RAW / "AIOpsArena").glob("Case-*")):
            if case.is_dir():
                summary[case.name] = build_aiops_case(case, args.window_seconds, args.group_by)
    if args.dataset in ("all", "openstack"):
        summary["OpenStack"] = {"feature_windows": build_openstack(args.window_seconds, args.group_by)}
    summary["window_seconds"] = args.window_seconds
    summary["group_by"] = args.group_by
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "feature_dictionary.json").write_text(json.dumps(FEATURES, indent=2), encoding="utf-8")
    (OUT / "build_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
