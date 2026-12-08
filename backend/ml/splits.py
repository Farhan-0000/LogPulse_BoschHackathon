"""Chronological purged dataset splits, sidecar label Parquets, and data quality report.

Strictly isolated label loader: this module (and `evaluate.py`) are the ONLY places that read
raw ground-truth files (`groundtruth.json`, `anomaly_labels.txt`). Feature Parquet files from
Phase 1 are never modified — labels are stored strictly in separate `*_labels.parquet` sidecars.

Usage:
    python -m backend.ml.splits --smoke
    python -m backend.ml.splits
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from backend.config import Settings, get_settings
from backend.ingest.scenarios import SCENARIO_BUILDERS

logger = logging.getLogger("backend.ml.splits")

UUID_RE = re.compile(r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b")
HORIZON_MINUTES = 15


def _write_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, engine="pyarrow", compression="zstd", index=False)


def _read_aiops_groundtruth(gt_path: Path) -> list[dict[str, Any]]:
    raw = json.loads(gt_path.read_text(encoding="utf-8"))
    timestamps = raw.get("timestamp", [])
    services = raw.get("service", [])
    cmdbs = raw.get("cmdb_id", [])
    ftypes = raw.get("failure_type", [])
    durations = raw.get("duration", [])
    faults: list[dict[str, Any]] = []
    for i in range(len(timestamps)):
        start_ts = pd.Timestamp(int(timestamps[i]), unit="s", tz="UTC").floor("min")
        dur_sec = int(durations[i]) if i < len(durations) else 600
        end_ts = start_ts + pd.Timedelta(seconds=max(60, dur_sec))
        faults.append(
            {
                "fault_index": i,
                "start_ts": start_ts,
                "end_ts": end_ts,
                "service": str(services[i]) if i < len(services) else "unknown",
                "cmdb_id": str(cmdbs[i]) if i < len(cmdbs) else "",
                "failure_type": str(ftypes[i]) if i < len(ftypes) else "unknown",
                "duration_sec": dur_sec,
            }
        )
    return faults


def _read_openstack_anomaly_labels(labels_path: Path) -> set[str]:
    if not labels_path.exists():
        return set()
    text = labels_path.read_text(encoding="utf-8", errors="replace")
    return set(UUID_RE.findall(text))


def _assign_purged_chronological_split(
    window_indices: pd.Series,
    train_end: int,
    val_end: int | None,
) -> pd.Series:
    """Assign `train`, `purge` (1-min boundary), `val`, `purge`, `test` chronologically."""
    out: list[str] = []
    for w in window_indices.astype(int).tolist():
        if w <= train_end:
            out.append("train")
        elif w == train_end + 1:
            out.append("purge")
        elif val_end is not None and w <= val_end:
            out.append("val")
        elif val_end is not None and w == val_end + 1:
            out.append("purge")
        else:
            out.append("test")
    return pd.Series(out, index=window_indices.index, dtype="string")


def _build_aiops_label_sidecar(
    windows_df: pd.DataFrame,
    faults: list[dict[str, Any]],
    case_id: str,
    train_end: int,
    val_end: int | None,
    smoke: bool,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    df = windows_df[["window_index", "window_start", "service"]].copy()
    df["window_start"] = pd.to_datetime(df["window_start"], utc=True)
    if smoke and len(df) > 100:
        max_w = sorted(df["window_index"].unique())[: max(10, 100 // max(df["service"].nunique(), 1))]
        df = df[df["window_index"].isin(max_w)].copy()

    max_win = int(df["window_index"].max()) if not df.empty else 0
    if max_win < (val_end or train_end) + 2:
        # Proportional purged split for tiny smoke frames
        t_end = max(1, int(max_win * 0.55))
        v_end = max(t_end + 2, int(max_win * 0.78)) if max_win >= 6 else None
    else:
        t_end, v_end = train_end, val_end

    df["split"] = _assign_purged_chronological_split(df["window_index"], t_end, v_end)
    df["is_fault_active"] = 0
    df["is_system_fault_active"] = 0
    df["y_horizon_15m"] = 0
    df["y_system_horizon_15m"] = 0
    df["fault_type"] = "none"
    df["is_root_service"] = 0

    observed_services = set(df["service"].unique().tolist())
    # External dependency mapping for AIOpsArena Case-2 where `redis` backs `cartservice`
    external_proxy_map = {"redis": "cartservice"}

    fault_windows_meta: list[dict[str, Any]] = []
    for f in faults:
        f_start = f["start_ts"]
        f_end = f["end_ts"]
        root_svc = f["service"]
        target_svc = root_svc if root_svc in observed_services else external_proxy_map.get(root_svc, "")
        in_fault = (df["window_start"] >= f_start) & (df["window_start"] < f_end)
        in_horizon = (df["window_start"] >= f_start - pd.Timedelta(minutes=HORIZON_MINUTES)) & (
            df["window_start"] < f_end
        )

        df.loc[in_fault, "is_system_fault_active"] = 1
        df.loc[in_horizon, "y_system_horizon_15m"] = 1

        if target_svc:
            svc_fault = in_fault & (df["service"] == target_svc)
            svc_horizon = in_horizon & (df["service"] == target_svc)
            df.loc[svc_fault, "is_fault_active"] = 1
            df.loc[svc_fault, "is_root_service"] = 1
            df.loc[svc_fault, "fault_type"] = f["failure_type"]
            df.loc[svc_horizon, "y_horizon_15m"] = 1

        matching_w = df.loc[in_fault, "window_index"]
        fault_windows_meta.append(
            {
                "service": root_svc,
                "mapped_logged_service": target_svc or None,
                "failure_type": f["failure_type"],
                "start_window": int(matching_w.min()) if not matching_w.empty else None,
                "end_window": int(matching_w.max()) if not matching_w.empty else None,
            }
        )

    # Quality & missingness stats
    missingness = {
        col: round(float(windows_df[col].isna().mean()), 4)
        for col in ["p95_latency_ms", "cpu_mean_pct", "mem_mean_pct"]
        if col in windows_df.columns
    }
    stats = {
        "case_id": case_id,
        "rows": int(len(df)),
        "unique_windows": int(df["window_index"].nunique()),
        "services": sorted(observed_services),
        "split_counts": df["split"].value_counts().to_dict(),
        "purged_rows": int((df["split"] == "purge").sum()),
        "positive_fault_rows": int(df["is_fault_active"].sum()),
        "positive_horizon_15m_rows": int(df["y_horizon_15m"].sum()),
        "missingness": missingness,
        "faults": fault_windows_meta,
    }
    return df, stats


def _build_openstack_label_sidecars(
    processed_dir: Path,
    labels_path: Path,
    smoke: bool,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    anomaly_ids = _read_openstack_anomaly_labels(labels_path)
    win_parts: list[pd.DataFrame] = []
    ent_parts: list[pd.DataFrame] = []
    date_ranges: dict[str, dict[str, str]] = {}

    for cid, split_name in [
        ("openstack_normal1", "train"),
        ("openstack_normal2", "train"),
        ("openstack_abnormal", "test"),
    ]:
        cdir = processed_dir / cid
        wp = cdir / "telemetry_windows.parquet"
        ep = cdir / "entity_sessions.parquet"
        if not wp.exists() or not ep.exists():
            continue

        wdf = pd.read_parquet(wp)
        edf = pd.read_parquet(ep)
        if smoke:
            wdf = wdf.head(100).copy()
            edf = edf.head(100).copy()

        if not wdf.empty:
            date_ranges[cid] = {
                "start": str(pd.to_datetime(wdf["window_start"], utc=True).min()),
                "end": str(pd.to_datetime(wdf["window_start"], utc=True).max()),
            }

        edf_lbl = edf[["entity_id", "window_index", "service", "event_count", "duration_sec"]].copy()
        edf_lbl["case_id"] = cid
        edf_lbl["split"] = split_name
        edf_lbl["is_anomaly"] = (
            edf_lbl["entity_id"].astype(str).isin(anomaly_ids).astype(int)
            if split_name == "test"
            else 0
        )
        ent_parts.append(edf_lbl)

        # Window-level labels aligned with anomalous entity sessions
        anom_win_pairs = set(
            zip(
                edf_lbl.loc[edf_lbl["is_anomaly"] == 1, "service"].astype(str),
                edf_lbl.loc[edf_lbl["is_anomaly"] == 1, "window_index"].astype(int),
            )
        )
        anom_win_idxs = set(edf_lbl.loc[edf_lbl["is_anomaly"] == 1, "window_index"].astype(int))
        w_lbl = wdf[["window_index", "window_start", "service"]].copy()
        w_lbl["case_id"] = cid
        w_lbl["split"] = split_name
        w_lbl["is_fault_active"] = [
            1 if (str(s), int(w)) in anom_win_pairs else 0
            for s, w in zip(w_lbl["service"], w_lbl["window_index"])
        ]
        w_lbl["y_horizon_15m"] = [
            1 if any((w <= aw <= w + HORIZON_MINUTES) for aw in anom_win_idxs) and split_name == "test" else 0
            for w in w_lbl["window_index"].astype(int)
        ]
        win_parts.append(w_lbl)

    win_df = pd.concat(win_parts, ignore_index=True) if win_parts else pd.DataFrame()
    ent_df = pd.concat(ent_parts, ignore_index=True) if ent_parts else pd.DataFrame()

    # Check missingness on openstack_abnormal feature file
    abn_p = processed_dir / "openstack_abnormal" / "telemetry_windows.parquet"
    os_missing: dict[str, float] = {}
    if abn_p.exists():
        abn_w = pd.read_parquet(abn_p)
        os_missing = {
            c: round(float(abn_w[c].isna().mean()), 4)
            for c in ["p95_latency_ms", "cpu_mean_pct", "mem_mean_pct"]
            if c in abn_w.columns
        }

    stats = {
        "entity_rows": int(len(ent_df)),
        "test_entities": int((ent_df["split"] == "test").sum()) if not ent_df.empty else 0,
        "positive_entities": int(ent_df["is_anomaly"].sum()) if not ent_df.empty else 0,
        "window_rows": int(len(win_df)),
        "missingness": os_missing,
        "date_ranges": date_ranges,
        "split_caveat": (
            "LogHub OpenStack openstack_abnormal.log is dated 2017-05-14 whereas openstack_normal1/2 "
            "are dated 2017-05-16..17. Evaluated transparently as an out-of-distribution cross-day "
            "holdout rather than strict forward-chronological split; CPU/RAM metrics are 100% absent (NaN)."
        ),
    }
    return win_df, ent_df, stats


def _build_scenarios_label_sidecar(processed_dir: Path, smoke: bool) -> tuple[pd.DataFrame, dict[str, Any]]:
    meta = {
        "scenario_db_pool_cascade": ("postgres-state-db", 24, "db_pool_exhaustion"),
        "scenario_memory_leak_oom": ("telemetry-ingest", 25, "memory_leak_oom"),
        "scenario_hdfs_io_storm": ("hdfs-datanode", 22, "hdfs_io_storm"),
        "scenario_gateway_cache_latency": ("redis-session-cache", 23, "gateway_cache_latency"),
        "scenario_benign_batch_burst": (None, None, "benign_burst"),
    }
    parts: list[pd.DataFrame] = []
    for cid in SCENARIO_BUILDERS:
        wp = processed_dir / "scenarios" / cid / "telemetry_windows.parquet"
        if not wp.exists():
            continue
        wdf = pd.read_parquet(wp)
        if smoke:
            wdf = wdf.head(100).copy()
        root_svc, fail_w, ftype = meta[cid]
        sub = wdf[["window_index", "window_start", "service"]].copy()
        sub["case_id"] = cid
        sub["split"] = "scenario_eval"
        if fail_w is None:
            sub["is_fault_active"] = 0
            sub["y_horizon_15m"] = 0
            sub["is_root_service"] = 0
            sub["fault_type"] = ftype
        else:
            sub["is_fault_active"] = (sub["window_index"] >= fail_w).astype(int)
            # Pre-failure degradation window starts at fail_w - 13 (matching scenarios.py onset at w=10..12)
            sub["y_horizon_15m"] = (sub["window_index"] >= max(10, fail_w - HORIZON_MINUTES)).astype(int)
            sub["is_root_service"] = (sub["service"] == root_svc).astype(int)
            sub["fault_type"] = ftype
        parts.append(sub)

    out = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    stats = {
        "rows": int(len(out)),
        "scenarios": sorted(out["case_id"].unique().tolist()) if not out.empty else [],
        "positive_horizon_15m_rows": int(out["y_horizon_15m"].sum()) if not out.empty else 0,
    }
    return out, stats


def build_all_splits(
    smoke: bool = False,
    settings: Settings | None = None,
    processed_dir: Path | None = None,
) -> dict[str, Any]:
    """Generate all purged label sidecars and `data_quality_report.json`."""
    cfg = settings or get_settings()
    base_dir = processed_dir or (cfg.data_dir / "processed" / "v2_smoke" if smoke else cfg.processed_dir)
    splits_dir = base_dir / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)

    report: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "mode": "smoke" if smoke else "full",
        "horizon_minutes": HORIZON_MINUTES,
        "purge_boundary_minutes": 1,
        "datasets": {},
        "caveats": [],
    }

    # 1. AIOpsArena Case-1 (faults at w=80..88, 323..332, 540..549)
    c1_p = base_dir / "aiops_case1" / "telemetry_windows.parquet"
    c1_gt = cfg.raw_slices_dir / "AIOpsArena" / "Case-1" / "groundtruth" / "groundtruth.json"
    if c1_p.exists() and c1_gt.exists():
        c1_lbl, c1_stats = _build_aiops_label_sidecar(
            pd.read_parquet(c1_p),
            _read_aiops_groundtruth(c1_gt),
            case_id="aiops_case1",
            train_end=349,
            val_end=449,
            smoke=smoke,
        )
        _write_parquet(c1_lbl, splits_dir / "aiops_case1_labels.parquet")
        report["datasets"]["aiops_case1"] = c1_stats

    # 2. AIOpsArena Case-2 (faults at w=22..31 redis pod-failure, w=169..182 currencyservice pod-failure)
    c2_p = base_dir / "aiops_case2" / "telemetry_windows.parquet"
    c2_gt = cfg.raw_slices_dir / "AIOpsArena" / "Case-2" / "groundtruth" / "groundtruth.json"
    if c2_p.exists() and c2_gt.exists():
        c2_lbl, c2_stats = _build_aiops_label_sidecar(
            pd.read_parquet(c2_p),
            _read_aiops_groundtruth(c2_gt),
            case_id="aiops_case2",
            train_end=99,
            val_end=119,
            smoke=smoke,
        )
        _write_parquet(c2_lbl, splits_dir / "aiops_case2_labels.parquet")
        report["datasets"]["aiops_case2"] = c2_stats
        report["caveats"].append(
            "AIOpsArena Case-2 Fault 1 targets external `redis` (redis-cart-0), which does not emit rows in "
            "the 9 microservice log/metric streams; its direct client `cartservice` is mapped as the observable proxy in train."
        )

    # 3. OpenStack
    os_lbl_path = cfg.raw_slices_dir / "OpenStack" / "anomaly_labels.txt"
    os_win, os_ent, os_stats = _build_openstack_label_sidecars(base_dir, os_lbl_path, smoke=smoke)
    if not os_win.empty:
        _write_parquet(os_win, splits_dir / "openstack_window_labels.parquet")
    if not os_ent.empty:
        _write_parquet(os_ent, splits_dir / "openstack_entity_labels.parquet")
    report["datasets"]["openstack"] = os_stats
    report["caveats"].append(os_stats["split_caveat"])

    # 4. 5 Controlled Scenarios
    sc_lbl, sc_stats = _build_scenarios_label_sidecar(base_dir, smoke=smoke)
    if not sc_lbl.empty:
        _write_parquet(sc_lbl, splits_dir / "scenarios_labels.parquet")
    report["datasets"]["scenarios"] = sc_stats

    report_path = base_dir / "data_quality_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="LogPulse Phase 2 Leakage-Safe Split & Label Sidecar CLI")
    parser.add_argument("--smoke", action="store_true", help="Fast smoke run (<=100 rows per dataset)")
    args = parser.parse_args()
    report = build_all_splits(smoke=args.smoke)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
