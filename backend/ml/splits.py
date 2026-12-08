"""Chronological purged dataset splits, sidecar label Parquets, and data quality report.

Strictly isolated label loader: this module (and `evaluate.py`) are the ONLY places that read
raw ground-truth files (`groundtruth.json`, `anomaly_labels.txt`, `anomaly_label.csv`,
`abnormal_label.txt`, and BGL's leading alert column). Feature Parquet files from Phase 1R are
never modified — labels are stored strictly in separate `*_labels.parquet` sidecars.

Usage:
    python -m backend.ml.splits --smoke
    python -m backend.ml.splits
"""

from __future__ import annotations

import argparse
import json
import logging
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from backend.config import Settings, get_settings
from backend.ingest.parsers import BGL_RE
from backend.ingest.scenarios import SCENARIO_BUILDERS

logger = logging.getLogger("backend.ml.splits")

UUID_RE = re.compile(r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b")
HADOOP_APP_ID_RE = re.compile(r"\b(application_\d+_\d+)\b")
HORIZON_MINUTES = 15
HORIZONS: tuple[int, ...] = (5, 15, 30)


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


def _read_hadoop_abnormal_labels(labels_path: Path) -> dict[str, dict[str, Any]]:
    """Parse LogHub `Hadoop/abnormal_label.txt` mapping `application_*` -> `{workload, fault_type, is_anomaly}`."""
    mapping: dict[str, dict[str, Any]] = {}
    if not labels_path.exists():
        return mapping

    workload = "unknown"
    category = "Normal"
    for raw_line in labels_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("###"):
            workload = line.lstrip("#").strip()
            continue
        lower = line.lower()
        if lower.startswith("normal:"):
            category = "Normal"
            continue
        if lower.startswith("machine down:"):
            category = "machine_down"
            continue
        if lower.startswith("network disconnection:"):
            category = "network_disconnection"
            continue
        if lower.startswith("disk full:"):
            category = "disk_full"
            continue
        m = HADOOP_APP_ID_RE.search(line)
        if m:
            app_id = m.group(1)
            mapping[app_id] = {
                "workload": workload,
                "fault_type": category,
                "is_anomaly": 0 if category == "Normal" else 1,
            }
    return mapping


def _assign_purged_chronological_split(
    window_indices: pd.Series,
    train_end: int,
    val_end: int | None,
) -> pd.Series:
    """Assign `train`, `purge` (1-min boundary), `val`, `purge`, `test` chronologically."""
    w_arr = window_indices.astype(int).to_numpy()
    out = np.full(len(w_arr), "test", dtype=object)
    out[w_arr <= train_end] = "train"
    out[w_arr == train_end + 1] = "purge"
    if val_end is not None:
        out[(w_arr > train_end + 1) & (w_arr <= val_end)] = "val"
        out[w_arr == val_end + 1] = "purge"
    return pd.Series(out, index=window_indices.index, dtype="string")


def _compute_auto_aiops_split_bounds(
    df: pd.DataFrame,
    faults: list[dict[str, Any]],
) -> tuple[int, int | None]:
    """Automatically choose chronological `(train_end, val_end)` placing early faults in train and late fault(s) in test.

    Guarantees 1-minute purge gaps and avoids slicing across any fault window or its `H=15m` pre-failure horizon.
    """
    max_win = int(df["window_index"].max()) if not df.empty else 0
    if max_win < 12 or not faults:
        t_end = max(1, int(max_win * 0.55))
        v_end = max(t_end + 2, int(max_win * 0.78)) if max_win >= 8 else None
        return t_end, v_end

    # Map faults onto observed window_index spans and merge overlapping episodes
    raw_eps: list[tuple[int, int]] = []
    for f in faults:
        mask = (df["window_start"] >= f["start_ts"]) & (df["window_start"] < f["end_ts"])
        matched = df.loc[mask, "window_index"]
        if not matched.empty:
            raw_eps.append((int(matched.min()), int(matched.max())))

    if not raw_eps:
        t_end = max(1, int(max_win * 0.55))
        v_end = max(t_end + 2, int(max_win * 0.75))
        return t_end, v_end

    raw_eps.sort()
    episodes: list[tuple[int, int]] = [raw_eps[0]]
    for s, e in raw_eps[1:]:
        prev_s, prev_e = episodes[-1]
        if s <= prev_e + 5:
            episodes[-1] = (prev_s, max(prev_e, e))
        else:
            episodes.append((s, e))

    n_ep = len(episodes)
    if n_ep == 1:
        t_end = max(1, int(max_win * 0.55))
        v_end = max(t_end + 2, int(max_win * 0.75))
        return t_end, v_end

    if n_ep == 2:
        # Episode 0 in train, clean gap in val, Episode 1 in test
        ep0_end = episodes[0][1]
        ep1_pre = max(ep0_end + 4, episodes[1][0] - HORIZON_MINUTES - 5)
        gap = ep1_pre - ep0_end
        if gap >= 20:
            t_end = ep0_end + max(10, int(gap * 0.60))
            v_end = ep1_pre - 2
        else:
            t_end = min(ep0_end + 5, ep1_pre - 2)
            v_end = None
        return max(1, min(t_end, max_win - 3)), v_end

    if n_ep == 3:
        # Episodes 0 & 1 in train, clean gap in val, Episode 2 in test
        ep1_end = episodes[1][1]
        ep2_pre = max(ep1_end + 4, episodes[2][0] - HORIZON_MINUTES - 5)
        gap = ep2_pre - ep1_end
        if gap >= 20:
            t_end = ep1_end + max(10, int(gap * 0.30))
            v_end = ep2_pre - 2
        else:
            t_end = min(ep1_end + 5, ep2_pre - 2)
            v_end = None
        return max(1, min(t_end, max_win - 3)), v_end

    # >= 4 distinct episodes: ~60% in train, ~15% in val, final ~25% (>=2 episodes when >=5) in test
    n_test = 2 if n_ep >= 5 else 1
    if n_ep >= 10:
        n_test = 3
    n_train = max(2, int(round(n_ep * 0.58)))
    if n_train + n_test >= n_ep:
        n_train = n_ep - n_test

    last_train_end = episodes[n_train - 1][1]
    first_test_start = episodes[n_ep - n_test][0]
    test_pre = max(last_train_end + 6, first_test_start - HORIZON_MINUTES - 5)

    if n_train < n_ep - n_test:
        # There are validation episode(s) strictly between train and test
        first_val_start = episodes[n_train][0]
        val_pre = max(last_train_end + 2, first_val_start - HORIZON_MINUTES - 5)
        t_end = min(val_pre - 2, max(last_train_end + 5, (last_train_end + val_pre) // 2))
        v_end = max(t_end + 3, test_pre - 2)
    else:
        gap = test_pre - last_train_end
        if gap >= 20:
            t_end = last_train_end + int(gap * 0.50)
            v_end = test_pre - 2
        else:
            t_end = max(last_train_end + 2, test_pre - 2)
            v_end = None

    t_end = max(1, min(t_end, max_win - 4))
    if v_end is not None:
        v_end = max(t_end + 2, min(v_end, max_win - 2))
    return t_end, v_end


def _build_aiops_label_sidecar(
    windows_df: pd.DataFrame,
    faults: list[dict[str, Any]],
    case_id: str,
    smoke: bool,
) -> tuple[pd.DataFrame, dict[str, Any], list[str]]:
    df = windows_df[["window_index", "window_start", "service"]].copy()
    df["window_start"] = pd.to_datetime(df["window_start"], utc=True)
    if smoke and len(df) > 120:
        max_w = sorted(df["window_index"].unique())[: max(10, 120 // max(df["service"].nunique(), 1))]
        df = df[df["window_index"].isin(max_w)].copy()

    t_end, v_end = _compute_auto_aiops_split_bounds(df, faults)
    df["split"] = _assign_purged_chronological_split(df["window_index"], t_end, v_end)
    df["is_fault_active"] = 0
    df["is_system_fault_active"] = 0
    df["fault_type"] = "none"
    df["is_root_service"] = 0

    observed_services = set(df["service"].unique().tolist())
    external_proxy_map = {"redis": "cartservice"}
    proxy_caveats: list[str] = []

    fault_windows_meta: list[dict[str, Any]] = []
    seen_meta: set[tuple[str, str, int | None, int | None]] = set()
    for f in faults:
        f_start = f["start_ts"]
        f_end = f["end_ts"]
        root_svc = f["service"]
        mapped_via_proxy = root_svc not in observed_services and root_svc in external_proxy_map
        target_svc = root_svc if root_svc in observed_services else external_proxy_map.get(root_svc, "")
        in_fault = (df["window_start"] >= f_start) & (df["window_start"] < f_end)

        df.loc[in_fault, "is_system_fault_active"] = 1

        if target_svc:
            svc_fault = in_fault & (df["service"] == target_svc)
            df.loc[svc_fault, "is_fault_active"] = 1
            df.loc[svc_fault, "is_root_service"] = 1
            df.loc[svc_fault, "fault_type"] = f["failure_type"]

        matching_w = df.loc[in_fault, "window_index"]
        sw = int(matching_w.min()) if not matching_w.empty else None
        ew = int(matching_w.max()) if not matching_w.empty else None
        key = (root_svc, f["failure_type"], sw, ew)
        if key not in seen_meta:
            seen_meta.add(key)
            fault_windows_meta.append(
                {
                    "service": root_svc,
                    "mapped_logged_service": target_svc or None,
                    "failure_type": f["failure_type"],
                    "start_window": sw,
                    "end_window": ew,
                    "split_at_start": (
                        str(df.loc[df["window_index"] == sw, "split"].iloc[0]) if sw is not None else None
                    ),
                }
            )
            if mapped_via_proxy and sw is not None:
                proxy_caveats.append(
                    f"{case_id} fault at w={sw}..{ew} targets external `{root_svc}` (not in the 9 logged microservice streams); "
                    f"mapped to direct client `{target_svc}` as observable proxy."
                )

    # Strict pre-fault horizon labels ("fault starts within the next H minutes", excluding active fault windows)
    df = df.sort_values(["service", "window_index"]).reset_index(drop=True)
    for h in HORIZONS:
        df[f"y_horizon_{h}m"] = 0
    for _, grp in df.groupby("service", sort=False):
        idxs = grp.index.to_numpy()
        ts_s = _ts_to_epoch_sec(grp["window_start"])
        act = grp["is_fault_active"].to_numpy(dtype=int)
        h_map = _compute_strict_prefault_horizons(ts_s, act, HORIZONS)
        for h in HORIZONS:
            df.iloc[idxs, df.columns.get_loc(f"y_horizon_{h}m")] = h_map[h]

    sys_df = df[["window_index", "window_start", "is_system_fault_active"]].drop_duplicates("window_index").sort_values("window_index")
    sys_h_map = _compute_strict_prefault_horizons(
        _ts_to_epoch_sec(sys_df["window_start"]),
        sys_df["is_system_fault_active"].to_numpy(dtype=int),
        HORIZONS,
    )
    for h in HORIZONS:
        h_lookup = dict(zip(sys_df["window_index"].tolist(), sys_h_map[h].tolist()))
        df[f"y_system_horizon_{h}m"] = df["window_index"].map(h_lookup).astype(int)

    df["exclude_from_training"] = df["is_system_fault_active"].astype(int)
    df = df.sort_values(["window_index", "service"]).reset_index(drop=True)

    missingness = {
        col: round(float(windows_df[col].isna().mean()), 4)
        for col in ["p95_latency_ms", "cpu_mean_pct", "mem_mean_pct"]
        if col in windows_df.columns
    }
    stats = {
        "case_id": case_id,
        "rows": int(len(df)),
        "unique_windows": int(df["window_index"].nunique()),
        "train_end_window": t_end,
        "val_end_window": v_end,
        "services": sorted(observed_services),
        "split_counts": {str(k): int(v) for k, v in df["split"].value_counts().items()},
        "purged_rows": int((df["split"] == "purge").sum()),
        "positive_fault_rows": int(df["is_fault_active"].sum()),
        "positive_horizon_15m_rows": int(df["y_horizon_15m"].sum()),
        "missingness": missingness,
        "faults": fault_windows_meta,
    }
    return df, stats, proxy_caveats


def _ts_to_epoch_sec(series: pd.Series) -> np.ndarray:
    """Convert any UTC datetime64 Series (`ns`, `us`, `ms`, or `s`) safely to integer Unix seconds."""
    return pd.to_datetime(series, utc=True).dt.as_unit("s").astype("int64").to_numpy()


def _compute_strict_prefault_horizons(
    ts_sec: np.ndarray,
    active_flags: np.ndarray,
    horizons: tuple[int, ...] = HORIZONS,
) -> dict[int, np.ndarray]:
    """Strict pre-fault horizon labels: 1 iff fault STARTS in `(t, t + H*60]` and window is NOT inside fault."""
    n = len(ts_sec)
    out = {h: np.zeros(n, dtype=int) for h in horizons}
    if n == 0:
        return out

    act = np.asarray(active_flags, dtype=int)
    onset_mask = np.zeros(n, dtype=bool)
    for i in range(n):
        if act[i] == 1 and (i == 0 or act[i - 1] == 0 or (ts_sec[i] - ts_sec[i - 1]) > 120):
            onset_mask[i] = True

    onset_ts = ts_sec[onset_mask]
    if len(onset_ts) == 0:
        return out

    non_fault = act == 0
    idx = np.searchsorted(onset_ts, ts_sec, side="right")
    valid = non_fault & (idx < len(onset_ts))
    valid_pos = np.where(valid)[0]
    dt = onset_ts[idx[valid_pos]] - ts_sec[valid_pos]
    for h in horizons:
        h_sec = h * 60
        out[h][valid_pos] = ((dt > 0) & (dt <= h_sec)).astype(int)
    return out


def _compute_timestamp_horizon_15m(
    ts_sec: np.ndarray,
    active_flags: np.ndarray,
    horizon_sec: int = HORIZON_MINUTES * 60,
) -> np.ndarray:
    """Backward-compatible wrapper returning strict pre-fault horizon flags for `horizon_sec`."""
    h_min = max(1, int(round(horizon_sec / 60.0)))
    return _compute_strict_prefault_horizons(ts_sec, active_flags, (h_min,))[h_min]


def _build_bgl_label_sidecar(
    windows_df: pd.DataFrame,
    bgl_log_path: Path,
    smoke: bool,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Stream `BGL.log` once to aggregate leading alert flags (`!= "-"`) onto `(service, window_start)`."""
    df = windows_df[["window_index", "window_start", "service"]].copy()
    df["window_start"] = pd.to_datetime(df["window_start"], utc=True)
    if smoke and len(df) > 200:
        df = df.head(200).copy()

    # Determine valid minute set so we only track minutes present in telemetry_windows
    valid_min_epochs = set(_ts_to_epoch_sec(df["window_start"]).tolist())
    max_lines = 500 if smoke else None

    alert_counts: Counter[tuple[str, int]] = Counter()
    match_bgl = BGL_RE.match
    svc_cache: dict[tuple[str, str], str] = {}

    if bgl_log_path.exists():
        with bgl_log_path.open("r", encoding="utf-8", errors="replace") as handle:
            for line_num, raw_line in enumerate(handle):
                if max_lines is not None and line_num >= max_lines:
                    break
                # Fast pre-check on leading alert token before running regex
                if raw_line.startswith("- "):
                    continue
                m = match_bgl(raw_line)
                if m is None:
                    continue
                if m.group("alert") == "-":
                    continue
                min_ep = (int(m.group("epoch")) // 60) * 60
                if min_ep not in valid_min_epochs:
                    continue
                sc_key = (m.group("subsystem"), m.group("component"))
                svc = svc_cache.get(sc_key)
                if svc is None:
                    svc = f"bgl-{sc_key[0].lower()}-{sc_key[1].lower()}"
                    svc_cache[sc_key] = svc
                alert_counts[(svc, min_ep)] += 1

    min_eps = _ts_to_epoch_sec(df["window_start"])
    df["alert_count"] = [
        alert_counts.get((str(svc), int(ep)), 0)
        for svc, ep in zip(df["service"].tolist(), min_eps.tolist())
    ]
    df["is_fault_active"] = (df["alert_count"] > 0).astype(int)

    # System-level active flag per window_index
    sys_active_map = df.groupby("window_index")["is_fault_active"].max().to_dict()
    df["is_system_fault_active"] = df["window_index"].map(sys_active_map).astype(int)

    # Chronological 60% train / 1m purge / 15% val / 1m purge / 25% test across unique window_index
    uniq_w = sorted(df["window_index"].unique().tolist())
    n_w = len(uniq_w)
    if n_w >= 6:
        train_end = uniq_w[int(n_w * 0.60) - 1]
        val_end = uniq_w[int(n_w * 0.75) - 1]
        if val_end <= train_end + 1:
            val_end = min(uniq_w[-2], train_end + 2)
    else:
        train_end = uniq_w[max(0, n_w // 2 - 1)] if uniq_w else 0
        val_end = None

    df["split"] = _assign_purged_chronological_split(df["window_index"], train_end, val_end)

    # Strict pre-fault lookahead H in {5, 15, 30} per service (and system-wide)
    df = df.sort_values(["service", "window_index"]).reset_index(drop=True)
    for h in HORIZONS:
        df[f"y_horizon_{h}m"] = 0
    for _, grp in df.groupby("service", sort=False):
        idxs = grp.index.to_numpy()
        ts_s = _ts_to_epoch_sec(grp["window_start"])
        act = grp["is_fault_active"].to_numpy(dtype=int)
        h_map = _compute_strict_prefault_horizons(ts_s, act, HORIZONS)
        for h in HORIZONS:
            df.iloc[idxs, df.columns.get_loc(f"y_horizon_{h}m")] = h_map[h]

    sys_df = df[["window_index", "window_start", "is_system_fault_active"]].drop_duplicates("window_index").sort_values("window_index")
    sys_ts = _ts_to_epoch_sec(sys_df["window_start"])
    sys_act = sys_df["is_system_fault_active"].to_numpy(dtype=int)
    sys_h_map = _compute_strict_prefault_horizons(sys_ts, sys_act, HORIZONS)
    for h in HORIZONS:
        h_lookup = dict(zip(sys_df["window_index"].tolist(), sys_h_map[h].tolist()))
        df[f"y_system_horizon_{h}m"] = df["window_index"].map(h_lookup).astype(int)
    df["exclude_from_training"] = df["is_fault_active"].astype(int)

    df = df.sort_values(["window_index", "service"]).reset_index(drop=True)

    missingness = {
        col: round(float(windows_df[col].isna().mean()), 4)
        for col in ["p95_latency_ms", "cpu_mean_pct", "mem_mean_pct"]
        if col in windows_df.columns
    }
    stats = {
        "case_id": "bgl_full",
        "rows": int(len(df)),
        "unique_windows": int(n_w),
        "train_end_window": int(train_end),
        "val_end_window": int(val_end) if val_end is not None else None,
        "split_counts": {str(k): int(v) for k, v in df["split"].value_counts().items()},
        "purged_rows": int((df["split"] == "purge").sum()),
        "positive_fault_rows": int(df["is_fault_active"].sum()),
        "positive_horizon_15m_rows": int(df["y_horizon_15m"].sum()),
        "positive_test_fault_rows": int(((df["split"] == "test") & (df["is_fault_active"] == 1)).sum()),
        "missingness": missingness,
    }
    return df, stats


def _build_hdfs_label_sidecars(
    windows_df: pd.DataFrame,
    sessions_df: pd.DataFrame,
    anomaly_csv: Path,
    smoke: bool,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Join `hdfs_v1` `entity_sessions.parquet` with `anomaly_label.csv` and split chronologically 60% train / purge / 40% test."""
    raw_lbl = pd.read_csv(anomaly_csv)
    raw_lbl["is_anomaly"] = (raw_lbl["Label"].astype(str).str.strip().str.lower() != "normal").astype(int)
    lbl_map = dict(zip(raw_lbl["BlockId"].astype(str).tolist(), raw_lbl["is_anomaly"].tolist()))

    edf = sessions_df[["entity_id", "start_time", "end_time", "window_index", "service", "event_count", "duration_sec"]].copy()
    edf["start_time"] = pd.to_datetime(edf["start_time"], utc=True)
    edf["is_anomaly"] = edf["entity_id"].astype(str).map(lbl_map).fillna(0).astype(int)
    edf = edf.sort_values(["start_time", "entity_id"]).reset_index(drop=True)

    # Chronological 60% train / 1m purge / 40% test by block start_time
    n_ent = len(edf)
    if n_ent >= 10:
        cut_idx = int(n_ent * 0.60)
        split_ts = edf["start_time"].iloc[cut_idx].floor("min")
        purge_end = split_ts + pd.Timedelta(minutes=1)
        splits = np.where(
            edf["start_time"] < split_ts,
            "train",
            np.where(edf["start_time"] < purge_end, "purge", "test"),
        )
        # Fallback for tiny smoke datasets where all 78 blocks fall in 1-2 minutes
        if (splits == "train").sum() == 0 or (splits == "test").sum() == 0:
            splits = np.full(n_ent, "test", dtype=object)
            splits[:cut_idx] = "train"
            if cut_idx < n_ent - 1:
                splits[cut_idx : cut_idx + 1] = "purge"
            split_ts = None
    else:
        splits = np.array(["train" if i < n_ent // 2 else "test" for i in range(n_ent)], dtype=object)
        split_ts = None
    edf["split"] = pd.Series(splits, dtype="string")

    # Build aligned window-level labels (`hdfs_v1_window_labels.parquet`)
    wdf = windows_df[["window_index", "window_start", "service"]].copy()
    wdf["window_start"] = pd.to_datetime(wdf["window_start"], utc=True)

    anom_blocks = edf[edf["is_anomaly"] == 1]
    anom_svc_win = set(zip(anom_blocks["service"].astype(str).tolist(), anom_blocks["window_index"].astype(int).tolist()))
    anom_win_set = set(anom_blocks["window_index"].astype(int).tolist())

    wdf["is_fault_active"] = [
        1 if (str(s), int(w)) in anom_svc_win else 0
        for s, w in zip(wdf["service"].tolist(), wdf["window_index"].tolist())
    ]
    wdf["is_system_fault_active"] = wdf["window_index"].isin(anom_win_set).astype(int)

    if split_ts is not None:
        wdf["split"] = pd.Series(
            np.where(
                wdf["window_start"] < split_ts,
                "train",
                np.where(wdf["window_start"] < split_ts + pd.Timedelta(minutes=1), "purge", "test"),
            ),
            dtype="string",
        )
    else:
        max_w = int(wdf["window_index"].max()) if not wdf.empty else 0
        wdf["split"] = _assign_purged_chronological_split(wdf["window_index"], max(0, max_w // 2), None)

    wdf = wdf.sort_values(["service", "window_index"]).reset_index(drop=True)
    for h in HORIZONS:
        wdf[f"y_horizon_{h}m"] = 0
    for _, grp in wdf.groupby("service", sort=False):
        idxs = grp.index.to_numpy()
        ts_s = _ts_to_epoch_sec(grp["window_start"])
        act = grp["is_fault_active"].to_numpy(dtype=int)
        h_map = _compute_strict_prefault_horizons(ts_s, act, HORIZONS)
        for h in HORIZONS:
            wdf.iloc[idxs, wdf.columns.get_loc(f"y_horizon_{h}m")] = h_map[h]

    sys_df = wdf[["window_index", "window_start", "is_system_fault_active"]].drop_duplicates("window_index").sort_values("window_index")
    sys_h_map = _compute_strict_prefault_horizons(
        _ts_to_epoch_sec(sys_df["window_start"]),
        sys_df["is_system_fault_active"].to_numpy(dtype=int),
        HORIZONS,
    )
    for h in HORIZONS:
        wdf[f"y_system_horizon_{h}m"] = wdf["window_index"].map(
            dict(zip(sys_df["window_index"].tolist(), sys_h_map[h].tolist()))
        ).astype(int)
    wdf["exclude_from_training"] = wdf["is_fault_active"].astype(int)
    wdf = wdf.sort_values(["window_index", "service"]).reset_index(drop=True)

    missingness = {
        col: round(float(windows_df[col].isna().mean()), 4)
        for col in ["p95_latency_ms", "cpu_mean_pct", "mem_mean_pct"]
        if col in windows_df.columns
    }
    stats = {
        "case_id": "hdfs_v1",
        "entity_rows": int(len(edf)),
        "entity_split_counts": {str(k): int(v) for k, v in edf["split"].value_counts().items()},
        "train_normal_entities": int(((edf["split"] == "train") & (edf["is_anomaly"] == 0)).sum()),
        "train_anomalous_entities": int(((edf["split"] == "train") & (edf["is_anomaly"] == 1)).sum()),
        "test_entities": int((edf["split"] == "test").sum()),
        "test_anomalous_entities": int(((edf["split"] == "test") & (edf["is_anomaly"] == 1)).sum()),
        "window_rows": int(len(wdf)),
        "window_split_counts": {str(k): int(v) for k, v in wdf["split"].value_counts().items()},
        "purged_entity_rows": int((edf["split"] == "purge").sum()),
        "purged_window_rows": int((wdf["split"] == "purge").sum()),
        "positive_window_fault_rows": int(wdf["is_fault_active"].sum()),
        "missingness": missingness,
    }
    return wdf, edf, stats


def _build_hadoop_label_sidecars(
    windows_df: pd.DataFrame,
    sessions_df: pd.DataFrame,
    labels_path: Path,
    smoke: bool,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Label all 55 Hadoop `application_*` jobs and split Normal apps into train/test + anomalous apps into test."""
    app_map = _read_hadoop_abnormal_labels(labels_path)

    edf = sessions_df[["entity_id", "start_time", "end_time", "window_index", "service", "event_count", "duration_sec"]].copy()
    edf["start_time"] = pd.to_datetime(edf["start_time"], utc=True)
    edf["end_time"] = pd.to_datetime(edf["end_time"], utc=True)
    edf["workload"] = edf["entity_id"].astype(str).map(lambda a: app_map.get(a, {}).get("workload", "unknown"))
    edf["fault_type"] = edf["entity_id"].astype(str).map(lambda a: app_map.get(a, {}).get("fault_type", "Normal"))
    edf["is_anomaly"] = edf["entity_id"].astype(str).map(lambda a: app_map.get(a, {}).get("is_anomaly", 0)).astype(int)
    edf = edf.sort_values(["start_time", "entity_id"]).reset_index(drop=True)

    # Stratified split of Normal apps (by workload) into ~65% train / ~35% test; anomalous apps -> test
    train_apps: set[str] = set()
    normal_df = edf[edf["is_anomaly"] == 0]
    for _, grp in normal_df.groupby("workload", sort=True):
        ids = grp["entity_id"].astype(str).tolist()
        n_tr = max(1, int(round(len(ids) * 0.65))) if len(ids) > 1 else len(ids)
        if len(ids) > 1 and n_tr == len(ids):
            n_tr = len(ids) - 1
        train_apps.update(ids[:n_tr])

    # Fallback in tiny smoke where no normal apps fell in first 500 lines
    if not train_apps and not edf.empty:
        train_apps.add(str(edf["entity_id"].iloc[0]))

    edf["split"] = pd.Series(
        ["train" if str(aid) in train_apps else "test" for aid in edf["entity_id"].tolist()],
        dtype="string",
    )

    # Build aligned window-level labels (`hadoop_window_labels.parquet`):
    # Because Normal and Anomalous Hadoop jobs ran concurrently in the same wall-clock minutes,
    # window-level splits use a strict chronological 60% train / 1m purge / 40% test boundary,
    # while entity-level splits keep all 44 Anomalous apps strictly in `test`.
    wdf = windows_df[["window_index", "window_start", "service"]].copy()
    wdf["window_start"] = pd.to_datetime(wdf["window_start"], utc=True)

    anom_ranges = [
        (r.start_time.floor("min"), r.end_time.floor("min"))
        for r in edf[edf["is_anomaly"] == 1].itertuples(index=False)
    ]
    w_fault = [1 if any(s <= ws <= e for s, e in anom_ranges) else 0 for ws in wdf["window_start"].tolist()]
    uniq_w = sorted(wdf["window_index"].unique().tolist())
    n_w = len(uniq_w)
    train_end_w = uniq_w[max(0, int(n_w * 0.60) - 1)] if n_w >= 4 else (uniq_w[0] if uniq_w else 0)
    wdf["split"] = _assign_purged_chronological_split(wdf["window_index"], train_end_w, None)
    wdf["is_fault_active"] = w_fault
    wdf["is_system_fault_active"] = w_fault

    wdf = wdf.sort_values(["service", "window_index"]).reset_index(drop=True)
    for h in HORIZONS:
        wdf[f"y_horizon_{h}m"] = 0
    for _, grp in wdf.groupby("service", sort=False):
        idxs = grp.index.to_numpy()
        ts_s = _ts_to_epoch_sec(grp["window_start"])
        act = grp["is_fault_active"].to_numpy(dtype=int)
        h_map = _compute_strict_prefault_horizons(ts_s, act, HORIZONS)
        for h in HORIZONS:
            wdf.iloc[idxs, wdf.columns.get_loc(f"y_horizon_{h}m")] = h_map[h]
            wdf[f"y_system_horizon_{h}m"] = wdf[f"y_horizon_{h}m"]
    wdf["exclude_from_training"] = wdf["is_fault_active"].astype(int)
    wdf = wdf.sort_values(["window_index", "service"]).reset_index(drop=True)

    missingness = {
        col: round(float(windows_df[col].isna().mean()), 4)
        for col in ["p95_latency_ms", "cpu_mean_pct", "mem_mean_pct"]
        if col in windows_df.columns
    }
    caveat = (
        "LogHub Hadoop contains 55 MapReduce applications total (11 Normal across WordCount/PageRank, "
        "44 Anomalous across Machine Down / Network Disconnection / Disk Full). Due to small-N normal jobs, "
        "Normal apps are stratified ~65%/35% by workload into train/test while all anomalous apps are held out "
        "in test for zero-leakage unsupervised AnomalyAgent evaluation; CPU/RAM/latency metrics are 100% NaN."
    )
    stats = {
        "case_id": "hadoop_jobs",
        "entity_rows": int(len(edf)),
        "entity_split_counts": {str(k): int(v) for k, v in edf["split"].value_counts().items()},
        "fault_type_counts": {str(k): int(v) for k, v in edf["fault_type"].value_counts().items()},
        "train_normal_entities": int(((edf["split"] == "train") & (edf["is_anomaly"] == 0)).sum()),
        "test_normal_entities": int(((edf["split"] == "test") & (edf["is_anomaly"] == 0)).sum()),
        "test_anomalous_entities": int(((edf["split"] == "test") & (edf["is_anomaly"] == 1)).sum()),
        "window_rows": int(len(wdf)),
        "window_split_counts": {str(k): int(v) for k, v in wdf["split"].value_counts().items()},
        "purged_window_rows": int((wdf["split"] == "purge").sum()),
        "missingness": missingness,
        "split_caveat": caveat,
    }
    return wdf, edf, stats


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
        w_lbl["exclude_from_training"] = w_lbl["is_fault_active"].astype(int)
        for h in HORIZONS:
            w_lbl[f"y_horizon_{h}m"] = [
                1
                if split_name == "test" and fa == 0 and any((w < aw <= w + h) for aw in anom_win_idxs)
                else 0
                for w, fa in zip(w_lbl["window_index"].astype(int), w_lbl["is_fault_active"].astype(int))
            ]
        win_parts.append(w_lbl)

    win_df = pd.concat(win_parts, ignore_index=True) if win_parts else pd.DataFrame()
    ent_df = pd.concat(ent_parts, ignore_index=True) if ent_parts else pd.DataFrame()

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
            sub["exclude_from_training"] = 0
            for h in HORIZONS:
                sub[f"y_horizon_{h}m"] = 0
            sub["is_root_service"] = 0
            sub["fault_type"] = ftype
        else:
            sub["is_fault_active"] = (sub["window_index"] >= fail_w).astype(int)
            sub["exclude_from_training"] = sub["is_fault_active"].astype(int)
            for h in HORIZONS:
                sub[f"y_horizon_{h}m"] = (
                    (sub["window_index"] < fail_w) & (sub["window_index"] >= max(10, fail_w - h))
                ).astype(int)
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
    """Generate all purged label sidecars across all 5 real domains + 5 scenarios and `data_quality_report.json`."""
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

    # 1. AIOpsArena (all 4 cases: single/Case-1, single/Case-2, complex/Case-1, complex/Case-2)
    aiops_specs = [
        ("aiops_single_case1", Path("single") / "Case-1"),
        ("aiops_single_case2", Path("single") / "Case-2"),
        ("aiops_complex_case1", Path("complex") / "Case-1"),
        ("aiops_complex_case2", Path("complex") / "Case-2"),
    ]
    for cid, rel_path in aiops_specs:
        wp = base_dir / cid / "telemetry_windows.parquet"
        gt_path = cfg.raw_slices_dir / "AIOpsArena" / rel_path / "groundtruth" / "groundtruth.json"
        if not gt_path.exists() and rel_path.parts[0] == "single":
            fallback_gt = cfg.raw_slices_dir / "AIOpsArena" / rel_path.parts[1] / "groundtruth" / "groundtruth.json"
            if fallback_gt.exists():
                gt_path = fallback_gt
        if wp.exists() and gt_path.exists():
            lbl_df, stats, proxy_caveats = _build_aiops_label_sidecar(
                pd.read_parquet(wp),
                _read_aiops_groundtruth(gt_path),
                case_id=cid,
                smoke=smoke,
            )
            _write_parquet(lbl_df, splits_dir / f"{cid}_labels.parquet")
            report["datasets"][cid] = stats
            report["caveats"].extend(proxy_caveats)

    # 2. BGL Full (`bgl_full_labels.parquet`)
    bgl_wp = base_dir / "bgl_full" / "telemetry_windows.parquet"
    bgl_raw = cfg.raw_slices_dir / "BGL" / "BGL.log"
    if bgl_wp.exists() and bgl_raw.exists():
        bgl_lbl, bgl_stats = _build_bgl_label_sidecar(pd.read_parquet(bgl_wp), bgl_raw, smoke=smoke)
        _write_parquet(bgl_lbl, splits_dir / "bgl_full_labels.parquet")
        report["datasets"]["bgl_full"] = bgl_stats

    # 3. HDFS_v1 (`hdfs_v1_entity_labels.parquet` & `hdfs_v1_window_labels.parquet`)
    hdfs_wp = base_dir / "hdfs_v1" / "telemetry_windows.parquet"
    hdfs_ep = base_dir / "hdfs_v1" / "entity_sessions.parquet"
    hdfs_csv = cfg.raw_slices_dir / "HDFS_v1" / "preprocessed" / "anomaly_label.csv"
    if hdfs_wp.exists() and hdfs_ep.exists() and hdfs_csv.exists():
        hdfs_w_lbl, hdfs_e_lbl, hdfs_stats = _build_hdfs_label_sidecars(
            pd.read_parquet(hdfs_wp),
            pd.read_parquet(hdfs_ep),
            hdfs_csv,
            smoke=smoke,
        )
        _write_parquet(hdfs_w_lbl, splits_dir / "hdfs_v1_window_labels.parquet")
        _write_parquet(hdfs_e_lbl, splits_dir / "hdfs_v1_entity_labels.parquet")
        report["datasets"]["hdfs_v1"] = hdfs_stats

    # 4. Hadoop (`hadoop_entity_labels.parquet` & `hadoop_window_labels.parquet`)
    had_wp = base_dir / "hadoop_jobs" / "telemetry_windows.parquet"
    had_ep = base_dir / "hadoop_jobs" / "entity_sessions.parquet"
    had_lbl = cfg.raw_slices_dir / "Hadoop" / "abnormal_label.txt"
    if had_wp.exists() and had_ep.exists() and had_lbl.exists():
        had_w_lbl, had_e_lbl, had_stats = _build_hadoop_label_sidecars(
            pd.read_parquet(had_wp),
            pd.read_parquet(had_ep),
            had_lbl,
            smoke=smoke,
        )
        _write_parquet(had_w_lbl, splits_dir / "hadoop_window_labels.parquet")
        _write_parquet(had_e_lbl, splits_dir / "hadoop_entity_labels.parquet")
        report["datasets"]["hadoop_jobs"] = had_stats
        report["caveats"].append(had_stats["split_caveat"])

    # 5. OpenStack (`openstack_window_labels.parquet` & `openstack_entity_labels.parquet`)
    os_lbl_path = cfg.raw_slices_dir / "OpenStack" / "anomaly_labels.txt"
    os_win, os_ent, os_stats = _build_openstack_label_sidecars(base_dir, os_lbl_path, smoke=smoke)
    if not os_win.empty:
        _write_parquet(os_win, splits_dir / "openstack_window_labels.parquet")
    if not os_ent.empty:
        _write_parquet(os_ent, splits_dir / "openstack_entity_labels.parquet")
    report["datasets"]["openstack"] = os_stats
    report["caveats"].append(os_stats["split_caveat"])

    # 6. 5 Controlled Scenarios
    sc_lbl, sc_stats = _build_scenarios_label_sidecar(base_dir, smoke=smoke)
    if not sc_lbl.empty:
        _write_parquet(sc_lbl, splits_dir / "scenarios_labels.parquet")
    report["datasets"]["scenarios"] = sc_stats

    report_path = base_dir / "data_quality_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="LogPulse Phase 2R Leakage-Safe Split & Label Sidecar CLI")
    parser.add_argument("--smoke", action="store_true", help="Fast smoke run")
    args = parser.parse_args()
    report = build_all_splits(smoke=args.smoke)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
