"""Agent 4: Enhanced Multi-Horizon LightGBM Failure Predictor + Calibration + Threshold-Crossing TTF + Grouped TreeSHAP.

Key design guarantees:
- Native `NaN` handling in LightGBM allows one unified model structure across OpenStack (no CPU/RAM)
  and AIOpsArena/scenarios (full metrics).
- Ablatable named feature groups: `base`, `trend`, `ewma`, `novelty`, `volume`, `silence`, `neighbor`.
- Strict multi-horizon targets `H in {5, 15, 30}` ("fault starts within next H minutes", excluding active fault windows).
- Chronological Platt/Isotonic calibration + precision/FAP-targeted thresholds + k-of-n hysteresis/cooldown alert state machine.
- Per-metric threshold-crossing TTF (`low` / `expected` / `high` range, or `"no trend"` when already faulted or flat),
  incorporating damped Holt (`phi=0.85`) and OLS slope bounds.
- Exact Shapley feature attributions via `booster_.predict(X, pred_contrib=True)` in <1 ms (zero `shap`/`numba`)
  plus human-readable grouped SHAP attributions (`shap_groups`).
- SHA-256 weight verification (`models/v2/sha256sums.txt`) with graceful analytical fallback.
"""

from __future__ import annotations

import hashlib
import logging
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from backend.agents.correlation import CorrelationAgent
from backend.schemas import (
    AnomalyFinding,
    CorrelationResult,
    FailurePrediction,
    RiskLevel,
    ShapDriver,
    ShapGroupImpact,
)

logger = logging.getLogger(__name__)

HORIZONS: tuple[int, ...] = (5, 15, 30)

# Ablatable named feature groups (preserves all 20 original feature names + enhanced causal features)
FEATURE_GROUPS: dict[str, list[tuple[str, str]]] = {
    "base": [
        ("error_rate", "Error Rate"),
        ("warn_rate", "Warning Rate"),
        ("timeout_or_restart_count", "Timeout / Restart Count"),
        ("p95_latency_ms", "p95 Latency (ms)"),
        ("cpu_mean_pct", "CPU Usage (%)"),
        ("mem_mean_pct", "Memory Usage (%)"),
        ("anomaly_score", "Agent 2 Anomaly Score"),
        ("ch1_metric_score", "Metric / Silence Channel"),
        ("ch2_iforest_score", "IsolationForest Channel"),
        ("ch3_sequence_score", "Markov Sequence Channel"),
    ],
    "trend": [
        ("error_rate_delta_3m", "3m Error Rate Slope"),
        ("latency_delta_3m", "3m Latency Drift (ms)"),
        ("mem_delta_5m", "5m Memory Slope (%)"),
        ("cpu_delta_5m", "5m CPU Slope (%)"),
        ("error_rate_accel_3m", "Error Rate Acceleration"),
        ("latency_accel_3m", "Latency Acceleration"),
        ("mem_accel_5m", "Memory Acceleration"),
        ("cpu_accel_5m", "CPU Acceleration"),
    ],
    "ewma": [
        ("error_rate_ewma_ratio", "Error Rate EWMA Ratio (3m/15m)"),
        ("latency_ewma_ratio", "Latency EWMA Ratio (3m/15m)"),
        ("cpu_ewma_ratio", "CPU EWMA Ratio (3m/15m)"),
        ("mem_ewma_ratio", "Memory EWMA Ratio (3m/15m)"),
    ],
    "novelty": [
        ("template_entropy", "Template Entropy"),
        ("unseen_template_count", "Unseen Log Templates"),
        ("unseen_template_rate", "New Template Rate (/log)"),
        ("error_template_share", "Error & Timeout Log Share"),
    ],
    "volume": [
        ("log_volume_zscore", "Log Volume Rolling Z-Score"),
        ("log_volume_tod_ratio", "Log Volume vs Baseline Ratio"),
    ],
    "silence": [
        ("heartbeat_missing", "Heartbeat Silence Flag"),
        ("consecutive_silent_mins", "Consecutive Silent Mins"),
        ("mins_since_last_log", "Minutes Since Last Log"),
    ],
    "neighbor": [
        ("max_upstream_anomaly", "Upstream Causal Anomaly"),
        ("max_downstream_anomaly", "Downstream Causal Anomaly"),
        ("affected_neighbor_count", "Affected Neighbor Count"),
    ],
}

ABLATION_GROUP_ORDER: tuple[str, ...] = ("trend", "ewma", "novelty", "volume", "silence", "neighbor")

PREDICTOR_FEATURES: list[tuple[str, str]] = [
    item for grp_items in FEATURE_GROUPS.values() for item in grp_items
]
FEATURE_NAMES: list[str] = [f for f, _ in PREDICTOR_FEATURES]
DISPLAY_NAMES: dict[str, str] = dict(PREDICTOR_FEATURES)
FEATURE_TO_GROUP: dict[str, str] = {
    fname: grp_name
    for grp_name, items in FEATURE_GROUPS.items()
    for fname, _ in items
}

# Fine-grained human-readable SHAP group mapping for operator UI
SHAP_HUMAN_GROUP: dict[str, str] = {
    "error_rate": "Error & Timeout Signals",
    "warn_rate": "Error & Timeout Signals",
    "timeout_or_restart_count": "Error & Timeout Signals",
    "error_template_share": "Error & Timeout Signals",
    "p95_latency_ms": "Resource & Latency Saturation",
    "cpu_mean_pct": "Resource & Latency Saturation",
    "mem_mean_pct": "Resource & Latency Saturation",
    "anomaly_score": "Anomaly Channels (Agent 2)",
    "ch1_metric_score": "Anomaly Channels (Agent 2)",
    "ch2_iforest_score": "Anomaly Channels (Agent 2)",
    "ch3_sequence_score": "Anomaly Channels (Agent 2)",
    "error_rate_delta_3m": "Error & Metric Trends",
    "latency_delta_3m": "Error & Metric Trends",
    "mem_delta_5m": "Error & Metric Trends",
    "cpu_delta_5m": "Error & Metric Trends",
    "error_rate_accel_3m": "Error & Metric Trends",
    "latency_accel_3m": "Error & Metric Trends",
    "mem_accel_5m": "Error & Metric Trends",
    "cpu_accel_5m": "Error & Metric Trends",
    "error_rate_ewma_ratio": "Short vs Long EWMA Drift",
    "latency_ewma_ratio": "Short vs Long EWMA Drift",
    "cpu_ewma_ratio": "Short vs Long EWMA Drift",
    "mem_ewma_ratio": "Short vs Long EWMA Drift",
    "template_entropy": "Log Novelty & Templates",
    "unseen_template_count": "Log Novelty & Templates",
    "unseen_template_rate": "Log Novelty & Templates",
    "log_volume_zscore": "Volume Baseline Shift",
    "log_volume_tod_ratio": "Volume Baseline Shift",
    "heartbeat_missing": "Heartbeat Silence",
    "consecutive_silent_mins": "Heartbeat Silence",
    "mins_since_last_log": "Heartbeat Silence",
    "max_upstream_anomaly": "Neighbor & Causal Impact",
    "max_downstream_anomaly": "Neighbor & Causal Impact",
    "affected_neighbor_count": "Neighbor & Causal Impact",
}

# Saturation/SLO limits and minimum meaningful per-minute slopes for threshold-crossing TTF
TTF_SLO_TARGETS: list[tuple[str, float, float]] = [
    ("mem_mean_pct", 100.0, 0.35),
    ("cpu_mean_pct", 98.0, 0.60),
    ("error_rate", 0.50, 0.008),
    ("p95_latency_ms", 1000.0, 8.0),
]

# Legacy alias preserved for external imports
HOLT_TARGETS = TTF_SLO_TARGETS


@dataclass(frozen=True)
class TTFForecast:
    """Per-metric threshold-crossing Time-to-Failure forecast range."""

    expected_minutes: float | None
    low_minutes: float | None
    high_minutes: float | None
    metric: str | None
    status: str  # "trending" or "no trend"


def compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_model_checksum(model_path: Path, checksum_file: Path | None = None) -> bool:
    """Verify `model_path` against `sha256sums.txt` in the same directory."""
    if not model_path.exists():
        return False
    sums_path = checksum_file or (model_path.parent / "sha256sums.txt")
    if not sums_path.exists():
        return False
    expected: str | None = None
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) >= 2 and parts[1].lstrip("*") == model_path.name:
            expected = parts[0].lower()
            break
    if not expected:
        return False
    actual = compute_file_sha256(model_path).lower()
    return actual == expected


def risk_level_from_probability(
    prob: float,
    high_threshold: float = 0.70,
    medium_threshold: float = 0.40,
) -> RiskLevel:
    if prob >= high_threshold:
        return "High"
    if prob >= medium_threshold:
        return "Medium"
    return "Low"


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute binned Expected Calibration Error (ECE) in `[0, 1]`."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_prob, dtype=float)
    if len(yt) == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (yp >= lo) & (yp <= hi if i == n_bins - 1 else yp < hi)
        if np.any(mask):
            acc = float(np.mean(yt[mask]))
            conf = float(np.mean(yp[mask]))
            ece += (float(np.sum(mask)) / len(yt)) * abs(acc - conf)
    return round(float(ece), 4)


def _damped_holt_crossing(
    series: np.ndarray,
    threshold: float,
    min_slope: float,
    alpha: float = 0.5,
    beta: float = 0.3,
    phi: float = 0.85,
    max_horizon: int = 60,
) -> float | None:
    """Estimate damped Holt linear trend threshold crossing time in minutes."""
    if len(series) < 3 or series[-1] >= threshold:
        return None
    level = float(series[0])
    trend = float(series[1] - series[0])
    for y in series[1:]:
        prev_level = level
        level = alpha * float(y) + (1.0 - alpha) * (prev_level + phi * trend)
        trend = beta * (level - prev_level) + (1.0 - beta) * phi * trend
    if trend < min_slope:
        return None
    cum_phi = 0.0
    for h in range(1, max_horizon + 1):
        cum_phi += phi ** h
        forecast = level + trend * cum_phi
        if forecast >= threshold:
            prev_f = level + trend * (cum_phi - phi ** h)
            frac = (threshold - prev_f) / max(forecast - prev_f, 1e-9)
            return round(max(0.5, (h - 1) + min(1.0, max(0.0, frac))), 1)
    return None


def estimate_threshold_crossing_ttf(
    service_history_df: pd.DataFrame,
    risk_level: RiskLevel,
    lookback: int = 8,
    max_horizon: int = 60,
) -> TTFForecast:
    """Estimate per-metric threshold-crossing Time-to-Failure range `(low, expected, high)`.

    Returns `"no trend"` (with `None` minutes) whenever:
    - `risk_level == "Low"`,
    - the service is in heartbeat silence or has already breached the SLO ceiling (never returns `~0.0`), or
    - no metric exhibits a clear upward saturation trend.
    """
    if risk_level == "Low" or service_history_df.empty:
        return TTFForecast(None, None, None, None, "no trend")

    hist = service_history_df.sort_values("window_index").tail(lookback)
    if hist.empty:
        return TTFForecast(None, None, None, None, "no trend")

    # If the latest window is already silent/crashed, fault has already happened -> "no trend"
    latest_hb = bool(hist["heartbeat_missing"].iloc[-1]) if "heartbeat_missing" in hist.columns else False
    if latest_hb:
        return TTFForecast(None, None, None, None, "no trend")

    # Check if primary fault threshold is already breached -> fault already active -> "no trend"
    for col_check, limit_check, _ in TTF_SLO_TARGETS:
        if col_check in hist.columns:
            val_last = pd.to_numeric(hist[col_check], errors="coerce").iloc[-1]
            if pd.notna(val_last) and float(val_last) >= limit_check:
                return TTFForecast(None, None, None, None, "no trend")

    best: TTFForecast | None = None

    for metric_col, limit, min_slope in TTF_SLO_TARGETS:
        if metric_col not in hist.columns:
            continue
        sub = hist[["window_index", metric_col]].copy()
        sub[metric_col] = pd.to_numeric(sub[metric_col], errors="coerce")
        sub = sub.dropna(subset=[metric_col])
        if len(sub) < 3:
            continue

        x = sub["window_index"].to_numpy(dtype=float)
        y = sub[metric_col].to_numpy(dtype=float)
        if y[-1] >= limit:
            continue

        # Ensure recent direction is actually rising (not cooling down after an earlier spike)
        recent_step = float(y[-1] - y[-2])
        if recent_step <= 0.0 and (len(y) < 3 or float(y[-1] - y[-3]) <= 0.0):
            continue

        # OLS linear regression slope + standard error over lookback window
        x_c = x - np.mean(x)
        sxx = float(np.sum(x_c ** 2))
        if sxx <= 1e-9:
            continue
        slope = float(np.sum(x_c * (y - np.mean(y))) / sxx)
        if slope < min_slope:
            continue

        intercept = float(np.mean(y) - slope * np.mean(x))
        resid = y - (intercept + slope * x)
        dof = max(1, len(y) - 2)
        se_slope = math.sqrt(float(np.sum(resid ** 2)) / dof / sxx)

        remaining = max(0.01, limit - float(y[-1]))
        ols_expected = remaining / slope
        holt_expected = _damped_holt_crossing(y, threshold=limit, min_slope=min_slope, max_horizon=max_horizon)

        if holt_expected is not None:
            expected_val = 0.55 * holt_expected + 0.45 * ols_expected
        else:
            expected_val = ols_expected

        if expected_val > max_horizon:
            continue

        fast_slope = max(slope + max(se_slope, 0.12 * slope), min_slope)
        slow_slope = max(slope - max(se_slope, 0.12 * slope), min_slope * 0.45)
        low_val = min(expected_val, remaining / fast_slope)
        high_raw = max(expected_val, remaining / slow_slope)
        if holt_expected is not None:
            high_raw = max(high_raw, holt_expected)

        expected_r = round(max(0.5, min(float(max_horizon), expected_val)), 1)
        low_r = round(max(0.5, min(expected_r, low_val)), 1)
        high_r = round(max(expected_r, min(90.0, high_raw)), 1)

        cand = TTFForecast(
            expected_minutes=expected_r,
            low_minutes=low_r,
            high_minutes=high_r,
            metric=metric_col,
            status="trending",
        )
        if best is None or (best.expected_minutes is not None and expected_r < best.expected_minutes):
            best = cand

    return best if best is not None else TTFForecast(None, None, None, None, "no trend")


def estimate_damped_holt_ttf(
    service_history_df: pd.DataFrame,
    risk_level: RiskLevel,
    alpha: float = 0.5,
    beta: float = 0.3,
    phi: float = 0.85,
    lookback: int = 6,
    max_horizon: int = 60,
) -> tuple[float | None, str | None]:
    """Backward-compatible wrapper returning `(expected_ttf_minutes, metric_name)` or `(None, None)`."""
    fc = estimate_threshold_crossing_ttf(
        service_history_df=service_history_df,
        risk_level=risk_level,
        lookback=max(lookback, 8),
        max_horizon=max_horizon,
    )
    return fc.expected_minutes, fc.metric


def _past_rolling_median_mad_vec(values: np.ndarray, window: int = 30, min_periods: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Strictly past-only rolling median and MAD on a 1D per-service sorted array."""
    n = len(values)
    med = np.full(n, np.nan, dtype=float)
    mad = np.full(n, np.nan, dtype=float)
    if n <= min_periods:
        return med, mad

    prefix_end = min(n, window)
    for pos in range(min_periods, prefix_end):
        past = values[:pos]
        valid = past[~np.isnan(past)]
        if len(valid) >= min_periods:
            m = float(np.median(valid))
            med[pos] = m
            mad[pos] = float(np.median(np.abs(valid - m)))

    if n > window:
        win = np.lib.stride_tricks.sliding_window_view(values[:-1], window)
        if not np.isnan(values).any():
            meds = np.median(win, axis=1)
            mads = np.median(np.abs(win - meds[:, None]), axis=1)
            med[window:] = meds
            mad[window:] = mads
        else:
            ok = np.sum(~np.isnan(win), axis=1) >= min_periods
            if np.any(ok):
                sub = win[ok]
                meds = np.nanmedian(sub, axis=1)
                mads = np.nanmedian(np.abs(sub - meds[:, None]), axis=1)
                med_sl = med[window:]
                mad_sl = mad[window:]
                med_sl[ok] = meds
                mad_sl[ok] = mads
    return med, mad


def _ewma_1d_pandas_equiv(vals: np.ndarray, span: int) -> np.ndarray:
    """Fast 1D causal EWMA equivalent to `pd.Series(vals).ewm(span=span, min_periods=1, adjust=False).mean()`."""
    n = len(vals)
    out = np.empty(n, dtype=float)
    alpha = 2.0 / (span + 1.0)
    one_m = 1.0 - alpha
    cur = math.nan
    started = False
    for i in range(n):
        v = float(vals[i])
        if math.isnan(v):
            out[i] = cur
        elif not started:
            cur = v
            started = True
            out[i] = cur
        else:
            cur = alpha * v + one_m * cur
            out[i] = cur
    return out


def _diff_with_fallback(vals: np.ndarray, primary: int, fallback: int) -> np.ndarray:
    """Causal `vals[t] - vals[t - primary]` falling back to `fallback` lag on short prefixes."""
    n = len(vals)
    out = np.full(n, np.nan, dtype=float)
    if n > primary:
        out[primary:] = vals[primary:] - vals[:-primary]
    if n > fallback:
        fb = vals[fallback:] - vals[:-fallback]
        mask = np.isnan(out[fallback:])
        if np.any(mask):
            out[fallback:][mask] = fb[mask]
    return out


def _shift_with_fallback(vals: np.ndarray, primary: int, fallback: int) -> np.ndarray:
    """Causal `vals[t - primary]` falling back to `fallback` lag on short prefixes."""
    n = len(vals)
    out = np.full(n, np.nan, dtype=float)
    if n > primary:
        out[primary:] = vals[:-primary]
    if n > fallback:
        fb = vals[:-fallback]
        mask = np.isnan(out[fallback:])
        if np.any(mask):
            out[fallback:][mask] = fb[mask]
    return out


def build_predictor_feature_frame(
    windows_df: pd.DataFrame,
    findings: list[AnomalyFinding] | pd.DataFrame,
    correlation_agent: CorrelationAgent | None = None,
    service_edges: list[dict[str, Any]] | None = None,
    enabled_groups: set[str] | None = None,
) -> pd.DataFrame:
    """Build strictly causal grouped feature matrix aligning windows, Agent 2 scores, and Agent 3 neighbor context."""
    active_features = (
        [f for f in FEATURE_NAMES if FEATURE_TO_GROUP[f] in enabled_groups]
        if enabled_groups is not None
        else list(FEATURE_NAMES)
    )
    if windows_df.empty:
        return pd.DataFrame(columns=["window_index", "service", *active_features])

    corr = correlation_agent or CorrelationAgent()
    df = windows_df.sort_values(["service", "window_index"]).reset_index(drop=True).copy()
    n_rows = len(df)

    for col in ("error_rate", "warn_rate", "p95_latency_ms", "mem_mean_pct", "cpu_mean_pct"):
        if col not in df.columns:
            df[col] = np.nan
        else:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    for col in ("log_volume", "error_count", "timeout_or_restart_count", "unseen_template_count", "consecutive_silent_mins"):
        if col not in df.columns:
            df[col] = 0.0
        else:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    if "template_entropy" not in df.columns:
        df["template_entropy"] = 0.0
    else:
        df["template_entropy"] = pd.to_numeric(df["template_entropy"], errors="coerce").fillna(0.0)
    df["heartbeat_missing"] = df["heartbeat_missing"].astype(float) if "heartbeat_missing" in df.columns else 0.0

    # Compute contiguous slice bounds per service (since `df` is sorted by service, window_index)
    svcs_arr = df["service"].to_numpy()
    split_pts = [0]
    for idx in range(1, n_rows):
        if svcs_arr[idx] != svcs_arr[idx - 1]:
            split_pts.append(idx)
    split_pts.append(n_rows)
    svc_slices = [slice(split_pts[i], split_pts[i + 1]) for i in range(len(split_pts) - 1)]

    err_arr = df["error_rate"].to_numpy(dtype=float)
    lat_arr = df["p95_latency_ms"].to_numpy(dtype=float)
    mem_arr = df["mem_mean_pct"].to_numpy(dtype=float)
    cpu_arr = df["cpu_mean_pct"].to_numpy(dtype=float)
    vol_arr = df["log_volume"].to_numpy(dtype=float)
    widx_arr = df["window_index"].to_numpy(dtype=int)

    err_d3 = np.zeros(n_rows, dtype=float)
    lat_d3 = np.full(n_rows, np.nan, dtype=float)
    mem_d5 = np.full(n_rows, np.nan, dtype=float)
    cpu_d5 = np.full(n_rows, np.nan, dtype=float)
    err_ac3 = np.zeros(n_rows, dtype=float)
    lat_ac3 = np.full(n_rows, np.nan, dtype=float)
    mem_ac5 = np.full(n_rows, np.nan, dtype=float)
    cpu_ac5 = np.full(n_rows, np.nan, dtype=float)

    err_ewm_r = np.ones(n_rows, dtype=float)
    lat_ewm_r = np.full(n_rows, np.nan, dtype=float)
    cpu_ewm_r = np.full(n_rows, np.nan, dtype=float)
    mem_ewm_r = np.full(n_rows, np.nan, dtype=float)

    vol_z = np.zeros(n_rows, dtype=float)
    vol_ratio = np.ones(n_rows, dtype=float)
    mins_since = np.zeros(n_rows, dtype=float)

    has_tod = False
    tod_hours: np.ndarray | None = None
    if "window_start" in df.columns:
        ts_parsed = pd.to_datetime(df["window_start"], utc=True, errors="coerce")
        if ts_parsed.notna().any():
            span_mins = (ts_parsed.max() - ts_parsed.min()).total_seconds() / 60.0
            if span_mins >= 1440.0:
                has_tod = True
                tod_hours = ts_parsed.dt.hour.to_numpy(dtype=int)

    for sl in svc_slices:
        e_v = err_arr[sl]
        l_v = lat_arr[sl]
        m_v = mem_arr[sl]
        c_v = cpu_arr[sl]

        ed = np.nan_to_num(_diff_with_fallback(e_v, 3, 1), nan=0.0)
        ld = _diff_with_fallback(l_v, 3, 1)
        md = _diff_with_fallback(m_v, 5, 2)
        cd = _diff_with_fallback(c_v, 5, 2)
        err_d3[sl] = ed
        lat_d3[sl] = ld
        mem_d5[sl] = md
        cpu_d5[sl] = cd

        err_ac3[sl] = np.nan_to_num(ed - _shift_with_fallback(ed, 3, 1), nan=0.0)
        lat_ac3[sl] = ld - _shift_with_fallback(ld, 3, 1)
        mem_ac5[sl] = md - _shift_with_fallback(md, 5, 2)
        cpu_ac5[sl] = cd - _shift_with_fallback(cd, 5, 2)

        es = _ewma_1d_pandas_equiv(e_v, 3)
        el = _ewma_1d_pandas_equiv(e_v, 15)
        err_ewm_r[sl] = np.clip((es + 0.005) / (el + 0.005), 0.0, 20.0)

        for src_v, dst_full in ((l_v, lat_ewm_r), (c_v, cpu_ewm_r), (m_v, mem_ewm_r)):
            if np.any(~np.isnan(src_v)):
                se = _ewma_1d_pandas_equiv(src_v, 3)
                le = _ewma_1d_pandas_equiv(src_v, 15)
                ratio = np.clip((se + 1.0) / (le + 1.0), 0.0, 20.0)
                dst_full[sl] = np.where(~np.isnan(src_v), ratio, np.nan)

        v_v = vol_arr[sl]
        rmed, rmad = _past_rolling_median_mad_vec(v_v, window=30, min_periods=3)
        if has_tod and tod_hours is not None:
            hrs = tod_hours[sl]
            tod_hist: dict[int, list[float]] = defaultdict(list)
            for pos in range(len(v_v)):
                h = int(hrs[pos])
                if len(tod_hist[h]) >= 2:
                    tmed = float(np.median(tod_hist[h][-14:]))
                    rmed[pos] = 0.5 * tmed + 0.5 * (rmed[pos] if not math.isnan(rmed[pos]) else tmed)
                tod_hist[h].append(float(v_v[pos]))
        valid = ~np.isnan(rmed)
        if np.any(valid):
            scale = np.maximum(1.4826 * np.nan_to_num(rmad[valid], nan=0.0), 3.0)
            vol_z_sl = np.zeros(len(v_v), dtype=float)
            vol_r_sl = np.ones(len(v_v), dtype=float)
            vol_z_sl[valid] = np.clip((v_v[valid] - rmed[valid]) / scale, -5.0, 20.0)
            vol_r_sl[valid] = np.clip(v_v[valid] / np.maximum(rmed[valid], 1.0), 0.0, 25.0)
            vol_z[sl] = vol_z_sl
            vol_ratio[sl] = vol_r_sl

        w_v = widx_arr[sl]
        ms_sl = np.zeros(len(v_v), dtype=float)
        since = 0
        prev_w: int | None = None
        for pos in range(len(v_v)):
            wi = int(w_v[pos])
            step = 1 if prev_w is None else max(1, wi - prev_w)
            since = 0 if v_v[pos] > 0.0 else (since + step)
            ms_sl[pos] = float(since)
            prev_w = wi
        mins_since[sl] = ms_sl

    df["error_rate_delta_3m"] = err_d3
    df["latency_delta_3m"] = lat_d3
    df["mem_delta_5m"] = mem_d5
    df["cpu_delta_5m"] = cpu_d5
    df["error_rate_accel_3m"] = err_ac3
    df["latency_accel_3m"] = lat_ac3
    df["mem_accel_5m"] = mem_ac5
    df["cpu_accel_5m"] = cpu_ac5
    df["error_rate_ewma_ratio"] = err_ewm_r
    df["latency_ewma_ratio"] = lat_ewm_r
    df["cpu_ewma_ratio"] = cpu_ewm_r
    df["mem_ewma_ratio"] = mem_ewm_r

    # --- Group: novelty (rate of new templates per log + error/timeout share) ---
    vol_safe = np.maximum(vol_arr, 1.0)
    df["unseen_template_rate"] = np.where(
        vol_arr > 0,
        df["unseen_template_count"].to_numpy(dtype=float) / vol_safe,
        0.0,
    )
    df["error_template_share"] = np.where(
        vol_arr > 0,
        np.minimum(1.0, (df["error_count"].to_numpy(dtype=float) + df["timeout_or_restart_count"].to_numpy(dtype=float)) / vol_safe),
        0.0,
    )

    df["log_volume_zscore"] = vol_z
    df["log_volume_tod_ratio"] = vol_ratio
    df["mins_since_last_log"] = mins_since

    # --- Groups: base Agent 2 scores & neighbor (upstream + downstream from CorrelationAgent DAG) ---
    if isinstance(findings, pd.DataFrame):
        f_cols = [
            c
            for c in ["window_index", "service", "anomaly_score", "ch1_metric_score", "ch2_iforest_score", "ch3_sequence_score"]
            if c in findings.columns
        ]
        df = df.merge(findings[f_cols].drop_duplicates(subset=["window_index", "service"]), on=["window_index", "service"], how="left")
        for c in ("anomaly_score", "ch1_metric_score", "ch2_iforest_score", "ch3_sequence_score"):
            df[c] = df[c].fillna(0.0) if c in df.columns else 0.0
        if not service_edges:
            df["max_upstream_anomaly"] = 0.0
            df["max_downstream_anomaly"] = 0.0
            df["affected_neighbor_count"] = 0.0
        else:
            edge_df = pd.DataFrame(service_edges)[["source_service", "target_service"]].drop_duplicates()
            if not edge_df.empty:
                # Recall: trace edge caller->callee reverses into propagation callee->caller
                src_scores = df[["window_index", "service", "anomaly_score"]].rename(
                    columns={"service": "callee_service", "anomaly_score": "_callee_score"}
                )
                up_join = edge_df.merge(src_scores, left_on="target_service", right_on="callee_service", how="inner")
                up_agg = up_join.groupby(["window_index", "source_service"], as_index=False).agg(
                    max_upstream_anomaly=("_callee_score", "max"),
                    _up_aff=("_callee_score", lambda s: float((s >= 0.45).sum())),
                ).rename(columns={"source_service": "service"})

                caller_scores = df[["window_index", "service", "anomaly_score"]].rename(
                    columns={"service": "caller_service", "anomaly_score": "_caller_score"}
                )
                dn_join = edge_df.merge(caller_scores, left_on="source_service", right_on="caller_service", how="inner")
                dn_agg = dn_join.groupby(["window_index", "target_service"], as_index=False).agg(
                    max_downstream_anomaly=("_caller_score", "max"),
                    _dn_aff=("_caller_score", lambda s: float((s >= 0.45).sum())),
                ).rename(columns={"target_service": "service"})

                df = df.merge(up_agg, on=["window_index", "service"], how="left")
                df = df.merge(dn_agg, on=["window_index", "service"], how="left")
                df["max_upstream_anomaly"] = df["max_upstream_anomaly"].fillna(0.0)
                df["max_downstream_anomaly"] = df["max_downstream_anomaly"].fillna(0.0)
                df["affected_neighbor_count"] = df["_up_aff"].fillna(0.0) + df["_dn_aff"].fillna(0.0)
                df = df.drop(columns=["_up_aff", "_dn_aff"])
            else:
                df["max_upstream_anomaly"] = 0.0
                df["max_downstream_anomaly"] = 0.0
                df["affected_neighbor_count"] = 0.0
    else:
        finding_map: dict[tuple[int, str], AnomalyFinding] = {
            (f.window_index, f.service): f for f in findings
        }
        neighbor_map = corr.compute_neighbor_context(df, findings, service_edges=service_edges)

        anom_scores: list[float] = []
        ch1_scores: list[float] = []
        ch2_scores: list[float] = []
        ch3_scores: list[float] = []
        up_scores: list[float] = []
        dn_scores: list[float] = []
        nb_counts: list[float] = []

        for r in df[["window_index", "service"]].itertuples(index=False):
            key = (int(r.window_index), str(r.service))
            f = finding_map.get(key)
            if f is not None:
                anom_scores.append(float(f.anomaly_score))
                ch1_scores.append(float(f.channel_scores.get("ch1_metric_score", f.channel_scores.get("ch1_metric_silence", 0.0))))
                ch2_scores.append(float(f.channel_scores.get("ch2_iforest", 0.0)))
                ch3_scores.append(float(f.channel_scores.get("ch3_markov_sequence", 0.0)))
            else:
                anom_scores.append(0.0)
                ch1_scores.append(0.0)
                ch2_scores.append(0.0)
                ch3_scores.append(0.0)
            up_s, dn_s, nb_c = neighbor_map.get(key, (0.0, 0.0, 0))
            up_scores.append(float(up_s))
            dn_scores.append(float(dn_s))
            nb_counts.append(float(nb_c))

        df["anomaly_score"] = anom_scores
        df["ch1_metric_score"] = ch1_scores
        df["ch2_iforest_score"] = ch2_scores
        df["ch3_sequence_score"] = ch3_scores
        df["max_upstream_anomaly"] = up_scores
        df["max_downstream_anomaly"] = dn_scores
        df["affected_neighbor_count"] = nb_counts

    for col in active_features:
        if col not in df.columns:
            df[col] = np.nan

    return df[["window_index", "service", *active_features]].sort_values(["window_index", "service"]).reset_index(drop=True)


def apply_alert_state_machine(
    probs: np.ndarray,
    enter_threshold: float,
    exit_threshold: float | None = None,
    k: int = 2,
    n: int = 3,
    cooldown_windows: int = 4,
    benign_mask: np.ndarray | None = None,
    critical_override_mask: np.ndarray | None = None,
    critical_prob_threshold: float = 0.85,
) -> np.ndarray:
    """Stateless causal alert state machine: k-of-n persistence, hysteresis, cooldown, and benign suppression."""
    p_arr = np.asarray(probs, dtype=float)
    m = len(p_arr)
    alerts = np.zeros(m, dtype=int)
    if m == 0:
        return alerts

    ex_thr = exit_threshold if exit_threshold is not None else max(0.20, enter_threshold - 0.12)
    b_mask = np.asarray(benign_mask, dtype=bool) if benign_mask is not None else np.zeros(m, dtype=bool)
    c_mask = np.asarray(critical_override_mask, dtype=bool) if critical_override_mask is not None else np.zeros(m, dtype=bool)

    active = False
    cooldown_rem = 0
    recent_hits: list[int] = []

    for i in range(m):
        p = float(p_arr[i])
        if b_mask[i]:
            active = False
            recent_hits.append(0)
            if len(recent_hits) > n:
                recent_hits.pop(0)
            alerts[i] = 0
            continue

        hit = 1 if p >= enter_threshold else 0
        recent_hits.append(hit)
        if len(recent_hits) > n:
            recent_hits.pop(0)

        is_critical = bool(c_mask[i]) or p >= max(critical_prob_threshold, enter_threshold + 0.15)
        if active:
            if p >= ex_thr or is_critical:
                alerts[i] = 1
            else:
                active = False
                cooldown_rem = cooldown_windows
                alerts[i] = 0
        else:
            if cooldown_rem > 0 and not is_critical:
                cooldown_rem -= 1
                alerts[i] = 0
            elif sum(recent_hits) >= k or is_critical:
                active = True
                cooldown_rem = 0
                alerts[i] = 1
            else:
                alerts[i] = 0

    return alerts


def run_purged_timeseries_cv(
    X: pd.DataFrame,
    y: pd.Series | np.ndarray,
    feature_names: list[str],
    sample_weight: np.ndarray | None = None,
    n_folds: int = 3,
    purge_gap: int = 1,
    n_estimators: int = 80,
    max_depth: int = 5,
    learning_rate: float = 0.06,
    min_child_samples: int = 20,
    reg_lambda: float = 2.0,
) -> dict[str, Any]:
    """Run expanding-window purged time-series CV returning fold AUROC / PR-AUC summary."""
    n = len(X)
    y_arr = np.asarray(y, dtype=int)
    if n < 60 or len(np.unique(y_arr)) < 2:
        return {"folds_evaluated": 0, "cv_auroc_mean": None, "cv_pr_auc_mean": None}

    if "window_index" in X.columns:
        w_raw = X["window_index"].to_numpy(dtype=int)
        has_resets = bool(np.any(w_raw[1:] < w_raw[:-1]))
        order = np.arange(n) if has_resets else np.argsort(w_raw, kind="stable")
    else:
        order = np.arange(n)

    X_ord = X.iloc[order][feature_names].astype(float).reset_index(drop=True)
    y_ord = y_arr[order]
    sw_ord = np.asarray(sample_weight, dtype=float)[order] if sample_weight is not None else None

    fold_aurocs: list[float] = []
    fold_prs: list[float] = []
    step = n // (n_folds + 1)

    for f in range(1, n_folds + 1):
        tr_end = step * f
        va_start = tr_end + purge_gap
        va_end = min(n, tr_end + step)
        if tr_end < 30 or va_end - va_start < 15:
            continue
        y_tr = y_ord[:tr_end]
        y_va = y_ord[va_start:va_end]
        if len(np.unique(y_tr)) < 2 or len(np.unique(y_va)) < 2:
            continue

        n_pos = int((y_tr == 1).sum())
        n_neg = int((y_tr == 0).sum())
        spw = round(min(15.0 if n_pos < 200 else 50.0, max(1.0, n_neg / max(n_pos, 1))), 3)

        clf = lgb.LGBMClassifier(
            max_depth=min(max_depth, 3) if n_pos < 200 else max_depth,
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            min_child_samples=min_child_samples,
            reg_lambda=max(reg_lambda, 8.0) if n_pos < 200 else reg_lambda,
            subsample=0.8 if n_pos < 200 else 1.0,
            subsample_freq=1 if n_pos < 200 else 0,
            colsample_bytree=0.8 if n_pos < 200 else 1.0,
            scale_pos_weight=spw,
            random_state=42 + f,
            verbosity=-1,
            n_jobs=2,
        )
        if sw_ord is not None:
            clf.fit(X_ord.iloc[:tr_end], y_tr, sample_weight=sw_ord[:tr_end])
        else:
            clf.fit(X_ord.iloc[:tr_end], y_tr)

        probs = clf.predict_proba(X_ord.iloc[va_start:va_end])[:, 1]
        fold_aurocs.append(float(roc_auc_score(y_va, probs)))
        fold_prs.append(float(average_precision_score(y_va, probs)))

    return {
        "folds_evaluated": len(fold_aurocs),
        "cv_auroc_mean": round(float(np.mean(fold_aurocs)), 4) if fold_aurocs else None,
        "cv_pr_auc_mean": round(float(np.mean(fold_prs)), 4) if fold_prs else None,
    }


def train_logistic_baseline(
    X: pd.DataFrame,
    y: pd.Series | np.ndarray,
    feature_names: list[str] | None = None,
    sample_weight: np.ndarray | None = None,
) -> Pipeline | None:
    """Train a lightweight linear LogisticRegression baseline (Median Imputer + StandardScaler) for comparison."""
    cols = feature_names or list(FEATURE_NAMES)
    y_arr = np.asarray(y, dtype=int)
    if len(y_arr) < 10 or len(np.unique(y_arr)) < 2:
        return None
    X_mat = X[cols].astype(float).replace([np.inf, -np.inf], np.nan)
    pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("logreg", LogisticRegression(class_weight="balanced", max_iter=500, random_state=42)),
        ]
    )
    if sample_weight is not None:
        pipe.fit(X_mat, y_arr, logreg__sample_weight=np.asarray(sample_weight, dtype=float))
    else:
        pipe.fit(X_mat, y_arr)
    return pipe


class _PlattCalibrator:
    """Smooth logit-space Platt scaler bounded away from spurious 0%/100% saturation."""

    def __init__(self, low_clip: float = 0.005, high_clip: float = 0.985) -> None:
        self.lr = LogisticRegression(C=1.0, max_iter=300, random_state=42)
        self.low_clip = low_clip
        self.high_clip = high_clip
        self.is_fitted = False

    @staticmethod
    def _to_logit(probs: np.ndarray) -> np.ndarray:
        p = np.clip(np.asarray(probs, dtype=float), 1e-4, 1.0 - 1e-4)
        return np.log(p / (1.0 - p)).reshape(-1, 1)

    def fit(self, raw_probs: np.ndarray, y_true: np.ndarray, sample_weight: np.ndarray | None = None) -> "_PlattCalibrator":
        y_arr = np.asarray(y_true, dtype=int)
        if len(y_arr) < 10 or len(np.unique(y_arr)) < 2:
            self.is_fitted = False
            return self
        X_logit = self._to_logit(raw_probs)
        if sample_weight is not None:
            self.lr.fit(X_logit, y_arr, sample_weight=np.asarray(sample_weight, dtype=float))
        else:
            self.lr.fit(X_logit, y_arr)
        self.is_fitted = True
        return self

    def predict(self, raw_probs: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            return np.clip(np.asarray(raw_probs, dtype=float), self.low_clip, self.high_clip)
        probs = self.lr.predict_proba(self._to_logit(raw_probs))[:, 1]
        return np.clip(probs, self.low_clip, self.high_clip)


class PredictorAgent:
    """Agent 4: Multi-Horizon Calibrated LightGBM Predictor with Threshold-Crossing TTF and Grouped TreeSHAP."""

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int = 5,
        learning_rate: float = 0.06,
        min_child_samples: int = 20,
        reg_lambda: float = 2.0,
        random_state: int = 42,
        feature_names: list[str] | None = None,
        enabled_groups: set[str] | None = None,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.min_child_samples = min_child_samples
        self.reg_lambda = reg_lambda
        self.random_state = random_state

        if feature_names is not None:
            self.feature_names = list(feature_names)
        elif enabled_groups is not None:
            self.feature_names = [f for f in FEATURE_NAMES if FEATURE_TO_GROUP[f] in enabled_groups]
        else:
            self.feature_names = list(FEATURE_NAMES)

        self.model = lgb.LGBMClassifier(
            max_depth=max_depth,
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            min_child_samples=min_child_samples,
            reg_lambda=reg_lambda,
            scale_pos_weight=1.0,
            random_state=random_state,
            verbosity=-1,
            n_jobs=2,
        )
        self.horizon_models: dict[int, lgb.LGBMClassifier] = {}
        self.calibrators: dict[int, Any] = {}
        self.high_threshold: float = 0.68
        self.medium_threshold: float = 0.42
        self.calibration_summary: dict[str, Any] = {}
        self.cv_summary: dict[str, Any] = {}
        self.is_fitted: bool = False
        self.model_variant: str = "lightgbm"
        self.checksum_verified: bool = True

    def _make_lgbm(self, scale_pos_weight: float, n_pos: int = 500, seed_offset: int = 0) -> lgb.LGBMClassifier:
        small_pos = n_pos < 200
        return lgb.LGBMClassifier(
            max_depth=min(self.max_depth, 3) if small_pos else self.max_depth,
            n_estimators=min(self.n_estimators, 70) if small_pos else self.n_estimators,
            learning_rate=self.learning_rate,
            min_child_samples=self.min_child_samples,
            reg_lambda=max(self.reg_lambda, 8.0) if small_pos else self.reg_lambda,
            subsample=0.8 if small_pos else 1.0,
            subsample_freq=1 if small_pos else 0,
            colsample_bytree=0.8 if small_pos else 1.0,
            scale_pos_weight=scale_pos_weight,
            random_state=self.random_state + seed_offset,
            verbosity=-1,
            n_jobs=2,
        )

    def _collect_purged_oof(
        self,
        X_aligned: pd.DataFrame,
        y_h: np.ndarray,
        sw_arr: np.ndarray | None,
        h: int,
        n_folds: int = 3,
        purge_gap: int = 2,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """Generate strictly purged chronological out-of-fold predictions for leak-free calibration."""
        n = len(X_aligned)
        oof_p: list[np.ndarray] = []
        oof_y: list[np.ndarray] = []
        oof_w: list[np.ndarray] = []

        # Build interleaved chronological blocks (chunks of ~60 rows) across 3 folds with purge_gap
        # so multi-domain concatenated datasets have both positives and negatives in every fold.
        n_blocks = max(n_folds * 2, min(18, n // 60))
        if n_blocks >= n_folds * 2:
            block_bounds = np.linspace(0, n, n_blocks + 1, dtype=int)
            for f in range(n_folds):
                va_mask = np.zeros(n, dtype=bool)
                purge_mask = np.zeros(n, dtype=bool)
                for b in range(f, n_blocks, n_folds):
                    bs, be = int(block_bounds[b]), int(block_bounds[b + 1])
                    va_mask[bs:be] = True
                    purge_mask[max(0, bs - purge_gap) : min(n, be + purge_gap)] = True
                tr_mask = ~purge_mask
                y_tr = y_h[tr_mask]
                y_va = y_h[va_mask]
                if len(np.unique(y_tr)) < 2 or len(y_va) < 10:
                    continue
                n_pos = int((y_tr == 1).sum())
                n_neg = int((y_tr == 0).sum())
                spw = round(min(15.0 if n_pos < 200 else 50.0, max(1.0, n_neg / max(n_pos, 1))), 3)
                clf = self._make_lgbm(scale_pos_weight=spw, n_pos=n_pos, seed_offset=h + f + 1)
                if sw_arr is not None:
                    clf.fit(X_aligned.iloc[tr_mask], y_tr, sample_weight=sw_arr[tr_mask])
                    oof_w.append(sw_arr[va_mask])
                else:
                    clf.fit(X_aligned.iloc[tr_mask], y_tr)
                oof_p.append(clf.predict_proba(X_aligned.iloc[va_mask])[:, 1])
                oof_y.append(y_va)
        else:
            bounds = np.linspace(0, n, n_folds + 1, dtype=int)
            for f in range(n_folds):
                va_s, va_e = int(bounds[f]), int(bounds[f + 1])
                if va_e - va_s < 15:
                    continue
                tr_mask = np.ones(n, dtype=bool)
                tr_mask[max(0, va_s - purge_gap) : min(n, va_e + purge_gap)] = False
                y_tr = y_h[tr_mask]
                y_va = y_h[va_s:va_e]
                if len(np.unique(y_tr)) < 2 or len(y_va) == 0:
                    continue
                n_pos = int((y_tr == 1).sum())
                n_neg = int((y_tr == 0).sum())
                spw = round(min(15.0 if n_pos < 200 else 50.0, max(1.0, n_neg / max(n_pos, 1))), 3)
                clf = self._make_lgbm(scale_pos_weight=spw, n_pos=n_pos, seed_offset=h + f + 1)
                if sw_arr is not None:
                    clf.fit(X_aligned.iloc[tr_mask], y_tr, sample_weight=sw_arr[tr_mask])
                    oof_w.append(sw_arr[va_s:va_e])
                else:
                    clf.fit(X_aligned.iloc[tr_mask], y_tr)
                oof_p.append(clf.predict_proba(X_aligned.iloc[va_s:va_e])[:, 1])
                oof_y.append(y_va)

        if not oof_p:
            return np.array([], dtype=float), np.array([], dtype=int), None
        return (
            np.concatenate(oof_p),
            np.concatenate(oof_y),
            np.concatenate(oof_w) if oof_w else None,
        )

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series | np.ndarray,
        sample_weight: np.ndarray | None = None,
        y_horizons: dict[int, pd.Series | np.ndarray] | None = None,
        X_cal: pd.DataFrame | None = None,
        y_cal: dict[int, pd.Series | np.ndarray] | pd.Series | np.ndarray | None = None,
        cal_sample_weight: np.ndarray | None = None,
        target_precision_high: float = 0.72,
        target_fap_per_hour_high: float = 3.0,
    ) -> "PredictorAgent":
        """Train LightGBM models for `H in {5, 15, 30}`, run purged CV, calibrate, and pick precision/FAP thresholds."""
        y_15 = np.asarray(y, dtype=int)
        if len(y_15) < 10 or len(np.unique(y_15)) < 2:
            logger.warning("Insufficient class diversity to fit LightGBM (%d rows, classes=%s); keeping analytical fallback.", len(y_15), np.unique(y_15))
            self.is_fitted = False
            self.model_variant = "analytical_fallback"
            return self

        horizon_targets: dict[int, np.ndarray] = {15: y_15}
        if y_horizons:
            for h, y_h in y_horizons.items():
                arr = np.asarray(y_h, dtype=int)
                if len(arr) == len(y_15):
                    horizon_targets[int(h)] = arr

        X_aligned = X[self.feature_names].astype(float)
        sw_arr = np.asarray(sample_weight, dtype=float) if sample_weight is not None else None

        # Purged time-series CV on default H=15 training rows
        self.cv_summary = run_purged_timeseries_cv(
            X,
            y_15,
            feature_names=self.feature_names,
            sample_weight=sw_arr,
            n_estimators=min(self.n_estimators, 80),
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            min_child_samples=self.min_child_samples,
            reg_lambda=self.reg_lambda,
        )

        cal_y_map: dict[int, np.ndarray] = {}
        if X_cal is not None and y_cal is not None:
            if isinstance(y_cal, dict):
                cal_y_map = {int(k): np.asarray(v, dtype=int) for k, v in y_cal.items()}
            else:
                cal_y_map = {15: np.asarray(y_cal, dtype=int)}

        self.horizon_models = {}
        self.calibrators = {}
        self.calibration_summary = {}

        for h, y_h in sorted(horizon_targets.items()):
            if len(np.unique(y_h)) < 2:
                continue
            n_pos = int((y_h == 1).sum())
            n_neg = int((y_h == 0).sum())
            spw = round(min(15.0 if n_pos < 200 else 50.0, max(1.0, n_neg / max(n_pos, 1))), 3)
            clf_full = self._make_lgbm(scale_pos_weight=spw, n_pos=n_pos, seed_offset=h)
            if sw_arr is not None:
                clf_full.fit(X_aligned, y_h, sample_weight=sw_arr)
            else:
                clf_full.fit(X_aligned, y_h)
            self.horizon_models[h] = clf_full

            # Obtain strictly out-of-sample raw predictions for calibration (explicit X_cal or purged OOF)
            raw_cal = np.array([], dtype=float)
            y_c = np.array([], dtype=int)
            c_sw = cal_sample_weight
            if X_cal is not None and h in cal_y_map and len(np.unique(cal_y_map[h])) >= 2:
                raw_cal = clf_full.predict_proba(X_cal[self.feature_names].astype(float))[:, 1]
                y_c = cal_y_map[h]
            else:
                raw_cal, y_c, c_sw = self._collect_purged_oof(X_aligned, y_h, sw_arr, h=h)

            if len(y_c) >= 15 and len(np.unique(y_c)) >= 2:
                oof_auc = float(roc_auc_score(y_c, raw_cal))
                # Fit domain-weighted Platt/Isotonic when OOF has signal; avoid collapsing curve when OOF has sparse isolated episodes
                cal_weights = c_sw
                if cal_weights is None:
                    # Mild prior balancing if positives are < 5% so calibrated risk retains dynamic range
                    pos_rate = float(np.mean(y_c))
                    if pos_rate < 0.05:
                        w_pos = min(8.0, 0.15 / max(pos_rate, 1e-4))
                        cal_weights = np.where(y_c == 1, w_pos, 1.0)

                platt = _PlattCalibrator(low_clip=0.005, high_clip=0.985).fit(raw_cal, y_c, sample_weight=cal_weights)
                p_platt = platt.predict(raw_cal)
                brier_platt = float(brier_score_loss(y_c, p_platt))

                iso = IsotonicRegression(out_of_bounds="clip")
                if cal_weights is not None:
                    iso.fit(raw_cal, y_c, sample_weight=np.asarray(cal_weights, dtype=float))
                else:
                    iso.fit(raw_cal, y_c)
                p_iso = np.clip(iso.predict(raw_cal), 0.005, 0.985)
                brier_iso = float(brier_score_loss(y_c, p_iso))

                if oof_auc < 0.55:
                    # Weak cross-episode OOF: keep smooth temperature-damped probability (never 100%)
                    chosen_cal_p = np.clip(0.85 * raw_cal + 0.03, 0.005, 0.96)
                    cal_method = "temperature_damped_oof_sparse"
                    brier_after = float(brier_score_loss(y_c, chosen_cal_p))
                elif brier_iso < brier_platt - 0.005:
                    self.calibrators[h] = ("isotonic", iso)
                    chosen_cal_p = p_iso
                    cal_method = "isotonic"
                    brier_after = brier_iso
                else:
                    self.calibrators[h] = ("platt", platt)
                    chosen_cal_p = p_platt
                    cal_method = "platt"
                    brier_after = brier_platt

                if h == 15:
                    brier_before = float(brier_score_loss(y_c, raw_cal))
                    ece_before = expected_calibration_error(y_c, raw_cal)
                    ece_after = expected_calibration_error(y_c, chosen_cal_p)
                    hi_thr, med_thr, thr_stats = self._select_thresholds_from_calibration(
                        chosen_cal_p,
                        y_c,
                        target_precision_high=target_precision_high,
                        target_fap_per_hour_high=target_fap_per_hour_high,
                    )
                    self.high_threshold = hi_thr
                    self.medium_threshold = med_thr
                    self.calibration_summary = {
                        "method": cal_method,
                        "oof_auroc": round(oof_auc, 4),
                        "calibration_rows": int(len(y_c)),
                        "calibration_positives": int(y_c.sum()),
                        "brier_before": round(brier_before, 4),
                        "brier_after": round(brier_after, 4),
                        "ece_before": ece_before,
                        "ece_after": ece_after,
                        "high_threshold": hi_thr,
                        "medium_threshold": med_thr,
                        **thr_stats,
                    }

        if 15 not in self.horizon_models:
            self.is_fitted = False
            self.model_variant = "analytical_fallback"
            return self

        self.model = self.horizon_models[15]
        if not self.calibration_summary:
            self.calibration_summary = {
                "method": "none_insufficient_cal",
                "high_threshold": self.high_threshold,
                "medium_threshold": self.medium_threshold,
            }
        self.is_fitted = True
        self.model_variant = "lightgbm"
        return self

    @staticmethod
    def _select_thresholds_from_calibration(
        cal_probs: np.ndarray,
        y_cal: np.ndarray,
        target_precision_high: float = 0.72,
        target_fap_per_hour_high: float = 3.0,
    ) -> tuple[float, float, dict[str, Any]]:
        """Choose High and Medium risk thresholds from target precision and false-alerts-per-hour."""
        n_neg = max(1, int((y_cal == 0).sum()))
        clean_hours = max(1.0, n_neg / 60.0)

        q_cands = np.quantile(cal_probs, np.linspace(0.55, 0.99, 25)) if len(cal_probs) >= 10 else np.array([])
        candidates = np.unique(np.round(np.concatenate([np.linspace(0.04, 0.85, 30), q_cands]), 4))

        best_hi = 0.68
        best_hi_f1 = -1.0
        found_target_hi = False

        for thr in candidates:
            pred = (cal_probs >= thr).astype(int)
            tp = int(((y_cal == 1) & (pred == 1)).sum())
            fp = int(((y_cal == 0) & (pred == 1)).sum())
            fn = int(((y_cal == 1) & (pred == 0)).sum())
            prec = tp / max(tp + fp, 1)
            rec = tp / max(tp + fn, 1)
            f1 = (2 * prec * rec) / max(prec + rec, 1e-9)
            fap_hr = fp / clean_hours

            if tp > 0 and prec >= target_precision_high and fap_hr <= target_fap_per_hour_high:
                best_hi = float(thr)
                found_target_hi = True
                break
            if tp > 0 and f1 > best_hi_f1:
                best_hi_f1 = f1
                best_hi = float(thr)

        best_hi = round(min(0.84, max(0.25, best_hi)), 3)

        best_med = round(max(0.10, best_hi * 0.58), 3)
        best_med_f1 = -1.0
        for thr in candidates:
            if thr >= best_hi - 0.05:
                break
            pred = (cal_probs >= thr).astype(int)
            tp = int(((y_cal == 1) & (pred == 1)).sum())
            fp = int(((y_cal == 0) & (pred == 1)).sum())
            fn = int(((y_cal == 1) & (pred == 0)).sum())
            prec = tp / max(tp + fp, 1)
            rec = tp / max(tp + fn, 1)
            f1 = (2 * prec * rec) / max(prec + rec, 1e-9)
            fap_hr = fp / clean_hours
            if tp > 0 and prec >= 0.35 and fap_hr <= 6.0:
                best_med = round(max(0.08, float(thr)), 3)
                break
            if tp > 0 and f1 > best_med_f1:
                best_med_f1 = f1
                best_med = round(max(0.08, float(thr)), 3)

        if best_med >= best_hi:
            best_med = round(max(0.06, best_hi * 0.6), 3)

        hi_pred = (cal_probs >= best_hi).astype(int)
        hi_tp = int(((y_cal == 1) & (hi_pred == 1)).sum())
        hi_fp = int(((y_cal == 0) & (hi_pred == 1)).sum())
        return best_hi, best_med, {
            "threshold_selection": "precision_fap_target" if found_target_hi else "max_f1_fallback",
            "cal_high_precision": round(hi_tp / max(hi_tp + hi_fp, 1), 4),
            "cal_high_fap_per_hour": round(hi_fp / clean_hours, 3),
        }

    def _apply_calibration(self, raw_probs: np.ndarray, horizon: int = 15) -> np.ndarray:
        cals = getattr(self, "calibrators", {})
        cal_entry = cals.get(horizon) or cals.get(15)
        if cal_entry is None:
            return np.clip(np.asarray(raw_probs, dtype=float), 0.005, 0.985)
        kind, obj = cal_entry
        if kind == "isotonic":
            return np.clip(obj.predict(raw_probs), 0.005, 0.985)
        return np.clip(obj.predict(raw_probs), 0.005, 0.985)

    def predict_raw_proba_frame(self, feature_df: pd.DataFrame, horizon: int = 15) -> np.ndarray:
        """Predict uncalibrated LightGBM probability for `horizon in {5, 15, 30}`."""
        if feature_df.empty:
            return np.array([], dtype=float)
        h_models = getattr(self, "horizon_models", {})
        model = h_models.get(horizon, getattr(self, "model", None))
        feat_names = getattr(self, "feature_names", list(FEATURE_NAMES))
        if self.is_fitted and self.checksum_verified and model is not None:
            X = feature_df.reindex(columns=feat_names).astype(float)
            probs = model.predict_proba(X)[:, 1]
            return np.clip(probs, 0.0, 1.0)
        return self._analytical_fallback_proba(feature_df)

    def predict_proba_frame(self, feature_df: pd.DataFrame, horizon: int = 15, calibrated: bool = True) -> np.ndarray:
        """Predict failure probability in `[0, 1]` for every row of `feature_df`."""
        raw = self.predict_raw_proba_frame(feature_df, horizon=horizon)
        if not calibrated or raw.size == 0:
            return raw
        if self.is_fitted and self.checksum_verified:
            return self._apply_calibration(raw, horizon=horizon)
        return raw

    def predict_all_horizons(self, row_df: pd.DataFrame) -> dict[str, float]:
        """Return calibrated probabilities for all available horizons (`5m`, `15m`, `30m`)."""
        out: dict[str, float] = {}
        h_models = getattr(self, "horizon_models", {})
        for h in HORIZONS:
            if h in h_models or h == 15:
                p = float(self.predict_proba_frame(row_df, horizon=h, calibrated=True)[0])
                out[f"{h}m"] = round(p, 4)
        return out

    @staticmethod
    def _analytical_fallback_proba(feature_df: pd.DataFrame) -> np.ndarray:
        """Calibrated anomaly-fusion fallback when model artifact is missing or checksum fails."""
        anom = feature_df["anomaly_score"].fillna(0.0).to_numpy(dtype=float) if "anomaly_score" in feature_df.columns else np.zeros(len(feature_df))
        up = feature_df["max_upstream_anomaly"].fillna(0.0).to_numpy(dtype=float) if "max_upstream_anomaly" in feature_df.columns else np.zeros(len(feature_df))
        hb = feature_df["heartbeat_missing"].fillna(0.0).to_numpy(dtype=float) if "heartbeat_missing" in feature_df.columns else np.zeros(len(feature_df))
        err = feature_df["error_rate"].fillna(0.0).to_numpy(dtype=float) if "error_rate" in feature_df.columns else np.zeros(len(feature_df))
        mem = feature_df["mem_mean_pct"].fillna(0.0).to_numpy(dtype=float) if "mem_mean_pct" in feature_df.columns else np.zeros(len(feature_df))
        raw = 0.55 * anom + 0.20 * up + 0.25 * hb + 0.30 * np.minimum(1.0, err * 2.0) + 0.15 * np.maximum(0.0, (mem - 75.0) / 25.0)
        return np.clip(raw, 0.02, 0.98)

    def _extract_shap_drivers_and_groups(
        self,
        row_df: pd.DataFrame,
        top_k: int = 5,
    ) -> tuple[list[ShapDriver], list[ShapGroupImpact]]:
        """Extract exact per-feature TreeSHAP (`pred_contrib=True`) plus human-readable grouped impacts."""
        feat_names = getattr(self, "feature_names", list(FEATURE_NAMES))
        X_row = row_df.reindex(columns=feat_names).astype(float)
        if self.is_fitted and self.checksum_verified:
            contribs = np.asarray(self.model.booster_.predict(X_row, pred_contrib=True), dtype=float)
            shap_vals = contribs[0, :-1]
        else:
            vals = X_row.iloc[0]
            shap_vals = np.array(
                [
                    float(vals.get("error_rate", 0.0) or 0.0) * 1.8 if name == "error_rate" else
                    float(vals.get("anomaly_score", 0.0) or 0.0) * 1.4 if name == "anomaly_score" else
                    float(vals.get("max_upstream_anomaly", 0.0) or 0.0) * 0.9 if name == "max_upstream_anomaly" else
                    float(vals.get("heartbeat_missing", 0.0) or 0.0) * 1.2 if name == "heartbeat_missing" else
                    (max(0.0, float(vals.get("mem_mean_pct", 0.0)) - 70.0) / 30.0 if (name == "mem_mean_pct" and pd.notna(vals.get("mem_mean_pct"))) else 0.0)
                    for name in feat_names
                ],
                dtype=float,
            )

        ranked_idx = np.argsort(-np.abs(shap_vals))[:top_k]
        drivers: list[ShapDriver] = []
        row_series = X_row.iloc[0]
        for i in ranked_idx:
            fname = feat_names[int(i)]
            raw_val = row_series[fname]
            clean_val = None if (raw_val is None or pd.isna(raw_val)) else round(float(raw_val), 4)
            drivers.append(
                ShapDriver(
                    feature=fname,
                    display_name=DISPLAY_NAMES.get(fname, fname),
                    value=clean_val,
                    shap_impact=round(float(shap_vals[int(i)]), 4),
                    group=SHAP_HUMAN_GROUP.get(fname, "Other Telemetry"),
                )
            )

        # Aggregate exact SHAP impacts across human-readable feature groups
        grp_sum: dict[str, float] = defaultdict(float)
        grp_feats: dict[str, list[tuple[float, str]]] = defaultdict(list)
        for idx, fname in enumerate(feat_names):
            g_label = SHAP_HUMAN_GROUP.get(fname, "Other Telemetry")
            sv = float(shap_vals[idx])
            grp_sum[g_label] += sv
            grp_feats[g_label].append((abs(sv), DISPLAY_NAMES.get(fname, fname)))

        shap_groups: list[ShapGroupImpact] = []
        for g_label, total_sv in sorted(grp_sum.items(), key=lambda kv: -abs(kv[1])):
            top_fs = [name for _, name in sorted(grp_feats[g_label], key=lambda x: -x[0])[:3]]
            shap_groups.append(
                ShapGroupImpact(
                    group=g_label,
                    total_shap_impact=round(total_sv, 4),
                    feature_count=len(grp_feats[g_label]),
                    top_features=top_fs,
                )
            )
        return drivers, shap_groups

    @staticmethod
    def _infer_risk_pattern(row_df: pd.DataFrame, target_finding: AnomalyFinding | None) -> str:
        if target_finding is not None and target_finding.category == "BENIGN_SPIKE_SUPPRESSED":
            return "benign_batch_burst"
        row = row_df.iloc[0]
        if float(row.get("heartbeat_missing", 0.0) or 0.0) >= 1.0:
            return "pod_heartbeat_silence"
        mem = row.get("mem_mean_pct")
        mem_d = row.get("mem_delta_5m")
        if pd.notna(mem) and float(mem) >= 75.0 and pd.notna(mem_d) and float(mem_d) > 1.5:
            return "memory_leak_oom"
        if float(row.get("error_rate", 0.0) or 0.0) >= 0.10:
            return "cascading_error_storm"
        lat = row.get("p95_latency_ms")
        if pd.notna(lat) and float(lat) >= 250.0:
            return "latency_saturation"
        if float(row.get("ch3_sequence_score", 0.0) or 0.0) >= 0.50:
            return "entity_sequence_anomaly"
        if float(row.get("anomaly_score", 0.0) or 0.0) >= 0.40:
            return "metric_drift"
        return "nominal"

    def predict_incident(
        self,
        case_id: str,
        windows_df: pd.DataFrame,
        findings: list[AnomalyFinding],
        correlation: CorrelationResult,
        current_window_index: int,
        correlation_agent: CorrelationAgent | None = None,
        service_edges: list[dict[str, Any]] | None = None,
    ) -> FailurePrediction:
        """Produce a calibrated, state-machine-gated `FailurePrediction` at `current_window_index`."""
        # Bounded causal lookback (>=45m) preserves 30m rolling/15m EWMA & state machine while staying <10ms on long traces
        win_floor = max(0, current_window_index - 45)
        hist_win = windows_df[
            (windows_df["window_index"] >= win_floor) & (windows_df["window_index"] <= current_window_index)
        ]
        hist_findings = [
            f for f in findings if win_floor <= f.window_index <= current_window_index
        ]

        feat_df = build_predictor_feature_frame(
            hist_win,
            hist_findings,
            correlation_agent=correlation_agent,
            service_edges=service_edges,
        )
        cur_feat = feat_df[feat_df["window_index"] == current_window_index]
        if cur_feat.empty:
            return FailurePrediction(
                incident_id=f"{case_id}-w{current_window_index:04d}",
                target_service="unknown",
                affected_services=[],
                failure_probability=0.05,
                raw_probability=0.05,
                risk_level="Low",
                ttf_minutes=None,
                ttf_low_minutes=None,
                ttf_high_minutes=None,
                ttf_metric=None,
                ttf_status="no trend",
                horizon_probabilities={},
                alert_active=False,
                risk_pattern="nominal",
                model_variant=self.model_variant,
                shap_drivers=[],
                shap_groups=[],
                explanation="No telemetry available at current window.",
            )

        raw_cur = self.predict_raw_proba_frame(cur_feat, horizon=15)
        cal_cur = (
            self._apply_calibration(raw_cur, horizon=15)
            if (self.is_fitted and self.checksum_verified and raw_cur.size > 0)
            else raw_cur
        )
        cur_feat = cur_feat.copy()
        cur_feat["_raw_prob"] = raw_cur
        cur_feat["_prob"] = cal_cur

        cur_findings_map = {
            f.service: f for f in hist_findings if f.window_index == current_window_index
        }
        for idx, r in enumerate(cur_feat.itertuples(index=False)):
            cf = cur_findings_map.get(str(r.service))
            if cf is not None and cf.category == "BENIGN_SPIKE_SUPPRESSED":
                cur_feat.iloc[idx, cur_feat.columns.get_loc("_prob")] = min(float(cur_feat.iloc[idx]["_prob"]), 0.15)

        if correlation.root_cause_service and correlation.root_cause_service in set(cur_feat["service"]):
            target_row = cur_feat[cur_feat["service"] == correlation.root_cause_service].iloc[[0]]
        else:
            target_row = cur_feat.sort_values("_prob", ascending=False).iloc[[0]]

        target_service = str(target_row["service"].iloc[0])
        prob = round(float(target_row["_prob"].iloc[0]), 4)
        raw_prob = round(float(target_row["_raw_prob"].iloc[0]), 4)
        tf = cur_findings_map.get(target_service)

        # Evaluate causal alert state machine (k-of-n, hysteresis, cooldown) on target_service history
        svc_feat_hist = feat_df[feat_df["service"] == target_service].sort_values("window_index")
        svc_probs = self.predict_proba_frame(svc_feat_hist, horizon=15, calibrated=True)
        svc_findings_map = {
            f.window_index: f for f in hist_findings if f.service == target_service
        }
        benign_mask = np.array(
            [
                (svc_findings_map.get(int(w)) is not None and svc_findings_map[int(w)].category == "BENIGN_SPIKE_SUPPRESSED")
                for w in svc_feat_hist["window_index"].tolist()
            ],
            dtype=bool,
        )
        crit_mask = np.array(
            [
                (svc_findings_map.get(int(w)) is not None and svc_findings_map[int(w)].category == "HEARTBEAT_SILENCE")
                for w in svc_feat_hist["window_index"].tolist()
            ],
            dtype=bool,
        )
        hi_thr = float(getattr(self, "high_threshold", 0.68))
        med_thr = float(getattr(self, "medium_threshold", 0.42))
        # Keep heartbeat silence in High calibrated band (without spuriously claiming 100%)
        if tf is not None and tf.category == "HEARTBEAT_SILENCE" and prob < hi_thr:
            prob = round(max(prob, min(0.95, max(hi_thr + 0.05, 0.78))), 4)

        alerts = apply_alert_state_machine(
            svc_probs,
            enter_threshold=med_thr,
            exit_threshold=max(0.20, med_thr - 0.12),
            k=2,
            n=3,
            cooldown_windows=4,
            benign_mask=benign_mask,
            critical_override_mask=crit_mask,
            critical_prob_threshold=max(0.82, hi_thr),
        )
        alert_active = bool(alerts[-1]) if len(alerts) > 0 else False

        risk_level = risk_level_from_probability(
            prob,
            high_threshold=hi_thr,
            medium_threshold=med_thr,
        )
        # If benign suppressed, force Low risk
        if tf is not None and tf.category == "BENIGN_SPIKE_SUPPRESSED":
            risk_level = "Low"
            alert_active = False

        drivers, shap_groups = self._extract_shap_drivers_and_groups(target_row, top_k=5)
        risk_pattern = self._infer_risk_pattern(target_row, tf)
        horizon_probs = self.predict_all_horizons(target_row)
        if tf is not None and tf.category == "BENIGN_SPIKE_SUPPRESSED":
            horizon_probs = {k: min(v, 0.15) for k, v in horizon_probs.items()}

        svc_hist = hist_win[hist_win["service"] == target_service]
        ttf_fc = estimate_threshold_crossing_ttf(svc_hist, risk_level=risk_level)

        affected = list(correlation.affected_services) if correlation.affected_services else (
            [target_service] if risk_level != "Low" else []
        )

        top_driver_str = ", ".join(
            f"{d.display_name} ({d.shap_impact:+.2f})" for d in drivers[:3]
        )
        ttf_clause = (
            f" Estimated TTF: {ttf_fc.low_minutes:.1f}-{ttf_fc.high_minutes:.1f} min "
            f"(exp {ttf_fc.expected_minutes:.1f}m) via {ttf_fc.metric}."
            if ttf_fc.expected_minutes is not None and ttf_fc.metric is not None
            else " TTF: no trend."
        )
        explanation = (
            f"{risk_level} failure risk ({prob:.1%}) on {target_service} "
            f"[{risk_pattern}]. Top TreeSHAP drivers: {top_driver_str}.{ttf_clause}"
        )

        return FailurePrediction(
            incident_id=f"{case_id}-w{current_window_index:04d}-{target_service}",
            target_service=target_service,
            affected_services=affected,
            failure_probability=prob,
            raw_probability=raw_prob,
            risk_level=risk_level,
            ttf_minutes=ttf_fc.expected_minutes,
            ttf_low_minutes=ttf_fc.low_minutes,
            ttf_high_minutes=ttf_fc.high_minutes,
            ttf_metric=ttf_fc.metric,
            ttf_status=ttf_fc.status,
            horizon_probabilities=horizon_probs,
            alert_active=alert_active,
            risk_pattern=risk_pattern,
            model_variant=self.model_variant if (self.is_fitted and self.checksum_verified) else "analytical_fallback",
            shap_drivers=drivers,
            shap_groups=shap_groups,
            explanation=explanation,
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: Path, verify_checksum: bool = True) -> "PredictorAgent":
        if not path.exists():
            logger.warning("Predictor artifact %s not found; using analytical fallback.", path)
            fb = cls()
            fb.model_variant = "analytical_fallback"
            fb.checksum_verified = False
            return fb

        if verify_checksum and not verify_model_checksum(path):
            logger.error("SHA-256 verification FAILED for %s; activating safe analytical fallback.", path)
            fb = cls()
            fb.model_variant = "analytical_fallback"
            fb.checksum_verified = False
            return fb

        obj = joblib.load(path)
        if not isinstance(obj, cls):
            raise TypeError(f"Expected PredictorAgent in {path}, got {type(obj)}")
        # Backward compatibility for older pickled PredictorAgent versions
        if not hasattr(obj, "horizon_models"):
            obj.horizon_models = {15: obj.model} if getattr(obj, "model", None) is not None else {}
        if not hasattr(obj, "calibrators"):
            obj.calibrators = {}
        if not hasattr(obj, "high_threshold"):
            obj.high_threshold = 0.68
        if not hasattr(obj, "medium_threshold"):
            obj.medium_threshold = 0.42
        if not hasattr(obj, "calibration_summary"):
            obj.calibration_summary = {}
        if not hasattr(obj, "cv_summary"):
            obj.cv_summary = {}
        if not hasattr(obj, "feature_names"):
            obj.feature_names = list(FEATURE_NAMES)
        obj.checksum_verified = True
        return obj
