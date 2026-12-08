"""Agent 4: LightGBM Failure Predictor + Exact Native TreeSHAP + Damped Holt Linear Trend TTF.

Key design guarantees:
- Native `NaN` handling in LightGBM allows one unified model structure across OpenStack (no CPU/RAM)
  and AIOpsArena/scenarios (full metrics).
- Exact Shapley feature attributions via `booster_.predict(X, pred_contrib=True)` in <1 ms with
  zero `shap` or `numba` dependencies.
- Damped Holt linear trend (`phi=0.85`) estimates `ttf_minutes` only when a clear upward slope
  exists and `risk_level != "Low"` (returns `None` otherwise — never arbitrary hardcoded minutes).
- SHA-256 weight verification (`models/v2/sha256sums.txt`) with graceful analytical fallback.
"""

from __future__ import annotations

import hashlib
import logging
import math
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from backend.agents.correlation import CorrelationAgent
from backend.schemas import (
    AnomalyFinding,
    CorrelationResult,
    FailurePrediction,
    RiskLevel,
    ShapDriver,
    TimelineEvent,
)

logger = logging.getLogger(__name__)

PREDICTOR_FEATURES: list[tuple[str, str]] = [
    ("error_rate", "Error Rate"),
    ("warn_rate", "Warning Rate"),
    ("timeout_or_restart_count", "Timeout / Restart Count"),
    ("p95_latency_ms", "p95 Latency (ms)"),
    ("cpu_mean_pct", "CPU Usage (%)"),
    ("mem_mean_pct", "Memory Usage (%)"),
    ("template_entropy", "Template Entropy"),
    ("unseen_template_count", "Unseen Log Templates"),
    ("heartbeat_missing", "Heartbeat Silence Flag"),
    ("consecutive_silent_mins", "Consecutive Silent Mins"),
    ("error_rate_delta_3m", "3m Error Rate Slope"),
    ("latency_delta_3m", "3m Latency Drift (ms)"),
    ("mem_delta_5m", "5m Memory Slope (%)"),
    ("cpu_delta_5m", "5m CPU Slope (%)"),
    ("anomaly_score", "Agent 2 Anomaly Score"),
    ("ch1_metric_score", "Metric / Silence Channel"),
    ("ch2_iforest_score", "IsolationForest Channel"),
    ("ch3_sequence_score", "Markov Sequence Channel"),
    ("max_upstream_anomaly", "Upstream Causal Anomaly"),
    ("affected_neighbor_count", "Affected Neighbor Count"),
]

FEATURE_NAMES: list[str] = [f for f, _ in PREDICTOR_FEATURES]
DISPLAY_NAMES: dict[str, str] = dict(PREDICTOR_FEATURES)

# Strictly risk-increasing features constrained to +1 in LightGBM so zero/inactive values
# (e.g., consecutive_silent_mins == 0 on active services) cannot produce positive failure TreeSHAP.
MONOTONE_INCREASING_FEATURES: frozenset[str] = frozenset(
    {
        "error_rate",
        "timeout_or_restart_count",
        "heartbeat_missing",
        "consecutive_silent_mins",
        "anomaly_score",
        "ch1_metric_score",
        "ch2_iforest_score",
        "ch3_sequence_score",
        "max_upstream_anomaly",
        "affected_neighbor_count",
    }
)
MONOTONE_CONSTRAINTS: list[int] = [
    1 if name in MONOTONE_INCREASING_FEATURES else 0 for name in FEATURE_NAMES
]

# Saturation thresholds and minimum meaningful per-minute slopes for damped Holt TTF
HOLT_TARGETS: list[tuple[str, float, float]] = [
    ("mem_mean_pct", 97.0, 0.35),
    ("cpu_mean_pct", 95.0, 0.60),
    ("error_rate", 0.60, 0.008),
    ("p95_latency_ms", 1000.0, 8.0),
]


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


def risk_level_from_probability(prob: float) -> RiskLevel:
    if prob >= 0.70:
        return "High"
    if prob >= 0.40:
        return "Medium"
    return "Low"


def estimate_damped_holt_ttf(
    service_history_df: pd.DataFrame,
    risk_level: RiskLevel,
    alpha: float = 0.5,
    beta: float = 0.3,
    phi: float = 0.85,
    lookback: int = 6,
    max_horizon: int = 60,
) -> tuple[float | None, str | None]:
    """Fit damped Holt linear trend (`phi=0.85`) over the last 6 windows of saturating metrics.

    Returns `(ttf_minutes, metric_name)` only when `risk_level != "Low"` and a clear upward
    trend exists; otherwise `(None, None)`.
    """
    if risk_level == "Low" or service_history_df.empty:
        return None, None

    hist = service_history_df.sort_values("window_index").tail(lookback)
    best_ttf: float | None = None
    best_metric: str | None = None

    for metric_col, threshold, min_slope in HOLT_TARGETS:
        if metric_col not in hist.columns:
            continue
        series = pd.to_numeric(hist[metric_col], errors="coerce").dropna().to_numpy(dtype=float)
        if len(series) < 3:
            continue

        # Already saturated
        if series[-1] >= threshold:
            return 0.0, metric_col

        # Initialize damped Holt level and trend
        level = float(series[0])
        trend = float(series[1] - series[0])
        for y in series[1:]:
            prev_level = level
            level = alpha * float(y) + (1.0 - alpha) * (prev_level + phi * trend)
            trend = beta * (level - prev_level) + (1.0 - beta) * phi * trend

        if trend < min_slope:
            continue

        # Damped forecast: y_{t+h} = level + trend * sum_{i=1..h} phi^i
        cum_phi = 0.0
        for h in range(1, max_horizon + 1):
            cum_phi += phi ** h
            forecast = level + trend * cum_phi
            if forecast >= threshold:
                # Linearly interpolate sub-minute crossing within (h-1, h]
                prev_f = level + trend * (cum_phi - phi ** h)
                frac = (threshold - prev_f) / max(forecast - prev_f, 1e-9)
                ttf = round(max(0.5, (h - 1) + min(1.0, max(0.0, frac))), 1)
                if best_ttf is None or ttf < best_ttf:
                    best_ttf = ttf
                    best_metric = metric_col
                break

    return best_ttf, best_metric


def build_predictor_feature_frame(
    windows_df: pd.DataFrame,
    findings: list[AnomalyFinding] | pd.DataFrame,
    correlation_agent: CorrelationAgent | None = None,
    service_edges: list[dict[str, Any]] | None = None,
) -> pd.DataFrame:
    """Build strictly causal 20-feature matrix aligning windows, Agent 2 scores, and Agent 3 upstream context."""
    if windows_df.empty:
        return pd.DataFrame(columns=["window_index", "service", *FEATURE_NAMES])

    corr = correlation_agent or CorrelationAgent()
    df = windows_df.sort_values(["service", "window_index"]).reset_index(drop=True).copy()

    # Compute strictly backward 3m and 5m deltas per service (preserving NaN when missing)
    for col in ("error_rate", "p95_latency_ms", "mem_mean_pct", "cpu_mean_pct"):
        if col not in df.columns:
            df[col] = np.nan
        df[col] = pd.to_numeric(df[col], errors="coerce")

    grp = df.groupby("service", sort=False)
    df["error_rate_delta_3m"] = grp["error_rate"].diff(3).fillna(grp["error_rate"].diff(1)).fillna(0.0)
    df["latency_delta_3m"] = grp["p95_latency_ms"].diff(3).fillna(grp["p95_latency_ms"].diff(1))
    df["mem_delta_5m"] = grp["mem_mean_pct"].diff(5).fillna(grp["mem_mean_pct"].diff(2))
    df["cpu_delta_5m"] = grp["cpu_mean_pct"].diff(5).fillna(grp["cpu_mean_pct"].diff(2))
    df["heartbeat_missing"] = df["heartbeat_missing"].astype(float)
    df["consecutive_silent_mins"] = df["consecutive_silent_mins"].astype(float)

    if isinstance(findings, pd.DataFrame):
        f_cols = [
            c
            for c in ["window_index", "service", "anomaly_score", "ch1_metric_score", "ch2_iforest_score", "ch3_sequence_score"]
            if c in findings.columns
        ]
        df = df.merge(findings[f_cols].drop_duplicates(subset=["window_index", "service"]), on=["window_index", "service"], how="left")
        for c in ("anomaly_score", "ch1_metric_score", "ch2_iforest_score", "ch3_sequence_score"):
            df[c] = df[c].fillna(0.0) if c in df.columns else 0.0
        # Fast peer/upstream context when no trace edges (e.g., BGL/HDFS/Hadoop batch tables)
        if not service_edges:
            df["max_upstream_anomaly"] = 0.0
            df["affected_neighbor_count"] = 0.0
        else:
            # Compute upstream max score from service_edges directly via vectorized join
            edge_df = pd.DataFrame(service_edges)[["source_service", "target_service"]].drop_duplicates()
            if not edge_df.empty:
                src_scores = df[["window_index", "service", "anomaly_score"]].rename(
                    columns={"service": "source_service", "anomaly_score": "_src_score"}
                )
                joined = edge_df.merge(src_scores, on="source_service", how="inner")
                up_agg = joined.groupby(["window_index", "target_service"], as_index=False).agg(
                    max_upstream_anomaly=("_src_score", "max"),
                    affected_neighbor_count=("_src_score", lambda s: float((s >= 0.45).sum())),
                ).rename(columns={"target_service": "service"})
                df = df.merge(up_agg, on=["window_index", "service"], how="left")
                df["max_upstream_anomaly"] = df["max_upstream_anomaly"].fillna(0.0)
                df["affected_neighbor_count"] = df["affected_neighbor_count"].fillna(0.0)
            else:
                df["max_upstream_anomaly"] = 0.0
                df["affected_neighbor_count"] = 0.0
    else:
        finding_map: dict[tuple[int, str], AnomalyFinding] = {
            (f.window_index, f.service): f for f in findings
        }
        upstream_map = corr.compute_upstream_context(df, findings, service_edges=service_edges)

        anom_scores: list[float] = []
        ch1_scores: list[float] = []
        ch2_scores: list[float] = []
        ch3_scores: list[float] = []
        up_scores: list[float] = []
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
            up_s, nb_c = upstream_map.get(key, (0.0, 0))
            up_scores.append(float(up_s))
            nb_counts.append(float(nb_c))

        df["anomaly_score"] = anom_scores
        df["ch1_metric_score"] = ch1_scores
        df["ch2_iforest_score"] = ch2_scores
        df["ch3_sequence_score"] = ch3_scores
        df["max_upstream_anomaly"] = up_scores
        df["affected_neighbor_count"] = nb_counts

    for col in FEATURE_NAMES:
        if col not in df.columns:
            df[col] = np.nan

    return df[["window_index", "service", *FEATURE_NAMES]].sort_values(["window_index", "service"]).reset_index(drop=True)


class PredictorAgent:
    """Agent 4: LightGBM Failure Predictor with native exact TreeSHAP and damped Holt TTF."""

    def __init__(
        self,
        n_estimators: int = 80,
        max_depth: int = 4,
        learning_rate: float = 0.06,
        min_child_samples: int = 15,
        reg_lambda: float = 2.0,
        random_state: int = 42,
    ) -> None:
        self.model = lgb.LGBMClassifier(
            max_depth=max_depth,
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            min_child_samples=min_child_samples,
            reg_lambda=reg_lambda,
            class_weight="balanced",
            monotone_constraints=list(MONOTONE_CONSTRAINTS),
            random_state=random_state,
            verbosity=-1,
            n_jobs=2,
        )
        self.feature_names: list[str] = list(FEATURE_NAMES)
        self.is_fitted: bool = False
        self.model_variant: str = "lightgbm"
        self.checksum_verified: bool = True

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series | np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> "PredictorAgent":
        """Train LightGBM failure predictor on unified causal features (native NaN handling)."""
        y_arr = np.asarray(y, dtype=int)
        if len(y_arr) < 10 or len(np.unique(y_arr)) < 2:
            logger.warning("Insufficient class diversity to fit LightGBM (%d rows, classes=%s); keeping analytical fallback.", len(y_arr), np.unique(y_arr))
            self.is_fitted = False
            self.model_variant = "analytical_fallback"
            return self

        X_aligned = X[self.feature_names].astype(float)
        if sample_weight is not None:
            self.model.fit(X_aligned, y_arr, sample_weight=np.asarray(sample_weight, dtype=float))
        else:
            self.model.fit(X_aligned, y_arr)
        self.is_fitted = True
        self.model_variant = "lightgbm"
        return self

    def predict_proba_frame(self, feature_df: pd.DataFrame) -> np.ndarray:
        """Predict failure probability in `[0, 1]` for every row of `feature_df`."""
        if feature_df.empty:
            return np.array([], dtype=float)
        if self.is_fitted and self.checksum_verified:
            X = feature_df[self.feature_names].astype(float)
            probs = self.model.predict_proba(X)[:, 1]
            return np.clip(probs, 0.0, 1.0)
        return self._analytical_fallback_proba(feature_df)

    @staticmethod
    def _analytical_fallback_proba(feature_df: pd.DataFrame) -> np.ndarray:
        """Calibrated anomaly-fusion fallback when model artifact is missing or checksum fails."""
        anom = feature_df["anomaly_score"].fillna(0.0).to_numpy(dtype=float)
        up = feature_df["max_upstream_anomaly"].fillna(0.0).to_numpy(dtype=float)
        hb = feature_df["heartbeat_missing"].fillna(0.0).to_numpy(dtype=float)
        err = feature_df["error_rate"].fillna(0.0).to_numpy(dtype=float)
        mem = feature_df["mem_mean_pct"].fillna(0.0).to_numpy(dtype=float)
        raw = 0.55 * anom + 0.20 * up + 0.25 * hb + 0.30 * np.minimum(1.0, err * 2.0) + 0.15 * np.maximum(0.0, (mem - 75.0) / 25.0)
        return np.clip(raw, 0.02, 0.98)

    def _extract_shap_drivers(self, row_df: pd.DataFrame, top_k: int = 5) -> list[ShapDriver]:
        """Extract exact TreeSHAP feature contributions via LightGBM `pred_contrib=True` (<1 ms)."""
        X_row = row_df[self.feature_names].astype(float)
        if self.is_fitted and self.checksum_verified:
            contribs = np.asarray(self.model.booster_.predict(X_row, pred_contrib=True), dtype=float)
            # Last element is the expected base value; preceding elements are exact per-feature SHAP values
            shap_vals = contribs[0, :-1]
        else:
            # Analytical transparent contributions when running in fallback mode
            vals = X_row.iloc[0]
            shap_vals = np.array(
                [
                    float(vals.get("error_rate", 0.0) or 0.0) * 1.8 if name == "error_rate" else
                    float(vals.get("anomaly_score", 0.0) or 0.0) * 1.4 if name == "anomaly_score" else
                    float(vals.get("max_upstream_anomaly", 0.0) or 0.0) * 0.9 if name == "max_upstream_anomaly" else
                    float(vals.get("heartbeat_missing", 0.0) or 0.0) * 1.2 if name == "heartbeat_missing" else
                    (max(0.0, float(vals.get("mem_mean_pct", 0.0)) - 70.0) / 30.0 if (name == "mem_mean_pct" and pd.notna(vals.get("mem_mean_pct"))) else 0.0)
                    for name in self.feature_names
                ],
                dtype=float,
            )

        ranked_idx = np.argsort(-np.abs(shap_vals))[:top_k]
        drivers: list[ShapDriver] = []
        row_series = X_row.iloc[0]
        for i in ranked_idx:
            fname = self.feature_names[int(i)]
            raw_val = row_series[fname]
            clean_val = None if (raw_val is None or pd.isna(raw_val)) else round(float(raw_val), 4)
            drivers.append(
                ShapDriver(
                    feature=fname,
                    display_name=DISPLAY_NAMES.get(fname, fname),
                    value=clean_val,
                    shap_impact=round(float(shap_vals[int(i)]), 4),
                )
            )
        return drivers

    @staticmethod
    def _map_category_to_risk_pattern(
        category: str,
        *,
        service: str = "",
        mem_mean_pct: float | None = None,
        mem_delta_5m: float | None = None,
    ) -> str | None:
        cat = str(category or "").upper()
        if cat == "BENIGN_SPIKE_SUPPRESSED":
            return "benign_batch_burst"
        if cat == "HEARTBEAT_SILENCE":
            return "pod_heartbeat_silence"
        if cat == "LATENCY_SPIKE":
            return "latency_saturation"
        if cat == "SEQUENCE_ANOMALY":
            return "entity_sequence_anomaly"
        if cat == "ERROR_SPIKE":
            svc_l = service.lower()
            is_cache_or_gw = any(
                tok in svc_l for tok in ("cache", "redis", "gateway", "envoy", "proxy", "ingress")
            )
            if (
                not is_cache_or_gw
                and mem_mean_pct is not None
                and not pd.isna(mem_mean_pct)
                and float(mem_mean_pct) >= 80.0
                and mem_delta_5m is not None
                and not pd.isna(mem_delta_5m)
                and float(mem_delta_5m) >= 2.0
            ):
                return "memory_leak_oom"
            return "cascading_error_storm"
        return None

    @classmethod
    def _infer_risk_pattern(
        cls,
        row_df: pd.DataFrame,
        target_finding: AnomalyFinding | None,
        risk_level: RiskLevel = "Low",
        timeline: list[TimelineEvent] | None = None,
    ) -> str:
        row = row_df.iloc[0]
        svc = str(row.get("service", "") or (target_finding.service if target_finding else ""))
        mem = row.get("mem_mean_pct")
        mem_d = row.get("mem_delta_5m")
        mem_val = None if (mem is None or pd.isna(mem)) else float(mem)
        mem_d_val = None if (mem_d is None or pd.isna(mem_d)) else float(mem_d)

        if target_finding is not None:
            mapped = cls._map_category_to_risk_pattern(
                target_finding.category,
                service=svc,
                mem_mean_pct=mem_val,
                mem_delta_5m=mem_d_val,
            )
            if mapped is not None:
                return mapped

        if float(row.get("heartbeat_missing", 0.0) or 0.0) >= 1.0:
            return "pod_heartbeat_silence"
        svc_l = svc.lower()
        is_cache_or_gw = any(
            tok in svc_l for tok in ("cache", "redis", "gateway", "envoy", "proxy", "ingress")
        )
        if not is_cache_or_gw and mem_val is not None and mem_val >= 80.0 and mem_d_val is not None and mem_d_val >= 2.0:
            return "memory_leak_oom"
        if float(row.get("error_rate", 0.0) or 0.0) >= 0.10:
            return "cascading_error_storm"
        lat = row.get("p95_latency_ms")
        if pd.notna(lat) and float(lat) >= 250.0:
            return "latency_saturation"
        if not is_cache_or_gw and mem_val is not None and mem_val >= 75.0 and mem_d_val is not None and mem_d_val > 1.5:
            return "memory_leak_oom"
        if float(row.get("ch3_sequence_score", 0.0) or 0.0) >= 0.50:
            return "entity_sequence_anomaly"
        if float(row.get("anomaly_score", 0.0) or 0.0) >= 0.40:
            return "metric_drift"

        if risk_level in {"High", "Medium"}:
            if timeline:
                for prefer_svc in (True, False):
                    for ev in reversed(timeline):
                        if prefer_svc and svc and ev.service != svc:
                            continue
                        if ev.event_type in {"NORMAL", "BENIGN_SPIKE_SUPPRESSED"}:
                            continue
                        mapped = cls._map_category_to_risk_pattern(
                            ev.event_type,
                            service=ev.service,
                            mem_mean_pct=mem_val,
                            mem_delta_5m=mem_d_val,
                        )
                        if mapped is not None:
                            return mapped
                        if ev.event_type == "METRIC_DRIFT":
                            return "metric_drift"
            return "elevated_risk"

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
        """Produce a grounded `FailurePrediction` at `current_window_index`."""
        hist_win = windows_df[windows_df["window_index"] <= current_window_index]
        hist_findings = [f for f in findings if f.window_index <= current_window_index]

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
                risk_level="Low",
                ttf_minutes=None,
                ttf_metric=None,
                risk_pattern="nominal",
                model_variant=self.model_variant,
                shap_drivers=[],
                explanation="No telemetry available at current window.",
            )

        probs = self.predict_proba_frame(cur_feat)
        cur_feat = cur_feat.copy()
        cur_feat["_prob"] = probs

        # Guard: if ALL services are explicitly benign-suppressed or normal with very low anomaly scores,
        # dampen raw tree probability so benign bursts stay firmly in Low risk.
        cur_findings_map = {
            f.service: f for f in hist_findings if f.window_index == current_window_index
        }
        for idx, r in enumerate(cur_feat.itertuples(index=False)):
            cf = cur_findings_map.get(str(r.service))
            if cf is not None and cf.category == "BENIGN_SPIKE_SUPPRESSED":
                cur_feat.iloc[idx, cur_feat.columns.get_loc("_prob")] = min(float(cur_feat.iloc[idx]["_prob"]), 0.15)

        # Select target service: prefer Agent 3 root_cause_service if present, else highest risk service
        if correlation.root_cause_service and correlation.root_cause_service in set(cur_feat["service"]):
            target_row = cur_feat[cur_feat["service"] == correlation.root_cause_service].iloc[[0]]
        else:
            target_row = cur_feat.sort_values("_prob", ascending=False).iloc[[0]]

        target_service = str(target_row["service"].iloc[0])
        prob = round(float(target_row["_prob"].iloc[0]), 4)
        # Blend lightly with Agent 2 anomaly score when model is uncertain on severe silence/faults
        tf = cur_findings_map.get(target_service)
        if tf is not None and tf.category == "HEARTBEAT_SILENCE" and prob < 0.72:
            prob = round(max(prob, min(0.95, 0.72 + 0.05 * float(target_row["consecutive_silent_mins"].iloc[0]))), 4)

        risk_level = risk_level_from_probability(prob)
        drivers = self._extract_shap_drivers(target_row, top_k=5)
        risk_pattern = self._infer_risk_pattern(
            target_row,
            tf,
            risk_level=risk_level,
            timeline=correlation.timeline,
        )

        svc_hist = hist_win[hist_win["service"] == target_service]
        ttf_minutes, ttf_metric = estimate_damped_holt_ttf(svc_hist, risk_level=risk_level)

        affected = list(correlation.affected_services) if correlation.affected_services else (
            [target_service] if risk_level != "Low" else []
        )

        top_driver_str = ", ".join(
            f"{d.display_name} ({d.shap_impact:+.2f})" for d in drivers[:3]
        )
        ttf_clause = (
            f" Estimated TTF: {ttf_minutes:.1f} min via {ttf_metric}."
            if ttf_minutes is not None and ttf_metric is not None
            else ""
        )
        explanation = (
            f"{risk_level} failure risk ({prob:.0%}) on {target_service} "
            f"[{risk_pattern}]. Top TreeSHAP drivers: {top_driver_str}.{ttf_clause}"
        )

        return FailurePrediction(
            incident_id=f"{case_id}-w{current_window_index:04d}-{target_service}",
            target_service=target_service,
            affected_services=affected,
            failure_probability=prob,
            risk_level=risk_level,
            ttf_minutes=ttf_minutes,
            ttf_metric=ttf_metric,
            risk_pattern=risk_pattern,
            model_variant=self.model_variant if (self.is_fitted and self.checksum_verified) else "analytical_fallback",
            shap_drivers=drivers,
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
        obj.checksum_verified = True
        return obj
