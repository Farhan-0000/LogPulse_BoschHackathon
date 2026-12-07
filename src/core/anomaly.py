"""Agent 2 (AnomalyAgent): Multivariate IsolationForest + EWMA Drift + Benign-Spike Filter."""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import IsolationForest

from src.core.baseline import StaticZScoreBaseline
from src.schemas import AnomalyCategory, AnomalyFinding, TelemetryWindow


class AnomalyAgent:
    """Agent 2: Detects error spikes, resource saturation, latency drift, and rare templates,
    while suppressing false alarms on benign scheduled batch volume spikes.
    """

    agent_id = "agent_2_anomaly"
    agent_name = "AnomalyAgent (IsolationForest + EWMA + Benign-Burst Gate)"

    def __init__(self, score_threshold: float = 0.55) -> None:
        self.score_threshold = score_threshold
        self.baseline = StaticZScoreBaseline()
        self._iforest = IsolationForest(
            n_estimators=80,
            contamination=0.08,
            random_state=42,
        )
        self._fitted = False
        self._baseline_vol: dict[str, float] = {}
        self._baseline_lat: dict[str, float] = {}

    @staticmethod
    def _feature_vec(w: TelemetryWindow, base_lat: float) -> list[float]:
        lat_ratio = w.p95_latency_ms / max(20.0, base_lat)
        return [
            w.error_rate,
            w.warn_rate,
            min(5.0, lat_ratio),
            w.cpu_mean_pct / 100.0,
            w.mem_mean_pct / 100.0,
            min(1.0, w.rare_template_burst / 6.0),
            max(0.0, w.error_slope),
            max(0.0, w.mem_slope / 10.0),
            max(0.0, w.latency_slope / 100.0),
        ]

    def fit(self, calm_windows: list[TelemetryWindow]) -> None:
        if not calm_windows:
            return
        self.baseline.fit_baseline(calm_windows)
        by_svc_vol: dict[str, list[int]] = {}
        by_svc_lat: dict[str, list[float]] = {}
        for w in calm_windows:
            by_svc_vol.setdefault(w.service, []).append(w.log_volume)
            by_svc_lat.setdefault(w.service, []).append(w.p95_latency_ms)

        for svc, vols in by_svc_vol.items():
            self._baseline_vol[svc] = sum(vols) / len(vols)
        for svc, lats in by_svc_lat.items():
            self._baseline_lat[svc] = sum(lats) / len(lats)

        x_calm = np.array(
            [self._feature_vec(w, self._baseline_lat.get(w.service, 50.0)) for w in calm_windows],
            dtype=np.float32,
        )
        self._iforest.fit(x_calm)
        self._fitted = True

    def evaluate_step(self, step_windows: list[TelemetryWindow]) -> list[AnomalyFinding]:
        if not step_windows:
            return []

        base_lats = [self._baseline_lat.get(w.service, 50.0) for w in step_windows]
        x_mat = np.array(
            [self._feature_vec(w, bl) for w, bl in zip(step_windows, base_lats)],
            dtype=np.float32,
        )

        if self._fitted:
            # decision_function: positive = normal, negative = outlier
            raw_df = self._iforest.decision_function(x_mat)
            if_scores = np.clip(0.50 - raw_df * 2.2, 0.0, 1.0)
        else:
            if_scores = np.zeros(len(step_windows), dtype=np.float32)

        findings: list[AnomalyFinding] = []
        for idx, w in enumerate(step_windows):
            base_vol = self._baseline_vol.get(w.service, 4.0)
            base_lat = base_lats[idx]
            lat_ratio = w.p95_latency_ms / max(20.0, base_lat)
            baseline_trig = self.baseline.is_anomalous(w)

            # Benign Spike Gate: high volume (>2.2x) BUT near-zero errors, zero rare templates, stable latency/mem
            is_benign_burst = (
                w.log_volume >= base_vol * 2.2
                and w.error_rate < 0.03
                and w.warn_rate < 0.05
                and w.rare_template_burst == 0
                and lat_ratio < 1.45
                and w.mem_mean_pct < 65.0
            )

            # Composite statistical + ML drift score
            drift_boost = (
                w.error_rate * 0.95
                + w.warn_rate * 0.48
                + max(0.0, (lat_ratio - 1.5) * 0.25)
                + max(0.0, (w.mem_mean_pct - 60.0) / 45.0)
                + max(0.0, w.mem_slope / 14.0)
                + min(0.35, w.rare_template_burst * 0.06)
            )
            score = float(np.clip(0.38 * float(if_scores[idx]) + 0.62 * drift_boost, 0.0, 1.0))

            if is_benign_burst:
                category: AnomalyCategory = "BENIGN_SPIKE_SUPPRESSED"
                is_anom = False
                early_warn = False
                score = min(score, 0.22)
                summary = (
                    f"Benign high-volume batch burst ({w.log_volume} logs vs {base_vol:.0f} baseline) "
                    f"with 0% error shift and stable latency ({w.p95_latency_ms:.0f}ms) — false alarm suppressed."
                )
            elif score >= self.score_threshold:
                is_anom = True
                early_warn = w.error_rate < 0.30 and w.mem_mean_pct < 90.0
                category = self._classify_category(w, lat_ratio)
                summary = self._format_summary(w, category, lat_ratio, early_warn)
            else:
                category = "NORMAL"
                is_anom = False
                early_warn = False
                summary = f"Operating within baseline envelope (p95={w.p95_latency_ms:.0f}ms, mem={w.mem_mean_pct:.0f}%)."

            findings.append(
                AnomalyFinding(
                    window_id=w.window_id,
                    window_index=w.window_index,
                    service=w.service,
                    anomaly_score=round(score, 3),
                    baseline_triggered=baseline_trig,
                    is_anomalous=is_anom,
                    category=category,
                    early_warning=early_warn,
                    summary=summary,
                    evidence_log_ids=w.sample_log_ids[:4],
                    metric_evidence={
                        "log_volume": float(w.log_volume),
                        "error_rate": w.error_rate,
                        "warn_rate": w.warn_rate,
                        "error_count": float(w.error_count),
                        "rare_template_burst": float(w.rare_template_burst),
                        "p95_latency_ms": w.p95_latency_ms,
                        "latency_slope": w.latency_slope,
                        "error_slope": w.error_slope,
                        "cpu_mean_pct": w.cpu_mean_pct,
                        "mem_mean_pct": w.mem_mean_pct,
                        "mem_slope": w.mem_slope,
                    },
                )
            )
        return findings

    @staticmethod
    def _classify_category(w: TelemetryWindow, lat_ratio: float) -> AnomalyCategory:
        if w.mem_mean_pct >= 66.0 and w.mem_slope >= 2.5 and w.error_rate < 0.25:
            return "RESOURCE_SATURATION"
        if w.error_rate >= 0.18 or w.error_slope >= 0.12:
            return "ERROR_SPIKE"
        if lat_ratio >= 2.3 and w.error_rate < 0.18:
            return "LATENCY_DRIFT"
        if w.mem_mean_pct >= 78.0 or w.cpu_mean_pct >= 80.0:
            return "RESOURCE_SATURATION"
        return "RARE_TEMPLATE_BURST"

    @staticmethod
    def _format_summary(
        w: TelemetryWindow, cat: AnomalyCategory, lat_ratio: float, early_warn: bool
    ) -> str:
        prefix = "EARLY WARNING: " if early_warn else "CRITICAL ANOMALY: "
        if cat == "RESOURCE_SATURATION":
            return (
                f"{prefix}{w.service} memory={w.mem_mean_pct:.1f}% (slope +{w.mem_slope:.1f}%/win), "
                f"CPU={w.cpu_mean_pct:.1f}%, p95={w.p95_latency_ms:.0f}ms."
            )
        if cat == "ERROR_SPIKE":
            return (
                f"{prefix}{w.service} error rate jumped to {w.error_rate * 100:.1f}% "
                f"({w.error_count} errors, {w.restart_or_timeout_count} timeout/lock events)."
            )
        if cat == "LATENCY_DRIFT":
            return (
                f"{prefix}{w.service} p95 latency climbed to {w.p95_latency_ms:.0f}ms "
                f"({lat_ratio:.1f}x baseline SLA)."
            )
        return (
            f"{prefix}{w.service} emitted {w.rare_template_burst} non-baseline warning/exception templates "
            f"(p95={w.p95_latency_ms:.0f}ms)."
        )
