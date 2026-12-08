"""Classical 3-sigma Z-score & static threshold baseline for ablation comparison."""

from __future__ import annotations

import json
import math
from typing import Any

import numpy as np
import pandas as pd

from backend.schemas import AnomalyCategory, AnomalyFinding


def _parse_sample_ids(raw: Any) -> list[str]:
    if isinstance(raw, list):
        return [str(x) for x in raw]
    if isinstance(raw, str) and raw:
        try:
            parsed = json.loads(raw)
            return [str(x) for x in parsed] if isinstance(parsed, list) else []
        except json.JSONDecodeError:
            return []
    return []


def _opt_float(val: Any) -> float | None:
    if val is None or pd.isna(val):
        return None
    f = float(val)
    return None if math.isnan(f) else f


class StaticZScoreBaseline:
    """Classical 3-sigma rolling log-volume + static error/CPU/mem/latency threshold detector.

    Intentionally lacks a benign-burst suppression gate and sequence modeling so ablations
    faithfully measure alert fatigue vs. LogPulse's 3-channel calibrated AnomalyAgent.
    """

    def __init__(
        self,
        history: int = 30,
        min_history: int = 6,
        z_threshold: float = 3.0,
        error_rate_threshold: float = 0.10,
        cpu_threshold: float = 85.0,
        mem_threshold: float = 85.0,
        latency_threshold_ms: float = 400.0,
    ) -> None:
        self.history = history
        self.min_history = min_history
        self.z_threshold = z_threshold
        self.error_rate_threshold = error_rate_threshold
        self.cpu_threshold = cpu_threshold
        self.mem_threshold = mem_threshold
        self.latency_threshold_ms = latency_threshold_ms

    def score_dataframe(self, windows_df: pd.DataFrame) -> list[AnomalyFinding]:
        """Evaluate every `(window_index, service)` row using strictly past-only 3-sigma + static rules."""
        if windows_df.empty:
            return []

        df = windows_df.sort_values(["service", "window_index"]).reset_index(drop=True)
        findings: list[AnomalyFinding] = []

        for service, grp in df.groupby("service", sort=False):
            vols = grp["log_volume"].astype(float).to_numpy()
            for pos, row in enumerate(grp.itertuples(index=False)):
                reasons: list[str] = []
                z_vol = 0.0
                if pos >= self.min_history:
                    past = vols[max(0, pos - self.history) : pos]
                    mean_v = float(np.mean(past))
                    std_v = float(np.std(past))
                    if std_v > 1e-6:
                        z_vol = (vols[pos] - mean_v) / std_v
                    elif vols[pos] > mean_v * 2.0 and mean_v > 0:
                        z_vol = 4.0
                    if z_vol >= self.z_threshold:
                        reasons.append(f"volume z={z_vol:.1f}>={self.z_threshold:.1f}")

                err_rate = float(row.error_rate)
                cpu = _opt_float(getattr(row, "cpu_mean_pct", None))
                mem = _opt_float(getattr(row, "mem_mean_pct", None))
                lat = _opt_float(getattr(row, "p95_latency_ms", None))

                if err_rate >= self.error_rate_threshold:
                    reasons.append(f"error_rate={err_rate:.2f}")
                if cpu is not None and cpu >= self.cpu_threshold:
                    reasons.append(f"cpu={cpu:.1f}%")
                if mem is not None and mem >= self.mem_threshold:
                    reasons.append(f"mem={mem:.1f}%")
                if lat is not None and lat >= self.latency_threshold_ms:
                    reasons.append(f"p95_lat={lat:.1f}ms")

                triggered = len(reasons) > 0
                raw_score = max(
                    min(1.0, max(0.0, z_vol) / 6.0),
                    min(1.0, err_rate / max(self.error_rate_threshold, 1e-6) * 0.6) if err_rate > 0 else 0.0,
                    0.85 if triggered else 0.05,
                )
                score = round(min(1.0, max(0.0, raw_score if triggered else min(0.35, raw_score))), 4)

                category: AnomalyCategory = "NORMAL"
                if triggered:
                    if err_rate >= self.error_rate_threshold:
                        category = "ERROR_SPIKE"
                    elif lat is not None and lat >= self.latency_threshold_ms:
                        category = "LATENCY_SPIKE"
                    else:
                        category = "METRIC_DRIFT"

                findings.append(
                    AnomalyFinding(
                        window_index=int(row.window_index),
                        service=str(service),
                        anomaly_score=score,
                        channel_scores={"static_zscore": score},
                        baseline_triggered=triggered,
                        is_anomalous=triggered,
                        category=category,
                        early_warning=False,
                        summary=(
                            f"Baseline triggered on {service}: {', '.join(reasons)}"
                            if triggered
                            else f"{service} within static thresholds"
                        ),
                        evidence_log_ids=_parse_sample_ids(getattr(row, "sample_log_ids", "[]")),
                        metric_evidence={
                            "error_rate": err_rate,
                            "p95_latency_ms": lat,
                            "cpu_mean_pct": cpu,
                            "mem_mean_pct": mem,
                            "log_volume": float(row.log_volume),
                        },
                    )
                )

        findings.sort(key=lambda f: (f.window_index, f.service))
        return findings
