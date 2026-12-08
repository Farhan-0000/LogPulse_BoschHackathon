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

    def score_dataframe_fast(self, windows_df: pd.DataFrame) -> pd.DataFrame:
        """Vectorized equivalent of `score_dataframe` returning `[window_index, service, baseline_triggered, base_score]`."""
        if windows_df.empty:
            return pd.DataFrame(columns=["window_index", "service", "baseline_triggered", "base_score"])

        df = windows_df.sort_values(["service", "window_index"]).reset_index(drop=True)
        z_vols = np.zeros(len(df), dtype=float)
        for _, grp in df.groupby("service", sort=False):
            idxs = grp.index.to_numpy()
            vols = grp["log_volume"].astype(float).to_numpy()
            L = len(vols)
            if L <= self.min_history:
                continue
            prefix_end = min(L, self.history)
            for pos in range(self.min_history, prefix_end):
                past = vols[:pos]
                mv = float(np.mean(past))
                sv = float(np.std(past))
                if sv > 1e-6:
                    z_vols[idxs[pos]] = (vols[pos] - mv) / sv
                elif vols[pos] > mv * 2.0 and mv > 0:
                    z_vols[idxs[pos]] = 4.0
            if L > self.history:
                win = np.lib.stride_tricks.sliding_window_view(vols[:-1], self.history)
                mv = np.mean(win, axis=1)
                sv = np.std(win, axis=1)
                cur = vols[self.history :]
                zv = np.where(
                    sv > 1e-6,
                    (cur - mv) / np.where(sv > 1e-6, sv, 1.0),
                    np.where((cur > mv * 2.0) & (mv > 0.0), 4.0, 0.0),
                )
                z_vols[idxs[self.history :]] = zv

        err = pd.to_numeric(df["error_rate"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        cpu = pd.to_numeric(df["cpu_mean_pct"], errors="coerce").to_numpy(dtype=float) if "cpu_mean_pct" in df.columns else np.full(len(df), np.nan)
        mem = pd.to_numeric(df["mem_mean_pct"], errors="coerce").to_numpy(dtype=float) if "mem_mean_pct" in df.columns else np.full(len(df), np.nan)
        lat = pd.to_numeric(df["p95_latency_ms"], errors="coerce").to_numpy(dtype=float) if "p95_latency_ms" in df.columns else np.full(len(df), np.nan)

        trig = (
            (z_vols >= self.z_threshold)
            | (err >= self.error_rate_threshold)
            | ((~np.isnan(cpu)) & (cpu >= self.cpu_threshold))
            | ((~np.isnan(mem)) & (mem >= self.mem_threshold))
            | ((~np.isnan(lat)) & (lat >= self.latency_threshold_ms))
        )
        raw_score = np.maximum(
            np.minimum(1.0, np.maximum(0.0, z_vols) / 6.0),
            np.where(err > 0.0, np.minimum(1.0, err / max(self.error_rate_threshold, 1e-6) * 0.6), 0.0),
        )
        raw_score = np.maximum(raw_score, np.where(trig, 0.85, 0.05))
        score = np.round(np.clip(np.where(trig, raw_score, np.minimum(0.35, raw_score)), 0.0, 1.0), 4)
        return pd.DataFrame(
            {
                "window_index": df["window_index"].astype(int).to_numpy(),
                "service": df["service"].astype(str).to_numpy(),
                "baseline_triggered": trig.astype(int),
                "base_score": score,
            }
        )
