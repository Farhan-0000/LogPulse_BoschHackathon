"""Classical Statistical Baseline (3-sigma Z-score + Static Thresholds) for Comparative Ablation."""

from __future__ import annotations

import math
from src.schemas import TelemetryWindow


class StaticZScoreBaseline:
    """Classical volume 3-sigma Z-score + static error/CPU rules.
    Suffers from false alarms on benign high-throughput bursts (Scenario 5) and late detection on slow leaks.
    """

    def __init__(self) -> None:
        self._vol_stats: dict[str, tuple[float, float]] = {}

    def fit_baseline(self, baseline_windows: list[TelemetryWindow]) -> None:
        by_svc: dict[str, list[int]] = {}
        for w in baseline_windows:
            by_svc.setdefault(w.service, []).append(w.log_volume)
        for svc, vols in by_svc.items():
            mean = sum(vols) / len(vols)
            var = sum((v - mean) ** 2 for v in vols) / max(1, len(vols))
            std = max(1.0, math.sqrt(var))
            self._vol_stats[svc] = (mean, std)

    def is_anomalous(self, w: TelemetryWindow) -> bool:
        mean, std = self._vol_stats.get(w.service, (4.0, 1.5))
        vol_z = (w.log_volume - mean) / std
        # Triggers naively on raw volume z-score > 3.0 OR hard static thresholds
        return (
            vol_z > 3.0
            or w.error_rate >= 0.20
            or w.cpu_mean_pct >= 85.0
            or w.mem_mean_pct >= 88.0
            or w.p95_latency_ms >= 350.0
        )
