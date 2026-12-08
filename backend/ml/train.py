"""Explicit CLI trainer for LogPulse Agents 2 and 4 with cross-platform file locking & SHA-256 checksums.

Trains:
1. `anomaly_aiops.joblib`     — 3-channel calibrated AnomalyAgent on clean AIOpsArena train rows.
2. `anomaly_openstack.joblib` — 3-channel AnomalyAgent + Order-1 Markov scorer on clean OpenStack normal1/2.
3. `anomaly_scenarios.joblib` — 3-channel calibrated AnomalyAgent on clean scenario warmup windows.
4. `predictor_real_lgbm.joblib` — LightGBM failure predictor trained STRICTLY on real training splits (zero scenario/test leakage).
5. `predictor_lgbm.joblib`    — Unified runtime LightGBM failure predictor (real train splits + scenarios) for live dashboard playback.

Writes `models/v2/sha256sums.txt` and `models/v2/train_manifest.json`.

Usage:
    python -m backend.ml.train --smoke
    python -m backend.ml.train
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import pandas as pd

from backend.agents.anomaly import AnomalyAgent
from backend.agents.correlation import CorrelationAgent
from backend.agents.predictor import PredictorAgent, build_predictor_feature_frame, compute_file_sha256
from backend.config import Settings, get_settings
from backend.ingest.store import LogPulseStore

logger = logging.getLogger("backend.ml.train")


@contextmanager
def cross_platform_file_lock(lock_path: Path) -> Iterator[None]:
    """Acquire an exclusive non-blocking OS file lock using `msvcrt` (Windows) or `fcntl` (POSIX)."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fh = lock_path.open("a+b")
    try:
        fh.seek(0)
        if os.name == "nt":
            import msvcrt

            if lock_path.stat().st_size == 0:
                fh.write(b"0")
                fh.flush()
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        try:
            fh.seek(0)
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        fh.close()


def _write_sha256sums(models_dir: Path) -> dict[str, str]:
    checksums: dict[str, str] = {}
    lines: list[str] = []
    for artifact in sorted(models_dir.glob("*.joblib")):
        digest = compute_file_sha256(artifact)
        checksums[artifact.name] = digest
        lines.append(f"{digest}  {artifact.name}")
    (models_dir / "sha256sums.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return checksums


def _load_edges(store: LogPulseStore | None, case_id: str, processed_dir: Path) -> list[dict[str, Any]]:
    if store is not None:
        edges = store.get_service_edges(case_id)
        if edges:
            return edges
    for candidate in [
        processed_dir / case_id / "service_edges.parquet",
        processed_dir / "scenarios" / case_id / "service_edges.parquet",
    ]:
        if candidate.exists():
            return pd.read_parquet(candidate).to_dict(orient="records")
    return []


def run_training(
    smoke: bool = False,
    force: bool = False,
    settings: Settings | None = None,
    processed_dir: Path | None = None,
    models_dir: Path | None = None,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Train and checkpoint Agent 2 and Agent 4 artifacts under an exclusive file lock."""
    cfg = settings or get_settings()
    base_data = processed_dir or (cfg.data_dir / "processed" / "v2_smoke" if smoke else cfg.processed_dir)
    out_models = models_dir or (cfg.project_root / "models" / "v2_smoke" if smoke else cfg.models_dir)
    target_db = db_path or (cfg.data_dir / "processed" / "logpulse_v2_smoke.db" if smoke else cfg.db_path)
    splits_dir = base_data / "splits"

    out_models.mkdir(parents=True, exist_ok=True)
    store = LogPulseStore(target_db) if target_db.exists() else None
    corr_agent = CorrelationAgent(topology_path=cfg.topology_path)
    n_est_if = 10 if smoke else 100
    n_est_lgb = 10 if smoke else 80
    min_child = 5 if smoke else 15

    t0 = time.perf_counter()
    trained_summary: dict[str, Any] = {
        "mode": "smoke" if smoke else "full",
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "models_dir": str(out_models),
        "artifacts": {},
    }

    with cross_platform_file_lock(out_models / ".train.lock"):
        # --- 1. Train Agent 2 (AIOpsArena clean train baseline) ---
        aiops_clean_frames: list[pd.DataFrame] = []
        aiops_train_pairs: list[tuple[str, pd.DataFrame, pd.DataFrame]] = []
        for cid in ("aiops_case1", "aiops_case2"):
            wp = base_data / cid / "telemetry_windows.parquet"
            lp = splits_dir / f"{cid}_labels.parquet"
            if not wp.exists() or not lp.exists():
                continue
            wdf = pd.read_parquet(wp)
            ldf = pd.read_parquet(lp)
            if smoke:
                wdf = wdf.head(100).copy()
            merged = wdf.merge(
                ldf[["window_index", "service", "split", "is_fault_active", "is_system_fault_active", "y_horizon_15m"]],
                on=["window_index", "service"],
                how="inner",
            )
            train_part = merged[merged["split"] == "train"].copy()
            clean_part = train_part[train_part["is_system_fault_active"] == 0].copy()
            if not clean_part.empty:
                clean_part["case_id"] = cid
                aiops_clean_frames.append(clean_part)
            if not train_part.empty:
                aiops_train_pairs.append((cid, train_part, wdf))

        aiops_anom_path = out_models / "anomaly_aiops.joblib"
        if force or not aiops_anom_path.exists():
            aiops_agent = AnomalyAgent(alpha=0.015, n_estimators=n_est_if)
            if aiops_clean_frames:
                clean_all = pd.concat(aiops_clean_frames, ignore_index=True)
                aiops_agent.fit(clean_all)
            aiops_agent.save(aiops_anom_path)
            trained_summary["artifacts"]["anomaly_aiops.joblib"] = {
                "status": "trained",
                "clean_rows": sum(len(f) for f in aiops_clean_frames),
                "fused_threshold": aiops_agent.fused_threshold,
            }
        else:
            aiops_agent = AnomalyAgent.load(aiops_anom_path)
            trained_summary["artifacts"]["anomaly_aiops.joblib"] = {"status": "cached"}

        # --- 2. Train Agent 2 (OpenStack normal1 + normal2 + entity sessions) ---
        os_anom_path = out_models / "anomaly_openstack.joblib"
        os_win_frames: list[pd.DataFrame] = []
        os_sess_frames: list[pd.DataFrame] = []
        for cid in ("openstack_normal1", "openstack_normal2"):
            wp = base_data / cid / "telemetry_windows.parquet"
            ep = base_data / cid / "entity_sessions.parquet"
            if wp.exists():
                df = pd.read_parquet(wp)
                df = (df.head(100) if smoke else df).copy()
                df["case_id"] = cid
                os_win_frames.append(df)
            if ep.exists():
                edf = pd.read_parquet(ep)
                os_sess_frames.append(edf.head(100) if smoke else edf)

        if force or not os_anom_path.exists():
            os_agent = AnomalyAgent(alpha=0.01, n_estimators=n_est_if)
            if os_win_frames:
                os_w_all = pd.concat(os_win_frames, ignore_index=True)
                os_s_all = pd.concat(os_sess_frames, ignore_index=True) if os_sess_frames else None
                os_agent.fit(os_w_all, clean_sessions_df=os_s_all)
            os_agent.save(os_anom_path)
            trained_summary["artifacts"]["anomaly_openstack.joblib"] = {
                "status": "trained",
                "clean_windows": sum(len(f) for f in os_win_frames),
                "clean_sessions": sum(len(f) for f in os_sess_frames),
                "entity_threshold": round(os_agent.entity_threshold, 4),
            }
        else:
            os_agent = AnomalyAgent.load(os_anom_path)
            trained_summary["artifacts"]["anomaly_openstack.joblib"] = {"status": "cached"}

        # --- 3. Train Agent 2 (5 Scenarios clean warmup windows w < 10) ---
        sc_anom_path = out_models / "anomaly_scenarios.joblib"
        sc_clean_frames: list[pd.DataFrame] = []
        sc_full_map: dict[str, pd.DataFrame] = {}
        sc_dir = base_data / "scenarios"
        if sc_dir.exists():
            for sub in sorted(sc_dir.iterdir()):
                wp = sub / "telemetry_windows.parquet"
                if wp.exists():
                    wdf = pd.read_parquet(wp)
                    if smoke:
                        wdf = wdf.head(100).copy()
                    sc_full_map[sub.name] = wdf
                    warm = wdf[wdf["window_index"] < 10].copy()
                    if not warm.empty:
                        warm["case_id"] = sub.name
                        sc_clean_frames.append(warm)

        if force or not sc_anom_path.exists():
            sc_agent = AnomalyAgent(alpha=0.02, n_estimators=n_est_if)
            if sc_clean_frames:
                sc_agent.fit(pd.concat(sc_clean_frames, ignore_index=True))
            sc_agent.save(sc_anom_path)
            trained_summary["artifacts"]["anomaly_scenarios.joblib"] = {
                "status": "trained",
                "clean_warmup_rows": sum(len(f) for f in sc_clean_frames),
                "fused_threshold": sc_agent.fused_threshold,
            }
        else:
            sc_agent = AnomalyAgent.load(sc_anom_path)
            trained_summary["artifacts"]["anomaly_scenarios.joblib"] = {"status": "cached"}

        # --- 4. Build Strictly-Real Training Feature Matrix for PredictorAgent ---
        real_feat_parts: list[pd.DataFrame] = []
        real_y_parts: list[pd.Series] = []

        for cid, train_part, _ in aiops_train_pairs:
            edges = _load_edges(store, cid, base_data)
            findings = aiops_agent.score_windows(train_part)
            feat = build_predictor_feature_frame(
                train_part, findings, correlation_agent=corr_agent, service_edges=edges
            )
            aligned = feat.merge(
                train_part[["window_index", "service", "y_horizon_15m"]],
                on=["window_index", "service"],
                how="inner",
            )
            real_feat_parts.append(aligned)
            real_y_parts.append(aligned["y_horizon_15m"].astype(int))

        # Include clean OpenStack normal1 rows (y=0, native NaN CPU/RAM) so LightGBM learns NaN splits
        if os_win_frames:
            os_n1 = os_win_frames[0]
            os_findings = os_agent.score_windows(os_n1)
            os_feat = build_predictor_feature_frame(os_n1, os_findings, correlation_agent=corr_agent)
            os_feat["y_horizon_15m"] = 0
            real_feat_parts.append(os_feat)
            real_y_parts.append(os_feat["y_horizon_15m"].astype(int))

        pred_real_path = out_models / "predictor_real_lgbm.joblib"
        if force or not pred_real_path.exists():
            pred_real = PredictorAgent(n_estimators=n_est_lgb, min_child_samples=min_child)
            if real_feat_parts:
                X_real = pd.concat(real_feat_parts, ignore_index=True)
                y_real = pd.concat(real_y_parts, ignore_index=True)
                pred_real.fit(X_real, y_real)
                trained_summary["artifacts"]["predictor_real_lgbm.joblib"] = {
                    "status": "trained",
                    "rows": int(len(X_real)),
                    "positives": int(y_real.sum()),
                    "model_variant": pred_real.model_variant,
                }
            else:
                trained_summary["artifacts"]["predictor_real_lgbm.joblib"] = {
                    "status": "fallback_no_data",
                    "model_variant": "analytical_fallback",
                }
            pred_real.save(pred_real_path)
        else:
            trained_summary["artifacts"]["predictor_real_lgbm.joblib"] = {"status": "cached"}

        # --- 5. Build Unified Runtime PredictorAgent (Real Train Splits + 5 Scenarios) ---
        pred_unified_path = out_models / "predictor_lgbm.joblib"
        if force or not pred_unified_path.exists():
            uni_feat_parts = list(real_feat_parts)
            uni_y_parts = list(real_y_parts)
            sc_lbl_path = splits_dir / "scenarios_labels.parquet"
            if sc_lbl_path.exists() and sc_full_map:
                sc_lbl_df = pd.read_parquet(sc_lbl_path)
                for cid, wdf in sc_full_map.items():
                    edges = _load_edges(store, cid, base_data)
                    findings = sc_agent.score_windows(wdf)
                    feat = build_predictor_feature_frame(
                        wdf, findings, correlation_agent=corr_agent, service_edges=edges
                    )
                    lbl_sub = sc_lbl_df[sc_lbl_df["case_id"] == cid][["window_index", "service", "y_horizon_15m"]]
                    aligned = feat.merge(lbl_sub, on=["window_index", "service"], how="inner")
                    if not aligned.empty:
                        uni_feat_parts.append(aligned)
                        uni_y_parts.append(aligned["y_horizon_15m"].astype(int))

            pred_uni = PredictorAgent(n_estimators=n_est_lgb, min_child_samples=min_child)
            if uni_feat_parts:
                X_uni = pd.concat(uni_feat_parts, ignore_index=True)
                y_uni = pd.concat(uni_y_parts, ignore_index=True)
                pred_uni.fit(X_uni, y_uni)
                trained_summary["artifacts"]["predictor_lgbm.joblib"] = {
                    "status": "trained",
                    "rows": int(len(X_uni)),
                    "positives": int(y_uni.sum()),
                    "model_variant": pred_uni.model_variant,
                }
            pred_uni.save(pred_unified_path)
        else:
            trained_summary["artifacts"]["predictor_lgbm.joblib"] = {"status": "cached"}

        checksums = _write_sha256sums(out_models)
        trained_summary["sha256sums"] = checksums
        trained_summary["elapsed_s"] = round(time.perf_counter() - t0, 2)
        (out_models / "train_manifest.json").write_text(json.dumps(trained_summary, indent=2), encoding="utf-8")

    return trained_summary


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="LogPulse Phase 2 Model Training CLI")
    parser.add_argument("--smoke", action="store_true", help="Fast smoke train (100 rows, n_estimators=10)")
    parser.add_argument("--force", action="store_true", help="Retrain all models even if artifacts exist")
    args = parser.parse_args()
    summary = run_training(smoke=args.smoke, force=args.force)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
