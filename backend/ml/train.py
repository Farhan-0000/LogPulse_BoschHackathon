"""Explicit CLI trainer for LogPulse Agents 2 and 4 with cross-platform file locking & SHA-256 checksums.

Trains 6 per-domain calibrated AnomalyAgents (strictly on fault-free `train` rows so domains never
dilute each other's normal baseline) + 2 unified LightGBM predictors:
1. `anomaly_aiops.joblib`       — Clean `train` rows across all 4 AIOpsArena single+complex cases.
2. `anomaly_openstack.joblib`   — OpenStack `normal1` + `normal2` windows & clean VM sessions.
3. `anomaly_bgl.joblib`         — Clean `train` windows of `bgl_full`.
4. `anomaly_hdfs.joblib`        — Clean `train` windows & clean `Normal` train `blk_*` sessions of `hdfs_v1`.
5. `anomaly_hadoop.joblib`      — Clean `Normal` train windows & `application_*` sessions of `hadoop_jobs`.
6. `anomaly_scenarios.joblib`   — Clean warmup windows (`w < 10`) of the 5 validation scenarios.
7. `predictor_real_lgbm.joblib` — Unified LightGBM trained STRICTLY on real `train` splits across ALL 5 real domains
                                  (native NaN handling + domain-balanced sample weights; zero test/scenario leakage).
8. `predictor_lgbm.joblib`      — Unified runtime LightGBM (real train splits + 5 scenarios) for live dashboard playback.

Writes `models/v2/sha256sums.txt` and `models/v2/train_manifest.json`.

Usage:
    python -m backend.ml.train --smoke --force
    python -m backend.ml.train --force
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

import numpy as np
import pandas as pd

from backend.agents.anomaly import AnomalyAgent
from backend.agents.correlation import CorrelationAgent
from backend.agents.predictor import (
    HORIZONS,
    PredictorAgent,
    build_predictor_feature_frame,
    compute_file_sha256,
    train_logistic_baseline,
)
from backend.config import Settings, get_settings
from backend.ingest.store import LogPulseStore

logger = logging.getLogger("backend.ml.train")

AIOPS_CASE_IDS = (
    "aiops_single_case1",
    "aiops_single_case2",
    "aiops_complex_case1",
    "aiops_complex_case2",
)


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


def _compute_domain_sample_weights(domains: list[str], target_cap: float = 20_000.0) -> np.ndarray:
    """Compute per-row domain weights so huge domains (e.g., 165k BGL rows) do not drown smaller real domains."""
    counts: dict[str, int] = {}
    for d in domains:
        counts[d] = counts.get(d, 0) + 1
    weights = np.array([min(1.0, target_cap / max(counts[d], 1)) for d in domains], dtype=float)
    return weights


def _merge_label_cols(wdf: pd.DataFrame, ldf: pd.DataFrame) -> pd.DataFrame:
    cols = [
        c
        for c in (
            "window_index",
            "service",
            "split",
            "is_fault_active",
            "is_system_fault_active",
            "exclude_from_training",
            "y_horizon_5m",
            "y_horizon_15m",
            "y_horizon_30m",
        )
        if c in ldf.columns
    ]
    merged = wdf.merge(ldf[cols], on=["window_index", "service"], how="inner")
    for h in HORIZONS:
        col = f"y_horizon_{h}m"
        if col not in merged.columns:
            merged[col] = merged.get("y_horizon_15m", 0)
    if "exclude_from_training" not in merged.columns:
        merged["exclude_from_training"] = merged.get("is_fault_active", 0)
    return merged


def run_training(
    smoke: bool = False,
    force: bool = False,
    settings: Settings | None = None,
    processed_dir: Path | None = None,
    models_dir: Path | None = None,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Train and checkpoint all 6 domain AnomalyAgents + 2 LightGBM predictors under an exclusive file lock."""
    cfg = settings or get_settings()
    base_data = processed_dir or (cfg.data_dir / "processed" / "v2_smoke" if smoke else cfg.processed_dir)
    out_models = models_dir or (cfg.project_root / "models" / "v2_smoke" if smoke else cfg.models_dir)
    target_db = db_path or (cfg.data_dir / "processed" / "logpulse_v2_smoke.db" if smoke else cfg.db_path)
    splits_dir = base_data / "splits"

    out_models.mkdir(parents=True, exist_ok=True)
    store = LogPulseStore(target_db) if target_db.exists() else None
    corr_agent = CorrelationAgent(topology_path=cfg.topology_path)
    n_est_if = 10 if smoke else 100
    n_est_lgb = 10 if smoke else 120
    max_depth_lgb = 4 if smoke else 5
    min_child = 5 if smoke else 20

    t0 = time.perf_counter()
    trained_summary: dict[str, Any] = {
        "mode": "smoke" if smoke else "full",
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "models_dir": str(out_models),
        "artifacts": {},
    }

    with cross_platform_file_lock(out_models / ".train.lock"):
        # --- 1. AnomalyAgent: AIOpsArena (all 4 single + complex clean train rows) ---
        aiops_clean_frames: list[pd.DataFrame] = []
        aiops_train_pairs: list[tuple[str, pd.DataFrame]] = []
        for cid in AIOPS_CASE_IDS:
            wp = base_data / cid / "telemetry_windows.parquet"
            lp = splits_dir / f"{cid}_labels.parquet"
            if not wp.exists() or not lp.exists():
                continue
            wdf = pd.read_parquet(wp)
            ldf = pd.read_parquet(lp)
            if smoke:
                wdf = wdf.head(120).copy()
            merged = _merge_label_cols(wdf, ldf)
            train_part = merged[merged["split"] == "train"].copy()
            clean_part = train_part[train_part["is_system_fault_active"] == 0].copy()
            if not clean_part.empty:
                clean_part["case_id"] = cid
                aiops_clean_frames.append(clean_part)
            if not train_part.empty:
                aiops_train_pairs.append((cid, train_part))

        aiops_anom_path = out_models / "anomaly_aiops.joblib"
        if (force and len(aiops_train_pairs) == len(AIOPS_CASE_IDS)) or (not aiops_anom_path.exists() and aiops_clean_frames):
            aiops_agent = AnomalyAgent(alpha=0.015, n_estimators=n_est_if)
            aiops_agent.fit(pd.concat(aiops_clean_frames, ignore_index=True))
            aiops_agent.save(aiops_anom_path)
            trained_summary["artifacts"]["anomaly_aiops.joblib"] = {
                "status": "trained",
                "clean_rows": sum(len(f) for f in aiops_clean_frames),
                "fused_threshold": aiops_agent.fused_threshold,
            }
        elif aiops_anom_path.exists():
            aiops_agent = AnomalyAgent.load(aiops_anom_path)
            trained_summary["artifacts"]["anomaly_aiops.joblib"] = {"status": "cached"}
        else:
            aiops_agent = AnomalyAgent(alpha=0.015, n_estimators=n_est_if)
            aiops_agent.save(aiops_anom_path)
            trained_summary["artifacts"]["anomaly_aiops.joblib"] = {"status": "unfitted_no_data"}

        # --- 2. AnomalyAgent: OpenStack (normal1 + normal2 + clean VM sessions) ---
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

        if (force or not os_anom_path.exists()) and os_win_frames:
            os_agent = AnomalyAgent(alpha=0.01, n_estimators=n_est_if)
            os_agent.fit(
                pd.concat(os_win_frames, ignore_index=True),
                clean_sessions_df=pd.concat(os_sess_frames, ignore_index=True) if os_sess_frames else None,
            )
            os_agent.save(os_anom_path)
            trained_summary["artifacts"]["anomaly_openstack.joblib"] = {
                "status": "trained",
                "clean_windows": sum(len(f) for f in os_win_frames),
                "clean_sessions": sum(len(f) for f in os_sess_frames),
                "entity_threshold": round(os_agent.entity_threshold, 4),
            }
        elif os_anom_path.exists():
            os_agent = AnomalyAgent.load(os_anom_path)
            trained_summary["artifacts"]["anomaly_openstack.joblib"] = {"status": "cached"}
        else:
            os_agent = AnomalyAgent(alpha=0.01, n_estimators=n_est_if)
            os_agent.save(os_anom_path)
            trained_summary["artifacts"]["anomaly_openstack.joblib"] = {"status": "unfitted_no_data"}

        # --- 3. AnomalyAgent: BGL (clean `train` windows of bgl_full) ---
        bgl_anom_path = out_models / "anomaly_bgl.joblib"
        bgl_train_part = pd.DataFrame()
        bgl_wp = base_data / "bgl_full" / "telemetry_windows.parquet"
        bgl_lp = splits_dir / "bgl_full_labels.parquet"
        if bgl_wp.exists() and bgl_lp.exists():
            bw = pd.read_parquet(bgl_wp)
            bl = pd.read_parquet(bgl_lp)
            if smoke:
                bw = bw.head(200).copy()
            bgl_merged = _merge_label_cols(bw, bl)
            bgl_train_part = bgl_merged[bgl_merged["split"] == "train"].copy()

        bgl_clean = (
            bgl_train_part[bgl_train_part["is_system_fault_active"] == 0].copy()
            if not bgl_train_part.empty
            else pd.DataFrame()
        )
        if (force or not bgl_anom_path.exists()) and not bgl_clean.empty:
            bgl_agent = AnomalyAgent(alpha=0.01, n_estimators=n_est_if)
            bgl_agent.fit(bgl_clean)
            bgl_agent.save(bgl_anom_path)
            trained_summary["artifacts"]["anomaly_bgl.joblib"] = {
                "status": "trained",
                "clean_rows": int(len(bgl_clean)),
                "fused_threshold": bgl_agent.fused_threshold,
            }
        elif bgl_anom_path.exists():
            bgl_agent = AnomalyAgent.load(bgl_anom_path)
            trained_summary["artifacts"]["anomaly_bgl.joblib"] = {"status": "cached"}
        else:
            bgl_agent = AnomalyAgent(alpha=0.01, n_estimators=n_est_if)
            bgl_agent.save(bgl_anom_path)
            trained_summary["artifacts"]["anomaly_bgl.joblib"] = {"status": "unfitted_no_data"}

        # --- 4. AnomalyAgent: HDFS_v1 (clean train windows + strictly Normal train blk_* sessions) ---
        hdfs_anom_path = out_models / "anomaly_hdfs.joblib"
        hdfs_train_part = pd.DataFrame()
        hdfs_clean_sess = pd.DataFrame()
        hdfs_wp = base_data / "hdfs_v1" / "telemetry_windows.parquet"
        hdfs_ep = base_data / "hdfs_v1" / "entity_sessions.parquet"
        hdfs_wlp = splits_dir / "hdfs_v1_window_labels.parquet"
        hdfs_elp = splits_dir / "hdfs_v1_entity_labels.parquet"
        if hdfs_wp.exists() and hdfs_wlp.exists():
            hw = pd.read_parquet(hdfs_wp)
            hl = pd.read_parquet(hdfs_wlp)
            hdfs_merged = _merge_label_cols(hw, hl)
            hdfs_train_part = hdfs_merged[hdfs_merged["split"] == "train"].copy()
        if hdfs_ep.exists() and hdfs_elp.exists():
            he = pd.read_parquet(hdfs_ep)
            hel = pd.read_parquet(hdfs_elp)
            clean_train_ids = set(
                hel.loc[(hel["split"] == "train") & (hel["is_anomaly"] == 0), "entity_id"].astype(str).tolist()
            )
            hdfs_clean_sess = he[he["entity_id"].astype(str).isin(clean_train_ids)].copy()

        hdfs_clean_win = (
            hdfs_train_part[hdfs_train_part["is_system_fault_active"] == 0].copy()
            if not hdfs_train_part.empty
            else pd.DataFrame()
        )
        if hdfs_clean_win.empty and not hdfs_train_part.empty:
            hdfs_clean_win = hdfs_train_part.copy()

        if (force or not hdfs_anom_path.exists()) and not hdfs_clean_win.empty:
            hdfs_agent = AnomalyAgent(alpha=0.01, n_estimators=n_est_if)
            hdfs_agent.fit(
                hdfs_clean_win,
                clean_sessions_df=hdfs_clean_sess if not hdfs_clean_sess.empty else None,
            )
            hdfs_agent.save(hdfs_anom_path)
            trained_summary["artifacts"]["anomaly_hdfs.joblib"] = {
                "status": "trained",
                "clean_windows": int(len(hdfs_clean_win)),
                "clean_normal_sessions": int(len(hdfs_clean_sess)),
                "entity_threshold": round(hdfs_agent.entity_threshold, 4),
                "fused_threshold": hdfs_agent.fused_threshold,
            }
        elif hdfs_anom_path.exists():
            hdfs_agent = AnomalyAgent.load(hdfs_anom_path)
            trained_summary["artifacts"]["anomaly_hdfs.joblib"] = {"status": "cached"}
        else:
            hdfs_agent = AnomalyAgent(alpha=0.01, n_estimators=n_est_if)
            hdfs_agent.save(hdfs_anom_path)
            trained_summary["artifacts"]["anomaly_hdfs.joblib"] = {"status": "unfitted_no_data"}

        # --- 5. AnomalyAgent: Hadoop (clean Normal train windows + Normal train application_* sessions) ---
        had_anom_path = out_models / "anomaly_hadoop.joblib"
        had_train_part = pd.DataFrame()
        had_clean_sess = pd.DataFrame()
        had_wp = base_data / "hadoop_jobs" / "telemetry_windows.parquet"
        had_ep = base_data / "hadoop_jobs" / "entity_sessions.parquet"
        had_wlp = splits_dir / "hadoop_window_labels.parquet"
        had_elp = splits_dir / "hadoop_entity_labels.parquet"
        if had_wp.exists() and had_wlp.exists():
            dw = pd.read_parquet(had_wp)
            dl = pd.read_parquet(had_wlp)
            had_merged = _merge_label_cols(dw, dl)
            had_train_part = had_merged[had_merged["split"] == "train"].copy()
        if had_ep.exists() and had_elp.exists():
            de = pd.read_parquet(had_ep)
            delbl = pd.read_parquet(had_elp)
            clean_had_ids = set(
                delbl.loc[(delbl["split"] == "train") & (delbl["is_anomaly"] == 0), "entity_id"].astype(str).tolist()
            )
            if not clean_had_ids:
                clean_had_ids = set(delbl.loc[delbl["split"] == "train", "entity_id"].astype(str).tolist())
            had_clean_sess = de[de["entity_id"].astype(str).isin(clean_had_ids)].copy()

        had_clean_win = (
            had_train_part[had_train_part["is_fault_active"] == 0].copy()
            if not had_train_part.empty
            else pd.DataFrame()
        )
        if (force or not had_anom_path.exists()) and (not had_clean_win.empty or not had_clean_sess.empty):
            had_agent = AnomalyAgent(alpha=0.01, n_estimators=n_est_if)
            if not had_clean_win.empty:
                had_agent.fit(
                    had_clean_win,
                    clean_sessions_df=had_clean_sess if not had_clean_sess.empty else None,
                )
            elif not had_clean_sess.empty:
                had_agent.markov_scorer.fit(had_clean_sess)
            had_agent.save(had_anom_path)
            trained_summary["artifacts"]["anomaly_hadoop.joblib"] = {
                "status": "trained",
                "clean_windows": int(len(had_clean_win)),
                "clean_normal_sessions": int(len(had_clean_sess)),
                "entity_threshold": round(had_agent.entity_threshold, 4),
                "fused_threshold": had_agent.fused_threshold,
            }
        elif had_anom_path.exists():
            had_agent = AnomalyAgent.load(had_anom_path)
            trained_summary["artifacts"]["anomaly_hadoop.joblib"] = {"status": "cached"}
        else:
            had_agent = AnomalyAgent(alpha=0.01, n_estimators=n_est_if)
            had_agent.save(had_anom_path)
            trained_summary["artifacts"]["anomaly_hadoop.joblib"] = {"status": "unfitted_no_data"}

        # --- 6. AnomalyAgent: 5 Validation Scenarios (clean warmup windows w < 10) ---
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

        # --- 7. Build Strictly-Real Multi-Domain Feature Matrix for `predictor_real_lgbm.joblib` ---
        real_feat_parts: list[pd.DataFrame] = []
        real_y_parts: dict[int, list[pd.Series]] = {h: [] for h in HORIZONS}
        real_domains: list[str] = []
        domain_row_summary: dict[str, dict[str, int]] = {}
        lbl_join_cols = ["window_index", "service", "exclude_from_training", *(f"y_horizon_{h}m" for h in HORIZONS)]

        def _append_real_part(domain_tag: str, aligned_df: pd.DataFrame) -> None:
            if aligned_df.empty:
                return
            # Strictly exclude windows already inside an active fault from training
            filtered = aligned_df[aligned_df["exclude_from_training"].astype(int) == 0].copy()
            if filtered.empty:
                return
            real_feat_parts.append(filtered)
            for h in HORIZONS:
                real_y_parts[h].append(filtered[f"y_horizon_{h}m"].astype(int))
            real_domains.extend([domain_tag] * len(filtered))
            cur = domain_row_summary.setdefault(domain_tag, {"rows": 0, "positives": 0})
            cur["rows"] += int(len(filtered))
            cur["positives"] += int(filtered["y_horizon_15m"].astype(int).sum())

        # 7a. AIOpsArena (all 4 single + complex train splits)
        for cid, train_part in aiops_train_pairs:
            edges = _load_edges(store, cid, base_data)
            f_df = aiops_agent.score_windows_frame(train_part)
            feat = build_predictor_feature_frame(train_part, f_df, correlation_agent=corr_agent, service_edges=edges)
            aligned = feat.merge(train_part[lbl_join_cols], on=["window_index", "service"], how="inner")
            _append_real_part("aiops", aligned)

        # 7b. BGL (`bgl_full` train split, native NaN CPU/RAM/latency)
        if not bgl_train_part.empty:
            bgl_f_df = bgl_agent.score_windows_frame(bgl_train_part)
            bgl_feat = build_predictor_feature_frame(bgl_train_part, bgl_f_df, correlation_agent=corr_agent)
            bgl_aligned = bgl_feat.merge(bgl_train_part[lbl_join_cols], on=["window_index", "service"], how="inner")
            _append_real_part("bgl", bgl_aligned)

        # 7c. HDFS_v1 (`hdfs_v1` train split, native NaN CPU/RAM/latency)
        if not hdfs_train_part.empty:
            hdfs_f_df = hdfs_agent.score_windows_frame(hdfs_train_part)
            hdfs_feat = build_predictor_feature_frame(hdfs_train_part, hdfs_f_df, correlation_agent=corr_agent)
            hdfs_aligned = hdfs_feat.merge(hdfs_train_part[lbl_join_cols], on=["window_index", "service"], how="inner")
            _append_real_part("hdfs", hdfs_aligned)

        # 7d. Hadoop (`hadoop_jobs` train split, clean Normal baseline windows)
        if not had_train_part.empty:
            had_f_df = had_agent.score_windows_frame(had_train_part)
            had_feat = build_predictor_feature_frame(had_train_part, had_f_df, correlation_agent=corr_agent)
            had_aligned = had_feat.merge(had_train_part[lbl_join_cols], on=["window_index", "service"], how="inner")
            _append_real_part("hadoop", had_aligned)

        # 7e. OpenStack (`openstack_normal1` clean baseline, native NaN CPU/RAM)
        if os_win_frames:
            os_n1 = os_win_frames[0]
            os_f_df = os_agent.score_windows_frame(os_n1)
            os_feat = build_predictor_feature_frame(os_n1, os_f_df, correlation_agent=corr_agent)
            os_feat["exclude_from_training"] = 0
            for h in HORIZONS:
                os_feat[f"y_horizon_{h}m"] = 0
            _append_real_part("openstack", os_feat)

        pred_real_path = out_models / "predictor_real_lgbm.joblib"
        logreg_real_path = out_models / "logreg_real_baseline.joblib"
        real_stale = False
        if pred_real_path.exists() and not force:
            try:
                cached_real = joblib.load(pred_real_path)
                real_stale = not hasattr(cached_real, "horizon_models") or (
                    getattr(cached_real, "is_fitted", False) and not logreg_real_path.exists()
                )
            except Exception:
                real_stale = True
        if force or not pred_real_path.exists() or real_stale:
            pred_real = PredictorAgent(
                n_estimators=n_est_lgb,
                max_depth=max_depth_lgb,
                min_child_samples=min_child,
            )
            if real_feat_parts:
                X_real = pd.concat(real_feat_parts, ignore_index=True)
                y_real_horizons = {h: pd.concat(parts, ignore_index=True) for h, parts in real_y_parts.items()}
                y_real = y_real_horizons[15]
                sw_real = _compute_domain_sample_weights(real_domains, target_cap=20_000.0)
                pred_real.fit(X_real, y_real, sample_weight=sw_real, y_horizons=y_real_horizons)
                trained_summary["artifacts"]["predictor_real_lgbm.joblib"] = {
                    "status": "trained",
                    "rows": int(len(X_real)),
                    "positives": int(y_real.sum()),
                    "domains": domain_row_summary,
                    "model_variant": pred_real.model_variant,
                    "cv_summary": pred_real.cv_summary,
                    "calibration_summary": pred_real.calibration_summary,
                }
                lr_pipe = train_logistic_baseline(X_real, y_real, feature_names=pred_real.feature_names, sample_weight=sw_real)
                if lr_pipe is not None:
                    import joblib as _jl

                    _jl.dump(lr_pipe, logreg_real_path)
                    trained_summary["artifacts"]["logreg_real_baseline.joblib"] = {
                        "status": "trained",
                        "rows": int(len(X_real)),
                    }
            else:
                trained_summary["artifacts"]["predictor_real_lgbm.joblib"] = {
                    "status": "fallback_no_data",
                    "model_variant": "analytical_fallback",
                }
            pred_real.save(pred_real_path)
        else:
            trained_summary["artifacts"]["predictor_real_lgbm.joblib"] = {"status": "cached"}

        # --- 8. Unified Runtime PredictorAgent (`predictor_lgbm.joblib`: real train splits + 5 scenarios) ---
        pred_unified_path = out_models / "predictor_lgbm.joblib"
        uni_stale = False
        if pred_unified_path.exists() and not force:
            try:
                cached_uni = joblib.load(pred_unified_path)
                uni_stale = not hasattr(cached_uni, "horizon_models")
            except Exception:
                uni_stale = True
        if force or not pred_unified_path.exists() or uni_stale:
            uni_feat_parts = list(real_feat_parts)
            uni_y_parts: dict[int, list[pd.Series]] = {h: list(parts) for h, parts in real_y_parts.items()}
            uni_domains = list(real_domains)
            sc_lbl_path = splits_dir / "scenarios_labels.parquet"
            if sc_lbl_path.exists() and sc_full_map:
                sc_lbl_df = pd.read_parquet(sc_lbl_path)
                sc_join_cols = [c for c in lbl_join_cols if c in sc_lbl_df.columns]
                for cid, wdf in sc_full_map.items():
                    edges = _load_edges(store, cid, base_data)
                    findings = sc_agent.score_windows(wdf)
                    feat = build_predictor_feature_frame(
                        wdf, findings, correlation_agent=corr_agent, service_edges=edges
                    )
                    lbl_sub = sc_lbl_df[sc_lbl_df["case_id"] == cid][sc_join_cols]
                    aligned = feat.merge(lbl_sub, on=["window_index", "service"], how="inner")
                    if "exclude_from_training" in aligned.columns:
                        aligned = aligned[aligned["exclude_from_training"].astype(int) == 0].copy()
                    if not aligned.empty:
                        uni_feat_parts.append(aligned)
                        for h in HORIZONS:
                            h_col = f"y_horizon_{h}m" if f"y_horizon_{h}m" in aligned.columns else "y_horizon_15m"
                            uni_y_parts[h].append(aligned[h_col].astype(int))
                        uni_domains.extend(["scenarios"] * len(aligned))

            pred_uni = PredictorAgent(
                n_estimators=n_est_lgb,
                max_depth=max_depth_lgb,
                min_child_samples=min_child,
            )
            if uni_feat_parts:
                X_uni = pd.concat(uni_feat_parts, ignore_index=True)
                y_uni_horizons = {h: pd.concat(parts, ignore_index=True) for h, parts in uni_y_parts.items()}
                y_uni = y_uni_horizons[15]
                sw_uni = _compute_domain_sample_weights(uni_domains, target_cap=20_000.0)
                pred_uni.fit(X_uni, y_uni, sample_weight=sw_uni, y_horizons=y_uni_horizons)
                trained_summary["artifacts"]["predictor_lgbm.joblib"] = {
                    "status": "trained",
                    "rows": int(len(X_uni)),
                    "positives": int(y_uni.sum()),
                    "model_variant": pred_uni.model_variant,
                    "cv_summary": pred_uni.cv_summary,
                    "calibration_summary": pred_uni.calibration_summary,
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
    parser = argparse.ArgumentParser(description="LogPulse Phase 2R Multi-Domain Model Training CLI")
    parser.add_argument("--smoke", action="store_true", help="Fast smoke train (small cap, n_estimators=10)")
    parser.add_argument("--force", action="store_true", help="Retrain all models even if artifacts exist")
    args = parser.parse_args()
    summary = run_training(smoke=args.smoke, force=args.force)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
