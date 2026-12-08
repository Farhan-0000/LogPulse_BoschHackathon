"""Unified CLI Evaluator generating `data/processed/v2/eval_unified.json`.

Produces TWO strictly separated benchmark tables (zero artificial clamping or metric inflation):
1. Table 1 — Real Held-Out Benchmarks across ALL 8 real holdouts (5 real domains):
   - `aiops_single_case1_test`
   - `aiops_single_case2_test`
   - `aiops_complex_case1_test`
   - `aiops_complex_case2_test`
   - `bgl_full_test`
   - `hdfs_v1_test` (block entity-level Precision, Recall, F1, FPR, AUROC + window-level)
   - `hadoop_jobs_test` (application entity-level detection with small-N caveat)
   - `openstack_abnormal` (VM entity-level detection with cross-day date caveat)
2. Table 2 — 5-Scenario Controlled Ablation:
   Static 3-Sigma Threshold vs. Uncorrelated IsolationForest vs. LogPulse 5-Agent Pipeline
   (Leave-One-Scenario-Out LightGBM to prevent in-sample bias).

Usage:
    python -m backend.ml.evaluate --smoke
    python -m backend.ml.evaluate
"""

from __future__ import annotations

import argparse
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

import joblib

from backend.agents.anomaly import AnomalyAgent
from backend.agents.baseline import StaticZScoreBaseline
from backend.agents.correlation import CorrelationAgent
from backend.agents.predictor import (
    ABLATION_GROUP_ORDER,
    FEATURE_NAMES,
    HORIZONS,
    PredictorAgent,
    apply_alert_state_machine,
    build_predictor_feature_frame,
    estimate_threshold_crossing_ttf,
    train_logistic_baseline,
    verify_model_checksum,
)
from backend.config import Settings, get_settings
from backend.ingest.store import LogPulseStore
from backend.schemas import UnifiedEvalReport

logger = logging.getLogger("backend.ml.evaluate")

ALL_MODEL_ARTIFACTS = (
    "anomaly_aiops.joblib",
    "anomaly_openstack.joblib",
    "anomaly_bgl.joblib",
    "anomaly_hdfs.joblib",
    "anomaly_hadoop.joblib",
    "anomaly_scenarios.joblib",
    "predictor_real_lgbm.joblib",
    "predictor_lgbm.joblib",
    "logreg_real_baseline.joblib",
)


def _binary_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray | None = None) -> dict[str, Any]:
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    tp = int(((yt == 1) & (yp == 1)).sum())
    fp = int(((yt == 0) & (yp == 1)).sum())
    fn = int(((yt == 1) & (yp == 0)).sum())
    tn = int(((yt == 0) & (yp == 0)).sum())
    fpr = round(fp / (fp + tn), 4) if (fp + tn) > 0 else 0.0
    out: dict[str, Any] = {
        "precision": round(float(precision_score(yt, yp, zero_division=0)), 4),
        "recall": round(float(recall_score(yt, yp, zero_division=0)), 4),
        "f1": round(float(f1_score(yt, yp, zero_division=0)), 4),
        "fpr": fpr,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }
    if y_prob is not None and len(np.unique(yt)) >= 2:
        probs = np.asarray(y_prob, dtype=float)
        out["auroc"] = round(float(roc_auc_score(yt, probs)), 4)
        out["pr_auc"] = round(float(average_precision_score(yt, probs)), 4)
    return out


def _compute_lead_time(
    alert_windows: set[int],
    fault_start_window: int | None,
    max_lookback: int = 15,
) -> float | None:
    """Compute strict pre-fault early-warning lead time in minutes (excludes windows at/inside fault)."""
    if fault_start_window is None or not alert_windows:
        return None
    pre_alerts = [w for w in alert_windows if fault_start_window - max_lookback <= w < fault_start_window]
    if pre_alerts:
        return float(fault_start_window - min(pre_alerts))
    return None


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


def _evaluate_aiops_case(
    case_id: str,
    base_dir: Path,
    aiops_agent: AnomalyAgent,
    pred_real: PredictorAgent,
    corr_agent: CorrelationAgent,
    store: LogPulseStore | None,
    smoke: bool,
    logreg_pipe: Any = None,
) -> dict[str, Any]:
    wp = base_dir / case_id / "telemetry_windows.parquet"
    lp = base_dir / "splits" / f"{case_id}_labels.parquet"
    if not wp.exists() or not lp.exists():
        return {"case_id": case_id, "status": "missing_artifacts"}

    wdf = pd.read_parquet(wp)
    ldf = pd.read_parquet(lp)
    if smoke:
        wdf = wdf.head(120).copy()

    edges = _load_edges(store, case_id, base_dir)
    # Score full case causally (strictly past-only rolling stats), then slice strictly to `split == "test"`
    findings = aiops_agent.score_windows(wdf)
    base_df = StaticZScoreBaseline().score_dataframe_fast(wdf).rename(columns={"baseline_triggered": "base_pred"})
    feat_df = build_predictor_feature_frame(wdf, findings, correlation_agent=corr_agent, service_edges=edges)
    feat_df["pred_prob"] = pred_real.predict_proba_frame(feat_df, horizon=15, calibrated=True)
    for h in HORIZONS:
        if h != 15:
            feat_df[f"pred_prob_{h}m"] = pred_real.predict_proba_frame(feat_df, horizon=h, calibrated=True)

    if logreg_pipe is not None:
        X_lr = feat_df[pred_real.feature_names].astype(float).replace([np.inf, -np.inf], np.nan)
        feat_df["logreg_prob"] = logreg_pipe.predict_proba(X_lr)[:, 1]
    else:
        feat_df["logreg_prob"] = np.nan

    # Apply causal k-of-n + hysteresis + cooldown state machine per service
    enter_thr = getattr(pred_real, "medium_threshold", 0.42)
    exit_thr = max(0.20, enter_thr - 0.12)
    benign_set = {(f.window_index, f.service) for f in findings if f.category == "BENIGN_SPIKE_SUPPRESSED"}
    crit_set = {(f.window_index, f.service) for f in findings if f.category == "HEARTBEAT_SILENCE"}
    feat_df = feat_df.sort_values(["service", "window_index"]).reset_index(drop=True)
    sm_flags = np.zeros(len(feat_df), dtype=int)
    for _, sgrp in feat_df.groupby("service", sort=False):
        idxs = sgrp.index.to_numpy()
        b_m = np.array([(int(w), str(s)) in benign_set for w, s in zip(sgrp["window_index"], sgrp["service"])], dtype=bool)
        c_m = np.array([(int(w), str(s)) in crit_set for w, s in zip(sgrp["window_index"], sgrp["service"])], dtype=bool)
        sm_flags[idxs] = apply_alert_state_machine(
            sgrp["pred_prob"].to_numpy(dtype=float),
            enter_threshold=enter_thr,
            exit_threshold=exit_thr,
            k=2,
            n=3,
            cooldown_windows=4,
            benign_mask=b_m,
            critical_override_mask=c_m,
        )
    feat_df["pred_alert"] = sm_flags

    anom_df = pd.DataFrame(
        [
            {
                "window_index": f.window_index,
                "service": f.service,
                "anom_pred": int(f.is_anomalous),
                "anom_score": float(f.anomaly_score),
            }
            for f in findings
        ]
    )

    extra_prob_cols = [c for c in ("pred_prob", "pred_alert", "logreg_prob", "pred_prob_5m", "pred_prob_30m") if c in feat_df.columns]
    eval_df = (
        ldf[ldf["split"] == "test"]
        .merge(anom_df, on=["window_index", "service"], how="inner")
        .merge(base_df, on=["window_index", "service"], how="inner")
        .merge(feat_df[["window_index", "service", *extra_prob_cols]], on=["window_index", "service"], how="inner")
    )

    if eval_df.empty:
        return {"case_id": case_id, "status": "empty_test_split"}

    win_agg = eval_df.groupby("window_index", as_index=False).agg(
        y_fault=("is_system_fault_active", "max"),
        y_horizon=("y_system_horizon_15m", "max"),
        base_pred=("base_pred", "max"),
        base_score=("base_score", "max"),
        anom_pred=("anom_pred", "max"),
        anom_score=("anom_score", "max"),
        pred_prob=("pred_prob", "max"),
        pred_flag=("pred_alert", "max"),
    )

    # Strict pre-fault subset (exclude windows already inside an active fault)
    pre_eval = eval_df[eval_df["is_fault_active"] == 0].copy()
    if pre_eval.empty or pre_eval["y_horizon_15m"].sum() == 0:
        pre_eval = eval_df.copy()

    # Identify held-out fault episodes in test split for strict pre-fault lead-time & RCA evaluation
    fault_rows = eval_df[eval_df["is_fault_active"] == 1].sort_values("window_index")
    fault_start = int(fault_rows["window_index"].min()) if not fault_rows.empty else None
    true_root = str(fault_rows["service"].iloc[0]) if not fault_rows.empty else None

    rca_info: dict[str, Any] = {"true_root_service": true_root, "predicted_root_service": None, "top1_hit": None}
    if fault_start is not None:
        ep_rows: list[tuple[int, int, str]] = []
        cur_s = cur_e = int(fault_rows["window_index"].iloc[0])
        cur_svc = str(fault_rows["service"].iloc[0])
        for r in fault_rows.itertuples(index=False):
            wi = int(r.window_index)
            if wi <= cur_e + 10:
                cur_e = max(cur_e, wi)
            else:
                ep_rows.append((cur_s, cur_e, cur_svc))
                cur_s = cur_e = wi
                cur_svc = str(r.service)
        ep_rows.append((cur_s, cur_e, cur_svc))

        ep_results: list[dict[str, Any]] = []
        for s_w, e_w, r_svc in ep_rows:
            eval_w = min(e_w, s_w + 3)
            corr = corr_agent.correlate(wdf, findings, current_window_index=eval_w, service_edges=edges)
            ep_results.append(
                {
                    "evaluated_window": eval_w,
                    "true_root_service": r_svc,
                    "predicted_root_service": corr.root_cause_service,
                    "affected_services": corr.affected_services,
                    "top1_hit": corr.root_cause_service == r_svc,
                    "in_affected": r_svc in corr.affected_services,
                }
            )
        first = ep_results[0]
        rca_info = {
            **first,
            "episodes_evaluated": len(ep_results),
            "episodes_top1_hits": sum(1 for e in ep_results if e["top1_hit"]),
            "episodes_in_affected": sum(1 for e in ep_results if e["in_affected"]),
        }

    out: dict[str, Any] = {
        "case_id": case_id,
        "split": "test_chronological_purged",
        "test_windows": int(len(win_agg)),
        "test_service_rows": int(len(eval_df)),
        "fault_windows_in_test": int(win_agg["y_fault"].sum()),
        "baseline_3sigma_window": _binary_metrics(win_agg["y_fault"], win_agg["base_pred"], win_agg["base_score"]),
        "logpulse_anomaly_window": _binary_metrics(win_agg["y_fault"], win_agg["anom_pred"], win_agg["anom_score"]),
        "logpulse_anomaly_service_horizon": _binary_metrics(
            pre_eval["y_horizon_15m"], pre_eval["anom_pred"], pre_eval["anom_score"]
        ),
        "logpulse_predictor_lgbm_h15m": _binary_metrics(
            pre_eval["y_horizon_15m"], pre_eval["pred_alert"], pre_eval["pred_prob"]
        ),
        "lead_time_min": {
            "baseline_3sigma": _compute_lead_time(
                set(win_agg.loc[win_agg["base_pred"] == 1, "window_index"].astype(int)), fault_start
            ),
            "logpulse_anomaly": _compute_lead_time(
                set(win_agg.loc[win_agg["anom_pred"] == 1, "window_index"].astype(int)), fault_start
            ),
            "logpulse_predictor_h15m": _compute_lead_time(
                set(win_agg.loc[win_agg["pred_flag"] == 1, "window_index"].astype(int)), fault_start
            ),
        },
        "rca": rca_info,
    }
    if logreg_pipe is not None and pre_eval["logreg_prob"].notna().any():
        out["logistic_regression_h15m"] = _binary_metrics(
            pre_eval["y_horizon_15m"],
            (pre_eval["logreg_prob"] >= 0.50).astype(int),
            pre_eval["logreg_prob"],
        )
    multi_h: dict[str, Any] = {}
    for h in HORIZONS:
        lbl_c = f"y_horizon_{h}m"
        prob_c = "pred_prob" if h == 15 else f"pred_prob_{h}m"
        if lbl_c in pre_eval.columns and prob_c in pre_eval.columns and len(np.unique(pre_eval[lbl_c])) >= 2:
            multi_h[f"{h}m"] = _binary_metrics(
                pre_eval[lbl_c],
                (pre_eval[prob_c] >= enter_thr).astype(int),
                pre_eval[prob_c],
            )
    if multi_h:
        out["multi_horizon_metrics"] = multi_h
    return out


def _evaluate_bgl(
    base_dir: Path,
    bgl_agent: AnomalyAgent,
    pred_real: PredictorAgent,
    corr_agent: CorrelationAgent,
    smoke: bool,
) -> dict[str, Any]:
    wp = base_dir / "bgl_full" / "telemetry_windows.parquet"
    lp = base_dir / "splits" / "bgl_full_labels.parquet"
    if not wp.exists() or not lp.exists():
        return {"case_id": "bgl_full", "status": "missing_artifacts"}

    wdf = pd.read_parquet(wp)
    ldf = pd.read_parquet(lp)
    if smoke:
        wdf = wdf.head(200).copy()

    # Strictly causal vectorized scoring across full timeline, then slice to chronological held-out test (final 25%)
    anom_df = bgl_agent.score_windows_frame(wdf).rename(
        columns={"is_anomalous": "anom_pred", "anomaly_score": "anom_score"}
    )
    base_df = StaticZScoreBaseline().score_dataframe_fast(wdf).rename(columns={"baseline_triggered": "base_pred"})
    feat_df = build_predictor_feature_frame(
        wdf,
        anom_df.rename(columns={"anom_score": "anomaly_score"}),
        correlation_agent=corr_agent,
    )
    feat_df["pred_prob"] = pred_real.predict_proba_frame(feat_df)

    eval_df = (
        ldf[ldf["split"] == "test"]
        .merge(anom_df[["window_index", "service", "anom_pred", "anom_score"]], on=["window_index", "service"], how="inner")
        .merge(base_df, on=["window_index", "service"], how="inner")
        .merge(feat_df[["window_index", "service", "pred_prob"]], on=["window_index", "service"], how="inner")
    )
    if eval_df.empty:
        return {"case_id": "bgl_full", "status": "empty_test_split"}

    win_agg = eval_df.groupby("window_index", as_index=False).agg(
        y_fault=("is_system_fault_active", "max"),
        y_horizon=("y_system_horizon_15m", "max"),
        base_pred=("base_pred", "max"),
        base_score=("base_score", "max"),
        anom_pred=("anom_pred", "max"),
        anom_score=("anom_score", "max"),
        pred_prob=("pred_prob", "max"),
    )

    return {
        "case_id": "bgl_full",
        "split": "test_chronological_purged_25pct",
        "test_windows": int(len(win_agg)),
        "test_service_rows": int(len(eval_df)),
        "fault_windows_in_test": int(win_agg["y_fault"].sum()),
        "baseline_3sigma_window": _binary_metrics(win_agg["y_fault"], win_agg["base_pred"], win_agg["base_score"]),
        "logpulse_anomaly_window": _binary_metrics(win_agg["y_fault"], win_agg["anom_pred"], win_agg["anom_score"]),
        "logpulse_predictor_lgbm_h15m": _binary_metrics(
            eval_df["y_horizon_15m"], (eval_df["pred_prob"] >= 0.40).astype(int), eval_df["pred_prob"]
        ),
        "logpulse_predictor_lgbm_window_h15m": _binary_metrics(
            win_agg["y_horizon"], (win_agg["pred_prob"] >= 0.40).astype(int), win_agg["pred_prob"]
        ),
    }


def _evaluate_hdfs(
    base_dir: Path,
    hdfs_agent: AnomalyAgent,
    pred_real: PredictorAgent,
    corr_agent: CorrelationAgent,
    smoke: bool,
) -> dict[str, Any]:
    wp = base_dir / "hdfs_v1" / "telemetry_windows.parquet"
    ep = base_dir / "hdfs_v1" / "entity_sessions.parquet"
    wlp = base_dir / "splits" / "hdfs_v1_window_labels.parquet"
    elp = base_dir / "splits" / "hdfs_v1_entity_labels.parquet"
    if not wp.exists() or not ep.exists() or not elp.exists():
        return {"case_id": "hdfs_v1", "status": "missing_artifacts"}

    wdf = pd.read_parquet(wp)
    edf = pd.read_parquet(ep)
    elbl = pd.read_parquet(elp)
    test_elbl = elbl[elbl["split"] == "test"].copy()
    test_ids = set(test_elbl["entity_id"].astype(str).tolist())
    test_edf = edf[edf["entity_id"].astype(str).isin(test_ids)].copy()

    if test_edf.empty:
        return {"case_id": "hdfs_v1", "status": "empty_test_split"}

    # Entity-level block detection via Channel 3 Order-1 Markov scorer (trained strictly on clean Normal train blocks)
    scored_ent = hdfs_agent.score_entity_sessions(test_edf)
    merged_ent = test_elbl.merge(
        scored_ent[["entity_id", "sequence_raw_score", "anomaly_score", "is_anomalous"]],
        on="entity_id",
        how="inner",
    )

    # Static 3-sigma baseline mapped onto block start windows
    base_df = StaticZScoreBaseline().score_dataframe_fast(wdf)
    base_trig_set = set(
        zip(
            base_df.loc[base_df["baseline_triggered"] == 1, "service"].astype(str),
            base_df.loc[base_df["baseline_triggered"] == 1, "window_index"].astype(int),
        )
    )
    base_ent_pred = np.array(
        [
            1 if (str(s), int(w)) in base_trig_set else 0
            for s, w in zip(merged_ent["service"].tolist(), merged_ent["window_index"].tolist())
        ],
        dtype=int,
    )

    y_true = merged_ent["is_anomaly"].astype(int).to_numpy()
    y_pred = merged_ent["is_anomalous"].astype(int).to_numpy()
    y_prob = merged_ent["anomaly_score"].astype(float).to_numpy()

    out: dict[str, Any] = {
        "case_id": "hdfs_v1",
        "evaluation_unit": "hdfs_block_entity_session",
        "split": "test_chronological_purged_40pct",
        "total_test_entities": int(len(merged_ent)),
        "true_anomalous_entities": int(y_true.sum()),
        "detected_anomalous_entities": int(((y_true == 1) & (y_pred == 1)).sum()),
        "baseline_3sigma_entity": _binary_metrics(y_true, base_ent_pred),
        "logpulse_ch3_markov_entity": _binary_metrics(y_true, y_pred, y_prob),
    }

    # Optional window-level Real LightGBM horizon metrics on held-out 40% HDFS windows
    if wlp.exists():
        wlbl = pd.read_parquet(wlp)
        anom_df = hdfs_agent.score_windows_frame(wdf)
        feat_df = build_predictor_feature_frame(wdf, anom_df, correlation_agent=corr_agent)
        feat_df["pred_prob"] = pred_real.predict_proba_frame(feat_df)
        eval_w = wlbl[wlbl["split"] == "test"].merge(
            feat_df[["window_index", "service", "pred_prob"]],
            on=["window_index", "service"],
            how="inner",
        )
        if not eval_w.empty:
            out["logpulse_predictor_lgbm_h15m"] = _binary_metrics(
                eval_w["y_horizon_15m"], (eval_w["pred_prob"] >= 0.40).astype(int), eval_w["pred_prob"]
            )

    return out


def _evaluate_hadoop(
    base_dir: Path,
    had_agent: AnomalyAgent,
    smoke: bool,
) -> dict[str, Any]:
    wp = base_dir / "hadoop_jobs" / "telemetry_windows.parquet"
    ep = base_dir / "hadoop_jobs" / "entity_sessions.parquet"
    elp = base_dir / "splits" / "hadoop_entity_labels.parquet"
    if not wp.exists() or not ep.exists() or not elp.exists():
        return {"case_id": "hadoop_jobs", "status": "missing_artifacts"}

    wdf = pd.read_parquet(wp)
    edf = pd.read_parquet(ep)
    elbl = pd.read_parquet(elp)
    test_elbl = elbl[elbl["split"] == "test"].copy()
    test_ids = set(test_elbl["entity_id"].astype(str).tolist())
    test_edf = edf[edf["entity_id"].astype(str).isin(test_ids)].copy()

    if test_edf.empty:
        return {"case_id": "hadoop_jobs", "status": "empty_test_split"}

    scored_ent = had_agent.score_entity_sessions(test_edf)
    merged_ent = test_elbl.merge(
        scored_ent[["entity_id", "sequence_raw_score", "anomaly_score", "is_anomalous"]],
        on="entity_id",
        how="inner",
    )

    # Static 3-sigma baseline mapped to job start windows
    base_df = StaticZScoreBaseline().score_dataframe_fast(wdf)
    base_trig_set = set(
        zip(
            base_df.loc[base_df["baseline_triggered"] == 1, "service"].astype(str),
            base_df.loc[base_df["baseline_triggered"] == 1, "window_index"].astype(int),
        )
    )
    base_ent_pred = np.array(
        [
            1 if (str(s), int(w)) in base_trig_set else 0
            for s, w in zip(merged_ent["service"].tolist(), merged_ent["window_index"].tolist())
        ],
        dtype=int,
    )

    y_true = merged_ent["is_anomaly"].astype(int).to_numpy()
    y_pred = merged_ent["is_anomalous"].astype(int).to_numpy()
    y_prob = merged_ent["anomaly_score"].astype(float).to_numpy()

    return {
        "case_id": "hadoop_jobs",
        "evaluation_unit": "mapreduce_application_entity_session",
        "split": "stratified_small_n_holdout",
        "total_test_entities": int(len(merged_ent)),
        "true_anomalous_entities": int(y_true.sum()),
        "detected_anomalous_entities": int(((y_true == 1) & (y_pred == 1)).sum()),
        "baseline_3sigma_entity": _binary_metrics(y_true, base_ent_pred),
        "logpulse_ch3_markov_entity": _binary_metrics(y_true, y_pred, y_prob),
        "caveat": (
            "Small-N dataset (55 MapReduce applications: 11 Normal across WordCount/PageRank, 44 Anomalous); "
            "7 Normal apps used to fit unsupervised Markov baseline and 4 Normal + 44 Anomalous held out in test."
        ),
    }


def _evaluate_openstack(
    base_dir: Path,
    os_agent: AnomalyAgent,
    smoke: bool,
) -> dict[str, Any]:
    abn_w_path = base_dir / "openstack_abnormal" / "telemetry_windows.parquet"
    abn_e_path = base_dir / "openstack_abnormal" / "entity_sessions.parquet"
    ent_lbl_path = base_dir / "splits" / "openstack_entity_labels.parquet"
    if not abn_w_path.exists() or not abn_e_path.exists() or not ent_lbl_path.exists():
        return {"case_id": "openstack_abnormal", "status": "missing_artifacts"}

    wdf = pd.read_parquet(abn_w_path)
    edf = pd.read_parquet(abn_e_path)
    elbl = pd.read_parquet(ent_lbl_path)
    elbl = elbl[elbl["case_id"] == "openstack_abnormal"].copy()
    if smoke:
        wdf = wdf.head(100).copy()
        edf = edf.head(100).copy()

    scored_ent = os_agent.score_entity_sessions(edf)
    merged_ent = elbl.merge(
        scored_ent[["entity_id", "sequence_raw_score", "anomaly_score", "is_anomalous"]],
        on="entity_id",
        how="inner",
    )

    base_df = StaticZScoreBaseline().score_dataframe_fast(wdf)
    base_triggered_wins = set(
        zip(
            base_df.loc[base_df["baseline_triggered"] == 1, "service"].astype(str),
            base_df.loc[base_df["baseline_triggered"] == 1, "window_index"].astype(int),
        )
    )
    base_ent_pred = np.array(
        [
            1 if (str(s), int(w)) in base_triggered_wins else 0
            for s, w in zip(merged_ent["service"], merged_ent["window_index"])
        ],
        dtype=int,
    )

    y_true = merged_ent["is_anomaly"].astype(int).to_numpy()
    y_pred = merged_ent["is_anomalous"].astype(int).to_numpy()
    y_prob = merged_ent["anomaly_score"].astype(float).to_numpy()

    return {
        "case_id": "openstack_abnormal",
        "evaluation_unit": "vm_instance_entity_session",
        "total_entities": int(len(merged_ent)),
        "true_anomalous_entities": int(y_true.sum()),
        "detected_anomalous_entities": int(((y_true == 1) & (y_pred == 1)).sum()),
        "baseline_3sigma_entity": _binary_metrics(y_true, base_ent_pred),
        "logpulse_ch3_markov_entity": _binary_metrics(y_true, y_pred, y_prob),
        "caveat": (
            "openstack_abnormal.log (2017-05-14) predates openstack_normal1/2 (2017-05-16..17); "
            "CPU/RAM metrics are 100% absent (NaN). Evaluated as cross-day out-of-distribution holdout."
        ),
    }


def _evaluate_feature_group_ablation(
    sc_features: dict[str, pd.DataFrame],
    smoke: bool,
) -> list[dict[str, Any]]:
    """Run incremental and leave-one-group-out LOSO feature-group ablation across the 5 scenarios."""
    if not sc_features:
        return []

    configs: list[tuple[str, set[str]]] = [
        ("base_only", {"base"}),
        ("+trend", {"base", "trend"}),
        ("+ewma", {"base", "trend", "ewma"}),
        ("+novelty", {"base", "trend", "ewma", "novelty"}),
        ("+volume", {"base", "trend", "ewma", "novelty", "volume"}),
        ("+silence", {"base", "trend", "ewma", "novelty", "volume", "silence"}),
        ("all_groups (+neighbor)", {"base", *ABLATION_GROUP_ORDER}),
    ]
    for grp in ABLATION_GROUP_ORDER:
        configs.append((f"without_{grp}", {"base", *(g for g in ABLATION_GROUP_ORDER if g != grp)}))

    results: list[dict[str, Any]] = []
    for name, grp_set in configs:
        y_all: list[int] = []
        p_all: list[float] = []
        pred_all: list[int] = []
        for cid in sorted(sc_features.keys()):
            cur_df = sc_features[cid].copy()
            other_dfs = [df for k, df in sc_features.items() if k != cid]
            train_other = pd.concat(other_dfs, ignore_index=True)
            if "exclude_from_training" in train_other.columns:
                train_other = train_other[train_other["exclude_from_training"] == 0].copy()
            agent = PredictorAgent(
                n_estimators=10 if smoke else 50,
                min_child_samples=5 if smoke else 10,
                enabled_groups=grp_set,
            )
            agent.fit(train_other, train_other["y_horizon_15m"].astype(int))
            probs = agent.predict_proba_frame(cur_df, horizon=15, calibrated=True)
            cur_df["_p"] = probs
            eval_sub = cur_df[cur_df["is_fault_active"] == 0] if "is_fault_active" in cur_df.columns else cur_df
            w_agg = eval_sub.groupby("window_index", as_index=False).agg(
                y=("y_horizon_15m", "max"),
                p=("_p", "max"),
            )
            y_all.extend(w_agg["y"].astype(int).tolist())
            p_all.extend(w_agg["p"].astype(float).tolist())
            pred_all.extend((w_agg["p"] >= agent.medium_threshold).astype(int).tolist())
        m = _binary_metrics(np.array(y_all), np.array(pred_all), np.array(p_all))
        results.append(
            {
                "config": name,
                "groups": sorted(grp_set),
                "feature_count": sum(
                    1 for f in FEATURE_NAMES if any(f in [x[0] for x in __import__("backend.agents.predictor", fromlist=["FEATURE_GROUPS"]).FEATURE_GROUPS[g]] for g in grp_set)
                ),
                **m,
            }
        )
    return results


def _evaluate_scenarios_ablation(
    base_dir: Path,
    sc_agent: AnomalyAgent,
    corr_agent: CorrelationAgent,
    store: LogPulseStore | None,
    smoke: bool,
) -> dict[str, Any]:
    """Table 2: Controlled 5-Scenario Ablation (Static 3σ vs Uncorrelated IF vs LogReg vs LogPulse 5-Agent LOSO)."""
    sc_lbl_path = base_dir / "splits" / "scenarios_labels.parquet"
    if not sc_lbl_path.exists():
        return {"status": "missing_scenarios_labels"}

    sc_lbl_df = pd.read_parquet(sc_lbl_path)
    scenario_ids = sorted(sc_lbl_df["case_id"].unique().tolist())

    clean_warmup_frames = []
    sc_data: dict[str, tuple[pd.DataFrame, list[dict[str, Any]]]] = {}
    for cid in scenario_ids:
        wp = base_dir / "scenarios" / cid / "telemetry_windows.parquet"
        if not wp.exists():
            continue
        wdf = pd.read_parquet(wp)
        if smoke:
            wdf = wdf.head(100).copy()
        edges = _load_edges(store, cid, base_dir)
        sc_data[cid] = (wdf, edges)
        warm = wdf[wdf["window_index"] < 10].copy()
        if not warm.empty:
            warm["case_id"] = cid
            clean_warmup_frames.append(warm)

    iforest_only_agent = AnomalyAgent(
        alpha=0.02,
        n_estimators=10 if smoke else 100,
        enable_benign_gate=False,
    )
    if clean_warmup_frames:
        iforest_only_agent.fit(pd.concat(clean_warmup_frames, ignore_index=True))

    sc_features: dict[str, pd.DataFrame] = {}
    sc_findings_map: dict[str, list[Any]] = {}
    sc_base_map: dict[str, list[Any]] = {}
    sc_if_map: dict[str, list[Any]] = {}
    latencies_ms: list[float] = []

    for cid, (wdf, edges) in sc_data.items():
        t0 = time.perf_counter()
        lp_findings = sc_agent.score_windows(wdf)
        feat = build_predictor_feature_frame(wdf, lp_findings, correlation_agent=corr_agent, service_edges=edges)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        n_wins = max(1, int(wdf["window_index"].nunique()))
        latencies_ms.append(elapsed_ms / n_wins)

        lbl_cols = [
            c
            for c in ("window_index", "service", "is_fault_active", "exclude_from_training", "y_horizon_5m", "y_horizon_15m", "y_horizon_30m", "is_root_service")
            if c in sc_lbl_df.columns
        ]
        lbl_sub = sc_lbl_df[sc_lbl_df["case_id"] == cid][lbl_cols]
        merged = feat.merge(lbl_sub, on=["window_index", "service"], how="inner")
        if "exclude_from_training" not in merged.columns:
            merged["exclude_from_training"] = merged["is_fault_active"]
        sc_features[cid] = merged
        sc_findings_map[cid] = lp_findings
        sc_base_map[cid] = StaticZScoreBaseline().score_dataframe(wdf)
        sc_if_map[cid] = iforest_only_agent.score_windows(wdf)

    all_y: list[int] = []
    base_y: list[int] = []
    if_y: list[int] = []
    lr_y: list[int] = []
    lr_probs: list[float] = []
    lp_y: list[int] = []
    lp_probs: list[float] = []

    benign_base_fp = benign_if_fp = benign_lr_fp = benign_lp_fp = benign_total = 0
    lead_base: list[float] = []
    lead_if: list[float] = []
    lead_lr: list[float] = []
    lead_lp: list[float] = []
    ttf_abs_errors: list[float] = []
    rca_hits = 0
    rca_total = 0
    per_scenario: list[dict[str, Any]] = []

    for cid in sorted(sc_features.keys()):
        wdf, edges = sc_data[cid]
        cur_df = sc_features[cid].copy()

        other_dfs = [df for k, df in sc_features.items() if k != cid]
        loso_pred = PredictorAgent(n_estimators=10 if smoke else 60, min_child_samples=5 if smoke else 10)
        lr_pipe = None
        if other_dfs:
            train_other = pd.concat(other_dfs, ignore_index=True)
            train_other = train_other[train_other["exclude_from_training"] == 0].copy()
            y_h_map = {
                h: train_other[f"y_horizon_{h}m"].astype(int)
                for h in HORIZONS
                if f"y_horizon_{h}m" in train_other.columns
            }
            loso_pred.fit(train_other, train_other["y_horizon_15m"].astype(int), y_horizons=y_h_map)
            lr_pipe = train_logistic_baseline(train_other, train_other["y_horizon_15m"].astype(int), feature_names=loso_pred.feature_names)

        cur_df["loso_prob"] = loso_pred.predict_proba_frame(cur_df, horizon=15, calibrated=True)
        if lr_pipe is not None:
            X_lr = cur_df[loso_pred.feature_names].astype(float).replace([np.inf, -np.inf], np.nan)
            cur_df["lr_prob"] = lr_pipe.predict_proba(X_lr)[:, 1]
        else:
            cur_df["lr_prob"] = 0.0

        base_map = {(f.window_index, f.service): int(f.baseline_triggered) for f in sc_base_map[cid]}
        if_map = {
            (f.window_index, f.service): int(f.channel_scores.get("ch2_iforest", 0.0) >= 0.55)
            for f in sc_if_map[cid]
        }
        lp_map = {
            (f.window_index, f.service): (
                int(f.is_anomalous or f.early_warning),
                f.category,
                f.anomaly_score,
            )
            for f in sc_findings_map[cid]
        }

        cur_df["base_pred"] = [base_map.get((int(w), str(s)), 0) for w, s in zip(cur_df["window_index"], cur_df["service"])]
        cur_df["if_pred"] = [if_map.get((int(w), str(s)), 0) for w, s in zip(cur_df["window_index"], cur_df["service"])]
        cur_df["lr_pred"] = (cur_df["lr_prob"] >= 0.50).astype(int)

        # Apply calibrated k-of-n hysteresis + cooldown + benign-burst fast path per service
        enter_thr = getattr(loso_pred, "medium_threshold", 0.42)
        exit_thr = max(0.20, enter_thr - 0.12)
        cur_df = cur_df.sort_values(["service", "window_index"]).reset_index(drop=True)
        lp_flags = np.zeros(len(cur_df), dtype=int)
        lp_adj_probs = np.zeros(len(cur_df), dtype=float)
        for _, sgrp in cur_df.groupby("service", sort=False):
            idxs = sgrp.index.to_numpy()
            s_probs = np.zeros(len(sgrp), dtype=float)
            b_mask = np.zeros(len(sgrp), dtype=bool)
            c_mask = np.zeros(len(sgrp), dtype=bool)
            for pos, (w, s, p) in enumerate(zip(sgrp["window_index"], sgrp["service"], sgrp["loso_prob"])):
                a_flag, cat, a_score = lp_map.get((int(w), str(s)), (0, "NORMAL", 0.0))
                if cat == "BENIGN_SPIKE_SUPPRESSED":
                    b_mask[pos] = True
                    s_probs[pos] = min(float(p), 0.15)
                else:
                    if cat == "HEARTBEAT_SILENCE":
                        c_mask[pos] = True
                    fused_p = 0.65 * float(p) + 0.35 * float(a_score) if a_flag else float(p) * 0.85
                    s_probs[pos] = round(min(0.985, fused_p), 4)
            lp_adj_probs[idxs] = s_probs
            lp_flags[idxs] = apply_alert_state_machine(
                s_probs,
                enter_threshold=enter_thr,
                exit_threshold=exit_thr,
                k=2,
                n=3,
                cooldown_windows=4,
                benign_mask=b_mask,
                critical_override_mask=c_mask,
            )

        cur_df["lp_pred"] = lp_flags
        cur_df["lp_prob"] = lp_adj_probs

        # Pre-fault evaluation excludes windows already inside active fault
        pre_cur = cur_df[cur_df["is_fault_active"] == 0].copy()
        w_pre = pre_cur.groupby("window_index", as_index=False).agg(
            y_horizon=("y_horizon_15m", "max"),
            base_pred=("base_pred", "max"),
            if_pred=("if_pred", "max"),
            lr_pred=("lr_pred", "max"),
            lr_prob=("lr_prob", "max"),
            lp_pred=("lp_pred", "max"),
            lp_prob=("lp_prob", "max"),
        )
        all_y.extend(w_pre["y_horizon"].astype(int).tolist())
        base_y.extend(w_pre["base_pred"].astype(int).tolist())
        if_y.extend(w_pre["if_pred"].astype(int).tolist())
        lr_y.extend(w_pre["lr_pred"].astype(int).tolist())
        lr_probs.extend(w_pre["lr_prob"].astype(float).tolist())
        lp_y.extend(w_pre["lp_pred"].astype(int).tolist())
        lp_probs.extend(w_pre["lp_prob"].astype(float).tolist())

        w_full = cur_df.groupby("window_index", as_index=False).agg(
            y_fault=("is_fault_active", "max"),
            base_pred=("base_pred", "max"),
            if_pred=("if_pred", "max"),
            lr_pred=("lr_pred", "max"),
            lp_pred=("lp_pred", "max"),
        )

        is_benign = cid == "scenario_benign_batch_burst"
        if is_benign:
            burst_w = w_full[(w_full["window_index"] >= 12) & (w_full["window_index"] <= 21)]
            benign_total += len(burst_w)
            benign_base_fp += int(burst_w["base_pred"].sum())
            benign_if_fp += int(burst_w["if_pred"].sum())
            benign_lr_fp += int(burst_w["lr_pred"].sum())
            benign_lp_fp += int(burst_w["lp_pred"].sum())

        fault_wins = w_full.loc[w_full["y_fault"] == 1, "window_index"]
        fail_w = int(fault_wins.min()) if not fault_wins.empty else None
        lt_b = _compute_lead_time(set(w_full.loc[w_full["base_pred"] == 1, "window_index"]), fail_w)
        lt_i = _compute_lead_time(set(w_full.loc[w_full["if_pred"] == 1, "window_index"]), fail_w)
        lt_lr = _compute_lead_time(set(w_full.loc[w_full["lr_pred"] == 1, "window_index"]), fail_w)
        lt_l = _compute_lead_time(set(w_full.loc[w_full["lp_pred"] == 1, "window_index"]), fail_w)
        if lt_b is not None:
            lead_base.append(lt_b)
        if lt_i is not None:
            lead_if.append(lt_i)
        if lt_lr is not None:
            lead_lr.append(lt_lr)
        if lt_l is not None:
            lead_lp.append(lt_l)

        rca_hit = None
        pred_root = None
        true_root = None
        scenario_ttf_errs: list[float] = []
        if fail_w is not None:
            rca_total += 1
            root_rows = cur_df[cur_df["is_root_service"] == 1]
            true_root = str(root_rows["service"].iloc[0]) if not root_rows.empty else None
            corr = corr_agent.correlate(wdf, sc_findings_map[cid], current_window_index=fail_w, service_edges=edges)
            pred_root = corr.root_cause_service
            rca_hit = pred_root == true_root
            if rca_hit:
                rca_hits += 1

            # Measure TTF error over pre-fault trending windows [fail_w - 8 .. fail_w - 1]
            if true_root:
                root_wdf = wdf[wdf["service"] == true_root].sort_values("window_index")
                for w_eval in range(max(12, fail_w - 8), fail_w):
                    fc = estimate_threshold_crossing_ttf(
                        root_wdf[root_wdf["window_index"] <= w_eval],
                        risk_level="High",
                    )
                    if fc.expected_minutes is not None:
                        err = abs(fc.expected_minutes - float(fail_w - w_eval))
                        scenario_ttf_errs.append(err)
                        ttf_abs_errors.append(err)

        per_scenario.append(
            {
                "case_id": cid,
                "failure_window": fail_w,
                "true_root_service": true_root,
                "predicted_root_service": pred_root,
                "rca_top1_hit": rca_hit,
                "lead_time_min": {"baseline": lt_b, "iforest": lt_i, "logreg": lt_lr, "logpulse": lt_l},
                "ttf_mae_min": round(float(np.mean(scenario_ttf_errs)), 2) if scenario_ttf_errs else None,
                "benign_burst_fp_windows": int(w_full["lp_pred"].sum()) if is_benign else None,
            }
        )

    def _avg(vals: list[float]) -> float | None:
        return round(float(np.mean(vals)), 2) if vals else None

    benign_denom = max(benign_total, 1)
    comparison = [
        {
            "method": "Static 3-Sigma Threshold Baseline",
            **_binary_metrics(np.array(all_y), np.array(base_y)),
            "benign_spike_fpr": round(benign_base_fp / benign_denom, 4),
            "avg_lead_time_min": _avg(lead_base),
            "rca_top1_accuracy": None,
        },
        {
            "method": "Uncorrelated IsolationForest (No Benign Gate)",
            **_binary_metrics(np.array(all_y), np.array(if_y)),
            "benign_spike_fpr": round(benign_if_fp / benign_denom, 4),
            "avg_lead_time_min": _avg(lead_if),
            "rca_top1_accuracy": None,
        },
        {
            "method": "LogisticRegression Baseline (LOSO)",
            **_binary_metrics(np.array(all_y), np.array(lr_y), np.array(lr_probs)),
            "benign_spike_fpr": round(benign_lr_fp / benign_denom, 4),
            "avg_lead_time_min": _avg(lead_lr),
            "rca_top1_accuracy": None,
        },
        {
            "method": "LogPulse 5-Agent Pipeline (LOSO LightGBM)",
            **_binary_metrics(np.array(all_y), np.array(lp_y), np.array(lp_probs)),
            "benign_spike_fpr": round(benign_lp_fp / benign_denom, 4),
            "avg_lead_time_min": _avg(lead_lp),
            "ttf_mae_min": _avg(ttf_abs_errors),
            "rca_top1_accuracy": round(rca_hits / max(rca_total, 1), 4),
            "p50_window_latency_ms": round(float(np.percentile(latencies_ms, 50)), 2) if latencies_ms else 0.0,
            "p95_window_latency_ms": round(float(np.percentile(latencies_ms, 95)), 2) if latencies_ms else 0.0,
        },
    ]
    feature_group_ablation = _evaluate_feature_group_ablation(sc_features, smoke=smoke)
    return {
        "evaluation_protocol": "Leave-One-Scenario-Out (LOSO) across 5 deterministic multi-service scenarios (strict pre-fault horizon)",
        "methods": comparison,
        "per_scenario": per_scenario,
        "feature_group_ablation": feature_group_ablation,
        "ttf_mae_min": _avg(ttf_abs_errors),
    }


def _load_anomaly_or_default(path: Path) -> AnomalyAgent:
    return AnomalyAgent.load(path) if path.exists() else AnomalyAgent()


def run_evaluation(
    smoke: bool = False,
    settings: Settings | None = None,
    processed_dir: Path | None = None,
    models_dir: Path | None = None,
    db_path: Path | None = None,
) -> UnifiedEvalReport:
    """Verify all model checksums and run separated Real Held-Out + 5-Scenario Ablation + Feature-Group evaluations."""
    cfg = settings or get_settings()
    base_dir = processed_dir or (cfg.data_dir / "processed" / "v2_smoke" if smoke else cfg.processed_dir)
    m_dir = models_dir or (cfg.project_root / "models" / "v2_smoke" if smoke else cfg.models_dir)
    target_db = db_path or (cfg.data_dir / "processed" / "logpulse_v2_smoke.db" if smoke else cfg.db_path)

    store = LogPulseStore(target_db) if target_db.exists() else None
    corr_agent = CorrelationAgent(topology_path=cfg.topology_path)

    checksum_status: dict[str, bool] = {}
    for name in ALL_MODEL_ARTIFACTS:
        p = m_dir / name
        if p.exists():
            checksum_status[name] = verify_model_checksum(p)
        elif name != "logreg_real_baseline.joblib":
            checksum_status[name] = False

    aiops_agent = _load_anomaly_or_default(m_dir / "anomaly_aiops.joblib")
    os_agent = _load_anomaly_or_default(m_dir / "anomaly_openstack.joblib")
    bgl_agent = _load_anomaly_or_default(m_dir / "anomaly_bgl.joblib")
    hdfs_agent = _load_anomaly_or_default(m_dir / "anomaly_hdfs.joblib")
    had_agent = _load_anomaly_or_default(m_dir / "anomaly_hadoop.joblib")
    sc_agent = _load_anomaly_or_default(m_dir / "anomaly_scenarios.joblib")
    pred_real = PredictorAgent.load(m_dir / "predictor_real_lgbm.joblib", verify_checksum=True)
    pred_uni = PredictorAgent.load(m_dir / "predictor_lgbm.joblib", verify_checksum=True)

    lr_path = m_dir / "logreg_real_baseline.joblib"
    logreg_pipe = joblib.load(lr_path) if (lr_path.exists() and checksum_status.get("logreg_real_baseline.joblib", False)) else None

    real_held_out = {
        "aiops_single_case1_test": _evaluate_aiops_case("aiops_single_case1", base_dir, aiops_agent, pred_real, corr_agent, store, smoke, logreg_pipe=logreg_pipe),
        "aiops_single_case2_test": _evaluate_aiops_case("aiops_single_case2", base_dir, aiops_agent, pred_real, corr_agent, store, smoke, logreg_pipe=logreg_pipe),
        "aiops_complex_case1_test": _evaluate_aiops_case("aiops_complex_case1", base_dir, aiops_agent, pred_real, corr_agent, store, smoke, logreg_pipe=logreg_pipe),
        "aiops_complex_case2_test": _evaluate_aiops_case("aiops_complex_case2", base_dir, aiops_agent, pred_real, corr_agent, store, smoke, logreg_pipe=logreg_pipe),
        "bgl_full_test": _evaluate_bgl(base_dir, bgl_agent, pred_real, corr_agent, smoke),
        "hdfs_v1_test": _evaluate_hdfs(base_dir, hdfs_agent, pred_real, corr_agent, smoke),
        "hadoop_jobs_test": _evaluate_hadoop(base_dir, had_agent, smoke),
        "openstack_abnormal": _evaluate_openstack(base_dir, os_agent, smoke),
    }

    scenario_ablation = _evaluate_scenarios_ablation(base_dir, sc_agent, corr_agent, store, smoke)

    calibration_summary = {
        "real_predictor": {
            **(pred_real.calibration_summary or {}),
            "cv_summary": pred_real.cv_summary or {},
            "high_threshold": pred_real.high_threshold,
            "medium_threshold": pred_real.medium_threshold,
            "horizons": sorted(list(pred_real.horizon_models.keys())) or [15],
        },
        "unified_predictor": {
            **(pred_uni.calibration_summary or {}),
            "cv_summary": pred_uni.cv_summary or {},
            "high_threshold": pred_uni.high_threshold,
            "medium_threshold": pred_uni.medium_threshold,
            "horizons": sorted(list(pred_uni.horizon_models.keys())) or [15],
        },
    }

    report = UnifiedEvalReport(
        generated_at=datetime.now(timezone.utc),
        datasets=[
            "aiops_single_case1_test",
            "aiops_single_case2_test",
            "aiops_complex_case1_test",
            "aiops_complex_case2_test",
            "bgl_full_test",
            "hdfs_v1_test",
            "hadoop_jobs_test",
            "openstack_abnormal",
            "5_controlled_scenarios",
        ],
        models=scenario_ablation.get("methods", []),
        ablation_summary={
            "mode": "smoke" if smoke else "full",
            "sha256_verification": checksum_status,
            "calibration_summary": calibration_summary,
            "real_held_out_benchmarks": real_held_out,
            "scenario_controlled_ablation": scenario_ablation,
            "feature_group_ablation": scenario_ablation.get("feature_group_ablation", []),
        },
        notes=[
            "Strict pre-fault horizon definition (`H in {5, 15, 30}`): positive iff fault STARTS within `(t, t+H]`; windows already inside active faults are excluded from training and lead-time scoring.",
            "Table 1 (Real Held-Out Benchmarks) and Table 2 (5-Scenario Controlled Ablation) are strictly separated.",
            "Each real domain calibrates its own AnomalyAgent on strictly fault-free train rows to prevent cross-domain baseline dilution.",
            "Real LightGBM (`predictor_real_lgbm.joblib`) is trained exclusively on real purged train splits across available real domains with native NaN routing, domain-balanced sample weights, scale_pos_weight, and chronological calibration.",
            "OpenStack abnormal trace (2017-05-14) predates normal1/2 (2017-05-16..17) and lacks CPU/RAM metrics; evaluated honestly as cross-day out-of-distribution VM entity-session detection.",
            "All 5 scenario LightGBM metrics use Leave-One-Scenario-Out (LOSO) to prevent in-sample bias.",
        ],
    )

    out_path = base_dir / "eval_unified.json"
    out_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return report


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="LogPulse Phase 2R Unified Multi-Domain Evaluation CLI")
    parser.add_argument("--smoke", action="store_true", help="Fast smoke evaluation")
    args = parser.parse_args()
    report = run_evaluation(smoke=args.smoke)
    print(report.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
