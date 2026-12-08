"""Unit and smoke integration tests for Phase 2 Agents (2, 3, 4) and ML pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from backend.agents.anomaly import AnomalyAgent, Order1MarkovSequenceScorer
from backend.agents.baseline import StaticZScoreBaseline
from backend.agents.correlation import CorrelationAgent
from backend.agents.predictor import (
    PredictorAgent,
    build_predictor_feature_frame,
    compute_file_sha256,
    estimate_damped_holt_ttf,
    verify_model_checksum,
)
from backend.config import get_settings
from backend.ingest.scenarios import (
    build_scenario_1_db_pool_cascade,
    build_scenario_2_memory_leak_oom,
    build_scenario_5_benign_batch_burst,
    generate_all_scenarios,
)
from backend.ml.evaluate import run_evaluation
from backend.ml.splits import build_all_splits
from backend.ml.train import cross_platform_file_lock, run_training


def test_baseline_triggers_on_benign_burst_and_static_thresholds() -> None:
    benign = build_scenario_5_benign_batch_burst()
    base = StaticZScoreBaseline()
    findings = base.score_dataframe(benign.windows_df)
    burst_triggers = [
        f for f in findings if f.service == "telemetry-ingest" and 12 <= f.window_index <= 21 and f.baseline_triggered
    ]
    # Classical 3-sigma volume rule should falsely alarm on the 3.5x healthy batch burst
    assert len(burst_triggers) >= 1


def test_anomaly_agent_benign_suppression_silence_and_positive_thresholds() -> None:
    bundles = generate_all_scenarios()
    warmup = pd.concat(
        [b.windows_df[b.windows_df["window_index"] < 10].assign(case_id=b.summary.case_id) for b in bundles],
        ignore_index=True,
    )

    agent = AnomalyAgent(alpha=0.02, n_estimators=40)
    agent.fit(warmup)

    # Strict positive thresholds (prevents legacy threshold=0.0 -> 100% FPR bug)
    assert agent.ch1_threshold > 0.0
    assert agent.ch2_threshold > 0.0
    assert agent.ch3_threshold > 0.0
    assert agent.fused_threshold >= 0.50

    # Scenario 5 benign burst: 0% false alarms during burst windows AND across post-burst cooldown (w=0..29)
    benign = [b for b in bundles if b.summary.case_id == "scenario_benign_batch_burst"][0]
    benign_findings = agent.score_windows(benign.windows_df)
    burst_ti = [f for f in benign_findings if f.service == "telemetry-ingest" and 12 <= f.window_index <= 21]
    assert len(burst_ti) == 10
    assert all(not f.is_anomalous for f in burst_ti)
    assert all(f.anomaly_score <= 0.20 for f in burst_ti)
    assert any(f.category == "BENIGN_SPIKE_SUPPRESSED" for f in burst_ti)
    assert not any(f.is_anomalous for f in benign_findings)

    # Scenario 2 OOM leak: detects early warning before w=25 AND HEARTBEAT_SILENCE at w=26..27
    oom = [b for b in bundles if b.summary.case_id == "scenario_memory_leak_oom"][0]
    oom_findings = agent.score_windows(oom.windows_df)
    ti_oom = [f for f in oom_findings if f.service == "telemetry-ingest"]
    assert any((f.is_anomalous or f.early_warning) and 12 <= f.window_index < 25 for f in ti_oom)
    silent_hits = [f for f in ti_oom if f.window_index in (26, 27) and f.category == "HEARTBEAT_SILENCE"]
    assert len(silent_hits) == 2


def test_markov_sequence_scorer_catches_unseen_transitions_and_slow_lifecycle() -> None:
    normal_seq = json.dumps(["T0001", "T0002", "T0003", "T0004", "T0005", "T0006"])
    train_sessions = pd.DataFrame(
        [
            {
                "entity_id": f"vm-norm-{i}",
                "window_index": i % 10,
                "service": "nova-compute",
                "template_sequence": normal_seq,
                "duration_sec": 43.5 + (i % 3) * 0.3,
                "event_count": 6,
                "sample_log_ids": "[]",
            }
            for i in range(40)
        ]
    )
    scorer = Order1MarkovSequenceScorer()
    scorer.fit(train_sessions)

    test_sessions = pd.DataFrame(
        [
            {
                "entity_id": "vm-clean",
                "window_index": 1,
                "service": "nova-compute",
                "template_sequence": normal_seq,
                "duration_sec": 43.8,
                "event_count": 6,
                "sample_log_ids": "[]",
            },
            {
                "entity_id": "vm-slow-boot",
                "window_index": 2,
                "service": "nova-compute",
                "template_sequence": normal_seq,
                "duration_sec": 68.5,
                "event_count": 6,
                "sample_log_ids": "[]",
            },
            {
                "entity_id": "vm-bad-seq",
                "window_index": 3,
                "service": "nova-compute",
                "template_sequence": json.dumps(["T0001", "T0099", "T0088", "T0077", "T0006", "T0005"]),
                "duration_sec": 44.0,
                "event_count": 6,
                "sample_log_ids": "[]",
            },
        ]
    )
    scored = scorer.score_sessions(test_sessions).set_index("entity_id")
    assert scored.loc["vm-slow-boot", "sequence_raw_score"] > scored.loc["vm-clean", "sequence_raw_score"] + 10.0
    assert scored.loc["vm-bad-seq", "sequence_raw_score"] > scored.loc["vm-clean", "sequence_raw_score"] + 3.0


def test_correlation_agent_rca_identifies_root_cause() -> None:
    sc1 = build_scenario_1_db_pool_cascade()
    agent2 = AnomalyAgent(alpha=0.02, n_estimators=20)
    agent2.fit(sc1.windows_df[sc1.windows_df["window_index"] < 10])
    findings = agent2.score_windows(sc1.windows_df)

    corr_agent = CorrelationAgent()
    res = corr_agent.correlate(
        windows_df=sc1.windows_df,
        findings=findings,
        current_window_index=24,
        service_edges=sc1.edges_df.to_dict(orient="records"),
    )
    assert res.root_cause_service == "postgres-state-db"
    assert res.propagation_path[0] == "postgres-state-db"
    assert len(res.nodes) == 4
    assert len(res.causal_edges) >= 4
    assert len(res.timeline) > 0


def test_predictor_lightgbm_treeshap_holt_ttf_and_checksum_fallback(tmp_path: Path) -> None:
    sc1 = build_scenario_1_db_pool_cascade()
    sc2 = build_scenario_2_memory_leak_oom()
    sc5 = build_scenario_5_benign_batch_burst()

    warmup = pd.concat([b.windows_df[b.windows_df["window_index"] < 10] for b in (sc1, sc2, sc5)], ignore_index=True)
    agent2 = AnomalyAgent(alpha=0.02, n_estimators=20).fit(warmup)
    corr_agent = CorrelationAgent()

    # Build training frame (including synthetic NaN CPU/RAM rows to prove native NaN support)
    feat_parts, y_parts = [], []
    for b, fail_w in [(sc1, 24), (sc2, 25), (sc5, None)]:
        f_list = agent2.score_windows(b.windows_df)
        ff = build_predictor_feature_frame(
            b.windows_df, f_list, correlation_agent=corr_agent, service_edges=b.edges_df.to_dict(orient="records")
        )
        y = np.zeros(len(ff), dtype=int) if fail_w is None else (ff["window_index"] >= fail_w - 13).astype(int).to_numpy()
        feat_parts.append(ff)
        y_parts.append(y)

    X_train = pd.concat(feat_parts, ignore_index=True)
    y_train = np.concatenate(y_parts)
    # Inject NaNs into 10 rows to verify LightGBM handles OpenStack-like missing metrics natively
    X_train.loc[:9, ["cpu_mean_pct", "mem_mean_pct"]] = np.nan

    pred_agent = PredictorAgent(n_estimators=25, min_child_samples=5).fit(X_train, y_train)
    assert pred_agent.is_fitted

    # Predict on Scenario 2 at w=21 (rising memory leak before OOM at w=25)
    f_sc2 = agent2.score_windows(sc2.windows_df)
    corr_sc2 = corr_agent.correlate(sc2.windows_df, f_sc2, 21, sc2.edges_df.to_dict(orient="records"))
    pred_sc2 = pred_agent.predict_incident(
        case_id=sc2.summary.case_id,
        windows_df=sc2.windows_df,
        findings=f_sc2,
        correlation=corr_sc2,
        current_window_index=21,
        correlation_agent=corr_agent,
        service_edges=sc2.edges_df.to_dict(orient="records"),
    )
    assert pred_sc2.risk_level in {"Medium", "High"}
    assert len(pred_sc2.shap_drivers) == 5
    assert len(pred_sc2.shap_groups) >= 1
    assert pred_sc2.ttf_status == "trending"
    assert pred_sc2.ttf_minutes is not None and pred_sc2.ttf_minutes > 0.0
    assert pred_sc2.ttf_low_minutes is not None and pred_sc2.ttf_high_minutes is not None
    assert pred_sc2.ttf_low_minutes <= pred_sc2.ttf_minutes <= pred_sc2.ttf_high_minutes
    assert pred_sc2.ttf_metric in {"mem_mean_pct", "cpu_mean_pct", "p95_latency_ms"}

    # Already-breached fault / heartbeat silence returns "no trend" (not ~0.0 min)
    corr_sc2_crash = corr_agent.correlate(sc2.windows_df, f_sc2, 26, sc2.edges_df.to_dict(orient="records"))
    pred_sc2_crash = pred_agent.predict_incident(
        case_id=sc2.summary.case_id,
        windows_df=sc2.windows_df,
        findings=f_sc2,
        correlation=corr_sc2_crash,
        current_window_index=26,
        correlation_agent=corr_agent,
        service_edges=sc2.edges_df.to_dict(orient="records"),
    )
    assert pred_sc2_crash.ttf_status == "no trend"
    assert pred_sc2_crash.ttf_minutes is None

    # Damped Holt returns None on Low risk
    ttf_low, metric_low = estimate_damped_holt_ttf(sc5.windows_df[sc5.windows_df["service"] == "telemetry-ingest"], "Low")
    assert ttf_low is None and metric_low is None

    # SHA-256 verification and tamper fallback
    m_path = tmp_path / "predictor_lgbm.joblib"
    pred_agent.save(m_path)
    digest = compute_file_sha256(m_path)
    (tmp_path / "sha256sums.txt").write_text(f"{digest}  {m_path.name}\n", encoding="utf-8")
    assert verify_model_checksum(m_path) is True
    loaded_ok = PredictorAgent.load(m_path, verify_checksum=True)
    assert loaded_ok.model_variant == "lightgbm"

    # Tamper with checksum -> safe fallback
    (tmp_path / "sha256sums.txt").write_text(f"{'0' * 64}  {m_path.name}\n", encoding="utf-8")
    assert verify_model_checksum(m_path) is False
    loaded_fb = PredictorAgent.load(m_path, verify_checksum=True)
    assert loaded_fb.model_variant == "analytical_fallback"


def test_cross_platform_file_lock(tmp_path: Path) -> None:
    lock_file = tmp_path / ".train.lock"
    with cross_platform_file_lock(lock_file):
        with pytest.raises(OSError):
            with cross_platform_file_lock(lock_file):
                pass
    # Lock cleanly released
    with cross_platform_file_lock(lock_file):
        assert lock_file.exists()


def test_zero_label_leakage_in_agents_modules() -> None:
    root = Path(__file__).resolve().parent.parent / "backend"
    forbidden = ("groundtruth.json", "anomaly_labels.txt", "anomaly_label.csv", "abnormal_label.txt")
    for sub_dir in (root / "agents", root / "api"):
        for py_file in sorted(sub_dir.rglob("*.py")):
            text = py_file.read_text(encoding="utf-8").lower()
            for token in forbidden:
                assert token not in text, f"Label leakage token `{token}` found in {py_file.name}"
    ingest_feat = (root / "ingest" / "features.py").read_text(encoding="utf-8").split('"""')[2:]
    body = "".join(ingest_feat[i] for i in range(0, len(ingest_feat), 2)).lower()
    for token in ("groundtruth.json", "anomaly_labels.txt", "anomaly_label.csv", "abnormal_label.txt"):
        assert token not in body


def test_openstack_cross_miner_markov_no_auroc_collapse() -> None:
    from sklearn.metrics import roc_auc_score

    normal_seq = json.dumps(["T0001", "T0002", "T0003", "T0004", "T0005", "T0006"])
    train_sessions = pd.DataFrame(
        [
            {
                "entity_id": f"vm-norm-{i}",
                "window_index": i % 10,
                "service": "nova-compute",
                "template_sequence": normal_seq,
                "duration_sec": 43.2 + (i % 3) * 0.4,
                "event_count": 6,
                "sample_log_ids": "[]",
            }
            for i in range(40)
        ]
    )
    agent = AnomalyAgent(alpha=0.01, n_estimators=20)
    agent.markov_scorer.fit(train_sessions)

    # Simulate independent Drain3 miner numbering (T0091..T0096) on 20 test VMs (18 normal, 2 slow anomalous)
    re_seq = json.dumps(["T0091", "T0092", "T0093", "T0094", "T0095", "T0096"])
    test_sessions = pd.DataFrame(
        [
            {
                "entity_id": f"vm-test-{i}",
                "window_index": i % 5,
                "service": "nova-compute",
                "template_sequence": re_seq,
                "duration_sec": 62.5 if i >= 18 else 43.3 + (i % 3) * 0.4,
                "event_count": 6,
                "sample_log_ids": "[]",
            }
            for i in range(20)
        ]
    )
    scored = agent.score_entity_sessions(test_sessions)
    y_true = np.array([1 if i >= 18 else 0 for i in range(20)])
    y_pred = scored["is_anomalous"].astype(int).to_numpy()
    y_prob = scored["anomaly_score"].astype(float).to_numpy()
    fpr = float(((y_true == 0) & (y_pred == 1)).sum()) / float((y_true == 0).sum())
    auroc = float(roc_auc_score(y_true, y_prob))
    assert auroc > 0.90
    assert fpr < 0.10


def test_strict_prefault_labels_calibration_and_state_machine() -> None:
    from backend.agents.predictor import apply_alert_state_machine
    from backend.ml.splits import _compute_strict_prefault_horizons

    ts = np.arange(0, 30 * 60, 60, dtype=np.int64)
    active = np.array([1 if w >= 20 else 0 for w in range(30)], dtype=int)
    horizons = _compute_strict_prefault_horizons(ts, active, (5, 15, 30))
    # Inside active fault (w >= 20) MUST be 0 for all strict pre-fault horizons
    assert horizons[5][20:].sum() == 0
    assert horizons[15][20:].sum() == 0
    assert horizons[30][20:].sum() == 0
    # Exactly H minutes before fault start (w=20)
    assert horizons[5][15:20].sum() == 5 and horizons[5][14] == 0
    assert horizons[15][5:20].sum() == 15 and horizons[15][4] == 0

    # k-of-n (2 of 3) rejects isolated 1-window spike, triggers on 2-of-3, respects benign mask
    probs = np.array([0.10, 0.55, 0.10, 0.10, 0.52, 0.54, 0.45, 0.15, 0.80])
    benign = np.array([False] * 8 + [True])
    alerts = apply_alert_state_machine(probs, enter_threshold=0.50, exit_threshold=0.38, k=2, n=3, cooldown_windows=2, benign_mask=benign)
    assert alerts[1] == 0  # isolated single-window blip suppressed
    assert alerts[5] == 1 and alerts[6] == 1  # 2-of-3 + hysteresis holds
    assert alerts[8] == 0  # benign burst forced off


def test_eval_unified_no_logpulse_auroc_collapse_or_high_fpr() -> None:
    cfg = get_settings()
    eval_path = cfg.processed_dir / "eval_unified.json"
    if not eval_path.exists():
        pytest.skip("Run `python -m backend.ml.evaluate` first")

    rep = json.loads(eval_path.read_text(encoding="utf-8"))
    real_bench = rep.get("ablation_summary", {}).get("real_held_out_benchmarks", {})
    logpulse_keys = (
        "logpulse_anomaly_window",
        "logpulse_predictor_lgbm_h15m",
        "logpulse_predictor_lgbm_window_h15m",
        "logpulse_ch3_markov_entity",
    )
    for ds_name, entry in real_bench.items():
        if not isinstance(entry, dict) or entry.get("status") == "missing_artifacts":
            continue
        for k in logpulse_keys:
            m = entry.get(k)
            if not isinstance(m, dict):
                continue
            if "auroc" in m and m["auroc"] is not None:
                assert m["auroc"] > 0.5, f"{ds_name}.{k} AUROC={m['auroc']} <= 0.5"
            if "fpr" in m and m["fpr"] is not None:
                assert m["fpr"] < 0.50, f"{ds_name}.{k} FPR={m['fpr']} >= 0.50"

    methods = rep.get("ablation_summary", {}).get("scenario_controlled_ablation", {}).get("methods", [])
    for m in methods:
        if "LogPulse" in str(m.get("method", "")):
            if m.get("auroc") is not None:
                assert m["auroc"] > 0.5
            assert m["fpr"] < 0.50
            assert m["benign_spike_fpr"] == 0.0


def test_ml_smoke_pipeline_end_to_end(tmp_path: Path) -> None:
    cfg = get_settings()
    smoke_data = cfg.data_dir / "processed" / "v2_smoke"
    if not smoke_data.exists():
        pytest.skip("Run `python -m backend.ingest.cli --smoke --force` first")

    models_out = tmp_path / "models_smoke"
    split_rep = build_all_splits(smoke=True, processed_dir=smoke_data)
    assert (smoke_data / "data_quality_report.json").exists()
    for ds in (
        "aiops_single_case1",
        "aiops_single_case2",
        "aiops_complex_case1",
        "aiops_complex_case2",
        "bgl_full",
        "hdfs_v1",
        "hadoop_jobs",
        "openstack",
        "scenarios",
    ):
        assert ds in split_rep["datasets"], f"Missing `{ds}` in data_quality_report.json"

    train_rep = run_training(smoke=True, force=True, processed_dir=smoke_data, models_dir=models_out)
    assert (models_out / "sha256sums.txt").exists()
    expected_models = {
        "anomaly_aiops.joblib",
        "anomaly_openstack.joblib",
        "anomaly_bgl.joblib",
        "anomaly_hdfs.joblib",
        "anomaly_hadoop.joblib",
        "anomaly_scenarios.joblib",
        "predictor_real_lgbm.joblib",
        "predictor_lgbm.joblib",
    }
    assert expected_models.issubset(set(train_rep["sha256sums"].keys()))

    eval_rep = run_evaluation(smoke=True, processed_dir=smoke_data, models_dir=models_out)
    assert (smoke_data / "eval_unified.json").exists()
    real_bench = eval_rep.ablation_summary["real_held_out_benchmarks"]
    for key in (
        "aiops_single_case1_test",
        "aiops_single_case2_test",
        "aiops_complex_case1_test",
        "aiops_complex_case2_test",
        "bgl_full_test",
        "hdfs_v1_test",
        "hadoop_jobs_test",
        "openstack_abnormal",
    ):
        assert key in real_bench, f"Missing `{key}` in Table 1 real_held_out_benchmarks"
    assert "scenario_controlled_ablation" in eval_rep.ablation_summary
    assert all(eval_rep.ablation_summary["sha256_verification"].values())
