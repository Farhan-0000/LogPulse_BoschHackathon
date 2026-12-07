import json
import joblib
import numpy as np
import pandas as pd
from pathlib import Path

from training.detectors import statistical_scores, template_scores, consolidate
from training import train as trainer
from training import evaluate as evaluator


def test_three_detectors_produce_scores_and_evidence():
    frame = pd.DataFrame({
        "timestamp": pd.date_range("2024-01-01", periods=12, freq="min", tz="UTC"),
        "service": ["svc"] * 12,
        "log_volume": [10] * 11 + [100],
        "error_count": [0] * 11 + [8],
        "template_frequencies": [json.dumps({"known": 2})] * 11 + [json.dumps({"new_error": 20})],
        "log_ids": ["[\"L1\"]"] * 12,
    })
    stat, stat_ev = statistical_scores(frame, min_history=5)
    template, template_ev = template_scores(frame, min_history=5)
    assert stat[-1] > 0 and stat_ev[-1]
    assert template[-1] > 0 and template_ev[-1]["unseen_templates"]
    findings = consolidate(frame.iloc[-1:].reset_index(drop=True), stat[-1:], np.array([.9]), template[-1:], stat_ev[-1:], template_ev[-1:],
                           {"stat": .2, "isolation_forest": .5, "template": .5, "combined": .6})
    assert findings and findings[0]["supporting_log_ids"] == '["L1"]'


def test_adjacent_alerts_merge_without_dropping_detector_or_record_evidence():
    base = {"dataset":"openstack","scenario":"openstack","service":"nova-api","component":None,
            "entity_ids":["instance-1"],"category":"TEMPLATE_BURST","severity":"MEDIUM","anomaly_score":.67,
            "detectors":{"template":{"alert":True}},"contributing_features":["template_frequencies"],
            "supporting_logs":[{"message":"raw line"}],"trace_ids":["trace-1"],"source_record_ids":["log-1"]}
    rows = [{**base,"window_start":"2017-01-01T00:00:00+00:00"},
            {**base,"window_start":"2017-01-01T00:01:00+00:00"}]
    merged=evaluator._group_findings(rows)
    assert len(merged)==1 and merged[0]["window_count"]==2
    assert len(merged[0]["detector_results"])==2
    assert merged[0]["source_record_ids"]==["log-1"] and merged[0]["trace_ids"]==["trace-1"]


def test_detector_consolidation_keeps_source_row_index_for_evidence_alignment():
    frame = pd.DataFrame({"timestamp": pd.date_range("2024-01-01", periods=3, freq="min", tz="UTC"),
                          "service": ["svc"] * 3, "error_count": [0, 0, 0],
                          "log_ids": ['["before"]', '["actual-alert-row"]', '["after"]']})
    result = consolidate(frame, np.array([0.0, 0.9, 0.0]), np.array([0.0, 0.9, 0.0]), np.array([0.0, 0.9, 0.0]),
                         [{}, {}, {}], [{}, {}, {}], {"stat": 0.5, "isolation_forest": 0.5, "template": 0.5, "combined": 0.6})
    assert len(result) == 1
    assert result[0]["_row_index"] == 1


def test_small_explicit_training_saves_reloadable_artifacts(tmp_path, monkeypatch):
    monkeypatch.setattr(trainer, "ARTIFACTS", tmp_path / "models")
    base = tmp_path / "split"
    base.mkdir()
    train = pd.DataFrame({"service": ["svc"] * 30, "log_volume": np.arange(30), "error_count": np.zeros(30)})
    val = pd.DataFrame({"service": ["svc"] * 10, "log_volume": np.arange(10), "error_count": np.zeros(10)})
    train.to_parquet(base / "train.parquet")
    val.to_parquet(base / "validation.parquet")
    pd.DataFrame({"is_fault": [0] * 9 + [1]}).to_parquet(base / "validation_labels.parquet")
    result = trainer.train_one("toy", base, "aiopsarena")
    artifact = tmp_path / "models" / "aiopsarena" / Path(result["artifact_dir"]).name
    model = joblib.load(artifact / "isolation_forest.joblib")
    preprocessor = joblib.load(artifact / "preprocessor.joblib")
    assert model is not None and preprocessor is not None
    assert result["status"] == "trained"


def test_saved_model_evaluation_generates_predictions_without_retraining(tmp_path, monkeypatch):
    splits = tmp_path / "splits"
    base = splits / "aiopsarena" / "case1"
    base.mkdir(parents=True)
    monkeypatch.setattr(trainer, "ARTIFACTS", tmp_path / "models")
    monkeypatch.setattr(evaluator, "ARTIFACTS", tmp_path / "models")
    monkeypatch.setattr(evaluator, "SPLITS", splits)
    monkeypatch.setattr(evaluator, "OUT", tmp_path / "results")
    time = pd.date_range("2024-01-01", periods=50, freq="min", tz="UTC")
    base_frame = pd.DataFrame({"timestamp": time, "service": ["svc"]*50, "component": ["*"]*50,
                               "log_volume": [10]*50, "error_count": [0]*45+[1]*5,
                               "template_frequencies": [json.dumps({"ok": 10})]*45+[json.dumps({"err": 5})]*5,
                               "log_ids": ["[\"e1\"]"]*50})
    for name, data in (("train",base_frame.iloc[:30]),("validation",base_frame.iloc[30:40]),("test",base_frame.iloc[40:])):
        data.to_parquet(base/f"{name}.parquet",index=False)
        pd.DataFrame({"timestamp":data.timestamp,"service":data.service,"component":data.component,
                      "is_fault":[0]*len(data) if name!="test" else [1]*len(data)}).to_parquet(base/f"{name}_labels.parquet",index=False)
    trainer.train_one("case1",base,"aiopsarena")
    result=evaluator.evaluate_one("case1",base,"aiopsarena")
    assert result["test_rows"]==10
    assert (tmp_path/"results"/"predictions"/"aiopsarena"/"case1"/"test_predictions.parquet").exists()
