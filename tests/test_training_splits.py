import json

import pandas as pd

from scripts import prepare_training_splits as prep


def test_aiops_split_is_chronological_and_labels_are_sidecar(tmp_path, monkeypatch):
    features = tmp_path / "features"
    monkeypatch.setattr(prep, "FEATURE_ROOT", features)
    case = tmp_path / "Case-1"
    gt = case / "groundtruth"
    gt.mkdir(parents=True)
    (gt / "groundtruth.json").write_text(json.dumps({
        "timestamp": [1704068580], "service": ["checkout"], "cmdb_id": ["checkout-1"],
        "failure_type": ["cpu"], "duration": [240],
    }))
    times = pd.date_range("2024-01-01", periods=30, freq="min", tz="UTC")
    rows = pd.DataFrame({"timestamp": times, "service": ["checkout"] * 30,
                         "component": ["*"] * 30, "log_volume": range(30)})
    path = features / "aiopsarena" / "case1_features.parquet"
    path.parent.mkdir(parents=True)
    rows.to_parquet(path)

    result = prep.prepare_aiops(case, tmp_path / "splits", min_baseline_minutes=5)
    base = tmp_path / "splits" / "aiopsarena" / "case1"
    train = pd.read_parquet(base / "train.parquet")
    val = pd.read_parquet(base / "validation.parquet")
    test = pd.read_parquet(base / "test.parquet")
    test_labels = pd.read_parquet(base / "test_labels.parquet")
    assert result["overlapping_timestamps"] == 0
    assert "_label" not in train.columns and "is_fault" not in train.columns
    assert train["timestamp"].max() < val["timestamp"].min()
    assert val["timestamp"].max() < test["timestamp"].min()
    assert test_labels["is_fault"].sum() == 1


def test_openstack_duplicate_check_reports_exact_cross_source_overlap(tmp_path, monkeypatch):
    root = tmp_path / "OpenStack"
    root.mkdir()
    (root / "openstack_normal1.log").write_text("same\ntrain-only\n")
    (root / "openstack_normal2.log").write_text("same\nval-only\n")
    (root / "openstack_abnormal.log").write_text("test-only\n")
    monkeypatch.setattr(prep, "RAW", tmp_path)
    result = prep.check_openstack_duplicates()
    assert result["cross_source_duplicate_lines"] == {"openstack_normal2.log": 1}
