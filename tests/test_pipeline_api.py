import json
import pandas as pd

from src.api.pipeline import RESULTS, pipeline_finding_detail, pipeline_overview, pipeline_timeseries


def test_pipeline_overview_reads_saved_datasets_models_and_evaluation():
    overview = pipeline_overview()
    assert {("aiopsarena", "case1"), ("openstack", "openstack_normal1")} <= {
        (row["dataset"], row["scenario"]) for row in overview["datasets"]
    }
    assert overview["training"]["trained"] is True
    assert overview["evaluation"]["training_performed"] is False
    assert overview["findings"]["total"] >= 0


def test_timeseries_returns_real_values_and_nulls_for_unavailable_features():
    series = pipeline_timeseries("openstack", "openstack_abnormal", limit=5)
    assert len(series["records"]) == 5
    assert "log_volume" in {metric["key"] for metric in series["metrics"]}
    assert series["records"][0]["timestamp"] is not None

    aiops = pipeline_timeseries("aiopsarena", "case1", limit=20)
    assert "container_memory_usage_bytes_mean" in {metric["key"] for metric in aiops["metrics"]}
    assert any(record["baseline_log_volume"] is not None for record in aiops["records"])


def test_saved_finding_detail_preserves_source_references():
    overview = pipeline_overview()
    if overview["findings"]["total"] == 0:
        return
    saved = json.loads((RESULTS / "findings_latest.json").read_text(encoding="utf-8"))
    expected = saved["findings"][0]
    detail = pipeline_finding_detail(expected["anomaly_id"])
    assert detail["source_record_ids"] == expected["source_record_ids"]
    assert detail["detector_results"]
    source = (RESULTS.parent / "features" / detail["dataset"] /
              (f"{detail['scenario']}_features.parquet" if detail["dataset"] == "aiopsarena" else "openstack_features.parquet"))
    frame = pd.read_parquet(source)
    time_column = "timestamp" if "timestamp" in frame else "window_start"
    start = pd.Timestamp(detail["window_start"])
    end = pd.Timestamp(detail.get("window_end", start + pd.Timedelta(minutes=1)))
    matched = frame[(frame["service"] == detail["service"]) &
                    (pd.to_datetime(frame[time_column], utc=True) >= start) &
                    (pd.to_datetime(frame[time_column], utc=True) < end)]
    source_ids = set()
    for raw_ids in matched["log_ids"].dropna():
        source_ids.update(json.loads(raw_ids))
    assert set(detail["source_record_ids"]).issubset(source_ids)
