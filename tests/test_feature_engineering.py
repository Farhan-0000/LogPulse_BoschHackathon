import json
from pathlib import Path

import pandas as pd

from scripts import build_feature_windows as fe


def test_aiops_features_keep_sources_and_missingness_separate(tmp_path, monkeypatch):
    monkeypatch.setattr(fe, "OUT", tmp_path / "processed")
    case = tmp_path / "raw" / "Case-1"
    (case / "log").mkdir(parents=True)
    (case / "trace").mkdir()
    (case / "metric" / "container").mkdir(parents=True)
    pd.DataFrame([
        {"log_id": "a", "date": "2024-01-01T00:00:01Z", "cmdb_id": "checkout-0", "message": "request accepted"},
        {"log_id": "b", "date": "2024-01-01T00:00:20Z", "cmdb_id": "checkout-0", "message": "request timeout"},
    ]).to_csv(case / "log" / "log.csv", index=False)
    pd.DataFrame([{"timestamp": 1704067200, "cmdb_id": "checkout-0", "kpi_name": "container_memory_usage_bytes", "value": 100}]).to_csv(
        case / "metric" / "container" / "kpi_container_memory_usage_bytes.csv", index=False)
    pd.DataFrame([{"timestamp": 1704067200000000, "cmdb_id": "checkout-0", "span_id": "s1", "trace_id": "t1", "duration": 1200, "type": "request", "status_code": 0}]).to_csv(
        case / "trace" / "trace.csv", index=False)

    counts = fe.build_aiops_case(case)
    combined = pd.read_parquet(tmp_path / "processed" / "aiopsarena" / "case1_features.parquet")
    assert counts["logs"] == counts["metrics"] == counts["traces"] == 1
    assert combined.loc[0, "error_count"] == 1
    assert combined.loc[0, "trace_count"] == 1
    assert "container_cpu_usage_seconds_total_mean" not in combined.columns
    assert "trace_id" not in combined.columns  # IDs are retained in the trace source table.
    traces = pd.read_parquet(tmp_path / "processed" / "aiopsarena" / "case1" / "traces.parquet")
    assert json.loads(traces.loc[0, "trace_ids"]) == ["t1"]


def test_openstack_window_counts_and_feature_dictionary(tmp_path, monkeypatch):
    monkeypatch.setattr(fe, "OUT", tmp_path / "processed")
    raw = tmp_path / "raw" / "OpenStack"
    raw.mkdir(parents=True)
    (raw / "openstack_normal1.log").write_text(
        'nova-api.log.1.2017-05-16_13:53:08 2017-05-16 00:00:00.008 25746 INFO nova.osapi_compute.wsgi.server [req-12345678-aaaa-bbbb-cccc-123456789012 113d3a99c3da401fbd62cc2caa5b96d2 54fadb412c4e40cdbaed9335e4c35a9e - - -] 10.0.0.1 "GET /v2/a HTTP/1.1" status: 500 len: 10 time: 0.250\n',
        encoding="utf-8")
    monkeypatch.setattr(fe, "RAW", tmp_path / "raw")
    assert fe.build_openstack() == 1
    out = pd.read_parquet(tmp_path / "processed" / "openstack" / "openstack_features.parquet")
    assert out.loc[0, "http_5xx_count"] == 1
    assert out.loc[0, "error_count"] == 1
    assert out.loc[0, "latency_p95_ms"] == 250
