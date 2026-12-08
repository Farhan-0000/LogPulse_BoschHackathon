"""Unit and smoke integration tests for Phase 1 ingestion, parsers, features, scenarios, and SQLite WAL store."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest

from backend.config import Settings, get_settings
from backend.ingest.cli import run_ingest
from backend.ingest.features import (
    build_aiops_case_features,
    build_bgl_stream_features,
    build_entity_sessions_df,
    build_hadoop_stream_features,
    build_hdfs_stream_features,
    build_telemetry_windows_df,
    dataframe_to_telemetry_windows,
    events_to_dataframe,
    has_timeout_or_restart,
)
from backend.ingest.parsers import DrainTemplateMiner, LogParserAgent, extract_error_code
from backend.ingest.scenarios import generate_all_scenarios
from backend.ingest.store import LogPulseStore
from backend.schemas import (
    AnomalyFinding,
    CaseSummary,
    CorrelationResult,
    FailurePrediction,
    IncidentSnapshot,
    NormalizedLogEvent,
    RemediationAction,
    RuntimeConfigPatch,
    ShapDriver,
)


def test_settings_immutable_and_valid() -> None:
    cfg = get_settings()
    assert isinstance(cfg, Settings)
    assert cfg.logpulse_port == 8000
    assert cfg.db_path.name == "logpulse_v2.db"
    assert cfg.processed_dir.name == "v2"
    with pytest.raises(Exception):
        cfg.air_gap_mode = True  # type: ignore[misc]


def test_shared_schemas_roundtrip() -> None:
    now = datetime(2026, 12, 7, 10, 0, tzinfo=timezone.utc)
    ev = NormalizedLogEvent(
        log_id="case1-L000001",
        case_id="case1",
        timestamp=now,
        service="api-gateway",
        severity="ERROR",
        error_code="HTTP_503",
        template_id="T0001",
        template_text="upstream failed <NUM>",
        raw_message="upstream failed 503",
    )
    finding = AnomalyFinding(
        window_index=5,
        service="api-gateway",
        anomaly_score=0.87,
        channel_scores={"mad": 0.9, "iforest": 0.8},
        baseline_triggered=True,
        is_anomalous=True,
        category="ERROR_SPIKE",
        early_warning=True,
        summary="Error rate surged",
        evidence_log_ids=[ev.log_id],
        metric_evidence={"error_rate": 0.45, "cpu_mean_pct": None},
    )
    pred = FailurePrediction(
        incident_id="inc-01",
        target_service="postgres-state-db",
        affected_services=["postgres-state-db", "api-gateway"],
        failure_probability=0.91,
        risk_level="High",
        ttf_minutes=8.5,
        ttf_metric="error_rate",
        risk_pattern="db_pool_exhaustion",
        model_variant="lightgbm",
        shap_drivers=[ShapDriver(feature="error_rate", display_name="Error Rate", value=0.45, shap_impact=1.2)],
        explanation="Pool saturation rising",
    )
    rem = RemediationAction(
        action_id="act-01",
        action_type="flush_queue_or_pool",
        target_service="postgres-state-db",
        title="Flush idle DB transactions",
        command_hint="pgbouncer RELOAD",
        explanation="Clears idle locks",
        confidence=0.89,
        expected_impact="Restores latency",
        estimated_recovery_min=3,
        cited_log_ids=[ev.log_id],
        runbook_id="RB-DB-POOL-01",
        safety_status="CLAMPED_HUMAN_APPROVAL",
        safety_reason="Tier-0 stateful service requires approval",
    )
    snap = IncidentSnapshot(
        case_id="case1",
        window_index=5,
        total_windows=30,
        anomalies=[finding],
        correlation=CorrelationResult(root_cause_service="postgres-state-db"),
        prediction=pred,
        remediations=[rem],
        recent_logs=[ev],
    )
    dumped = snap.model_dump_json()
    restored = IncidentSnapshot.model_validate_json(dumped)
    assert restored.prediction is not None
    assert restored.prediction.risk_level == "High"
    assert RuntimeConfigPatch(air_gap_mode=True).air_gap_mode is True


def test_drain3_masking_and_multi_format_parsers() -> None:
    miner = DrainTemplateMiner()
    tid, tmpl = miner.mine(
        "PacketResponder 1 for block blk_-6952295868487656571 at 10.251.73.220:50010 "
        "req-5a2050e7-b381-4ae9-92d2-8b08e9f9f4c0 id=3edec1e4-9678-4a3a-a21b-a145a4ee5e61 addr=0xdeadbeef"
    )
    assert tid.startswith("T")
    for token in ("<BLK>", "<IP>", "<TRACE>", "<UUID>", "<HEX>", "<NUM>"):
        assert token in tmpl

    agent = LogParserAgent()

    # OpenStack: req-*, [instance: uuid], status>=500 -> ERROR, status>=400 -> WARN, time -> latency_ms, no fake cpu/mem
    os_500 = (
        'nova-api.log.2017-05-14_21:27:04 2017-05-14 19:39:01.445 25746 INFO '
        'nova.osapi_compute.wsgi.server [req-5a2050e7-b381-4ae9-92d2-8b08e9f9f4c0 abc def - - -] '
        '[instance: 3edec1e4-9678-4a3a-a21b-a145a4ee5e61] "GET /v2/servers HTTP/1.1" status: 503 len: 120 time: 0.250'
    )
    ev_os = agent.parse_line(os_500, case_id="os_test", line_num=0, format_hint="openstack")
    assert ev_os is not None
    assert ev_os.service == "nova-api"
    assert ev_os.severity == "ERROR"
    assert ev_os.error_code == "HTTP_503"
    assert ev_os.trace_id == "req-5a2050e7-b381-4ae9-92d2-8b08e9f9f4c0"
    assert ev_os.entity_id == "3edec1e4-9678-4a3a-a21b-a145a4ee5e61"
    assert ev_os.latency_ms == pytest.approx(250.0, rel=1e-3)
    assert ev_os.cpu_pct is None
    assert ev_os.mem_pct is None

    os_404 = os_500.replace("status: 503", "status: 404")
    ev_404 = agent.parse_line(os_404, case_id="os_test", line_num=1, format_hint="openstack")
    assert ev_404 is not None and ev_404.severity == "WARN" and ev_404.error_code == "HTTP_404"

    # HDFS: blk_* as entity_id, no fake cpu/mem
    hdfs_line = (
        "081109 203807 222 INFO dfs.DataNode$PacketResponder: "
        "PacketResponder 0 for block blk_-6952295868487656571 terminating"
    )
    ev_hdfs = agent.parse_line(hdfs_line, case_id="hdfs_test", line_num=0, format_hint="hdfs")
    assert ev_hdfs is not None
    assert ev_hdfs.service == "hdfs-datanode"
    assert ev_hdfs.entity_id == "blk_-6952295868487656571"
    assert ev_hdfs.cpu_pct is None and ev_hdfs.mem_pct is None

    # BGL: alert tag ignored, node stored as entity_id
    bgl_line = (
        "KERNDTLB 1117838570 2005.06.03 R02-M1-N0-C:J12-U11 "
        "2005-06-03-15.42.50.675872 R02-M1-N0-C:J12-U11 RAS KERNEL FATAL data TLB error interrupt"
    )
    ev_bgl = agent.parse_line(bgl_line, case_id="bgl_test", line_num=0, format_hint="bgl")
    assert ev_bgl is not None
    assert ev_bgl.severity == "FATAL"
    assert ev_bgl.entity_id == "R02-M1-N0-C:J12-U11"
    assert ev_bgl.cpu_pct is None and ev_bgl.mem_pct is None

    # gRPC / AIOpsArena error_code extraction (Caveat #1 regression check)
    assert extract_error_code("Failed to export traces, error code: StatusCode.UNIMPLEMENTED") == "GRPC_UNIMPLEMENTED"
    assert extract_error_code("Transient error StatusCode.UNAVAILABLE encountered") == "GRPC_UNAVAILABLE"
    assert extract_error_code("rpc error: code = DeadlineExceeded desc = context") == "GRPC_DEADLINEEXCEEDED"
    assert extract_error_code("stream failed: code = Unavailable retry=2") == "GRPC_UNAVAILABLE"
    assert extract_error_code("grpc call completed with code = OK") is None
    assert extract_error_code("Error parsing metadata: error=invalid value key=content-type") == "ERR_INVALID_VALUE"

    # Hadoop Log4j parser + container role mapping + multiline Java stack trace inheritance
    am_path = Path("data/raw_slices/Hadoop/application_1445062781478_0011/container_1445062781478_0011_01_000001.log")
    worker_path = Path("data/raw_slices/Hadoop/application_1445062781478_0011/container_1445062781478_0011_01_000002.log")
    hadoop_lines = [
        "2015-10-17 15:40:45,929 ERROR [main] org.apache.hadoop.mapreduce.v2.app.MRAppMaster: Task attempt failed",
        "java.io.IOException: Bad response from datanode 10.86.164.9:50010",
        "\tat org.apache.hadoop.hdfs.DFSOutputStream$DataStreamer.run(DFSOutputStream.java:898)",
        "2015-10-17 15:40:46,059 INFO [main] org.apache.hadoop.mapred.TaskAttemptListenerImpl: Progress updated",
    ]
    hadoop_events = agent.parse_lines(hadoop_lines, case_id="hadoop_test", format_hint="hadoop", source_path=am_path)
    assert len(hadoop_events) == 4
    assert hadoop_events[0].service == "mr-appmaster"
    assert hadoop_events[0].component == "container_1445062781478_0011_01_000001.log"
    assert hadoop_events[0].entity_id == "application_1445062781478_0011"
    assert hadoop_events[0].severity == "ERROR"
    assert hadoop_events[0].cpu_pct is None and hadoop_events[0].mem_pct is None and hadoop_events[0].latency_ms is None
    # Multiline Java stack trace inherits timestamp & ERROR severity from preceding ERROR
    assert hadoop_events[1].timestamp == hadoop_events[0].timestamp
    assert hadoop_events[1].severity == "ERROR"
    assert hadoop_events[1].error_code == "IOException"
    assert hadoop_events[2].timestamp == hadoop_events[0].timestamp
    assert hadoop_events[2].severity == "ERROR"
    assert hadoop_events[2].service == "mr-appmaster"
    assert hadoop_events[2].entity_id == "application_1445062781478_0011"
    assert hadoop_events[3].severity == "INFO"

    ev_worker = agent.parse_line(
        "2015-10-17 15:41:01,100 INFO [main] org.apache.hadoop.mapred.YarnChild: Executing task",
        case_id="hadoop_test",
        line_num=10,
        format_hint="hadoop",
        source_path=worker_path,
    )
    assert ev_worker is not None
    assert ev_worker.service == "mr-task-worker"
    assert ev_worker.component == "container_1445062781478_0011_01_000002.log"
    assert ev_worker.entity_id == "application_1445062781478_0011"

    # Trace-id stripping in TIMEOUT_OR_RESTART_RE (Caveat #2 regression check)
    assert has_timeout_or_restart("healthy batch complete trace_id=req-oom-00-01 latency_ms=12") is False
    assert has_timeout_or_restart("healthy batch complete trace_id=timeout-999") is False
    assert has_timeout_or_restart("kernel oom-killer invoked trace_id=req-oom-00-01") is True

    # JSONL
    jsonl_line = json.dumps(
        {
            "timestamp": "2026-12-07T10:00:05Z",
            "service": "checkoutservice",
            "level": "WARN",
            "message": "slow payment call",
            "latency_ms": 412.5,
        }
    )
    ev_json = agent.parse_line(jsonl_line, case_id="j_test", line_num=0, format_hint="jsonl")
    assert ev_json is not None
    assert ev_json.service == "checkoutservice"
    assert ev_json.latency_ms == 412.5
    assert ev_json.cpu_pct is None and ev_json.mem_pct is None


def test_dense_grid_heartbeat_silence_and_zero_fabrication() -> None:
    agent = LogParserAgent()
    t0 = datetime(2026, 12, 7, 10, 0, 10, tzinfo=timezone.utc)
    lines = [
        f"{(t0 + timedelta(minutes=0)).isoformat()} [INFO] service=svc-a healthy heartbeat",
        f"{(t0 + timedelta(minutes=4)).isoformat()} [INFO] service=svc-a recovered heartbeat",
    ] + [
        f"{(t0 + timedelta(minutes=m)).isoformat()} [INFO] service=svc-b healthy heartbeat"
        for m in range(5)
    ]
    events = agent.parse_lines(lines, case_id="gap_test", format_hint="iso")
    df = build_telemetry_windows_df(events_to_dataframe(events))
    assert len(df) == 10  # 2 services x 5 minutes

    svc_a = df[df["service"] == "svc-a"].sort_values("window_index")
    assert svc_a["heartbeat_missing"].tolist() == [False, True, True, True, False]
    assert svc_a["consecutive_silent_mins"].tolist() == [0, 1, 2, 3, 0]
    # Metrics absent from logs must stay NaN / None (never fabricated 28%/42%)
    assert svc_a["cpu_mean_pct"].isna().all()
    assert svc_a["mem_mean_pct"].isna().all()

    pyd_windows = dataframe_to_telemetry_windows(svc_a)
    assert all(w.cpu_mean_pct is None and w.mem_mean_pct is None for w in pyd_windows)


def test_zero_label_leakage_in_features_module() -> None:
    src = Path(__file__).resolve().parent.parent / "backend" / "ingest" / "features.py"
    # Verify no executable code references raw label files or BGL alert group
    non_doc = src.read_text(encoding="utf-8").split('"""')[2:]
    body = "".join(non_doc[i] for i in range(0, len(non_doc), 2))
    body_lower = body.lower()
    assert "groundtruth" not in body_lower
    assert "anomaly_labels" not in body_lower
    assert "anomaly_label" not in body_lower
    assert "abnormal_label" not in body_lower
    assert 'm.group("alert")' not in body_lower
    assert "m.group('alert')" not in body_lower


def test_aiops_single_and_complex_smoke_features_and_edges() -> None:
    cfg = get_settings()
    for split, case_id in (("single", "aiops_single_case1_test"), ("complex", "aiops_complex_case1_test")):
        case_dir = cfg.raw_slices_dir / "AIOpsArena" / split / "Case-1"
        if not case_dir.exists():
            pytest.skip(f"AIOpsArena/{split}/Case-1 not present on disk")

        windows_df, logs_df, edges_df = build_aiops_case_features(
            case_dir=case_dir, case_id=case_id, max_rows=500
        )
        assert not windows_df.empty
        assert not logs_df.empty
        assert not edges_df.empty
        assert {"source_service", "target_service", "call_count"}.issubset(edges_df.columns)
        assert not any(c.endswith("_x") or c.endswith("_y") or "cmdb_id" in c for c in windows_df.columns)
        # Dense grid check: every service has identical window count
        counts_per_svc = windows_df.groupby("service")["window_index"].nunique()
        assert counts_per_svc.nunique() == 1
        # 100% of TelemetryWindow.sample_log_ids exist in sampled_logs_df
        stored_ids = set(logs_df["log_id"].astype(str).tolist())
        for raw_ids in windows_df["sample_log_ids"].tolist():
            for lid in json.loads(raw_ids):
                assert lid in stored_ids


def test_streaming_hdfs_bgl_and_hadoop_builders(tmp_path: Path) -> None:
    # 1. HDFS streaming builder (synthetic + real smoke)
    hdfs_file = tmp_path / "hdfs_sample.log"
    hdfs_file.write_text(
        "\n".join(
            [
                "081109 203518 143 INFO dfs.DataNode$DataXceiver: Receiving block blk_-100 src: /10.0.0.1:5001 dest: /10.0.0.2:50010",
                "081109 203519 35 INFO dfs.FSNamesystem: BLOCK* NameSystem.allocateBlock: /job.jar. blk_-100",
                "081109 203725 145 WARN dfs.DataNode$PacketResponder: PacketResponder 1 for block blk_-100 terminating",
                "081109 203730 145 ERROR dfs.DataNode$DataXceiver: Exception in receiveBlock for block blk_-200 timeout",
            ]
        ),
        encoding="utf-8",
    )
    h_win, h_logs, h_sess = build_hdfs_stream_features(hdfs_file, case_id="hdfs_unit")
    # 3 dense minutes (20:35, 20:36, 20:37) x 2 services (hdfs-datanode, hdfs-namenode) = 6 rows
    assert len(h_win) == 6
    assert h_win["cpu_mean_pct"].isna().all() and h_win["mem_mean_pct"].isna().all()
    assert set(h_sess["entity_id"].tolist()) == {"blk_-100", "blk_-200"}
    stored_h_ids = set(h_logs["log_id"].astype(str).tolist())
    for raw_ids in h_win["sample_log_ids"].tolist():
        assert set(json.loads(raw_ids)).issubset(stored_h_ids)

    # 2. BGL streaming builder sparse-span guard (>7 days apart -> only 2 observed active minutes, not 15k!)
    bgl_file = tmp_path / "bgl_sparse.log"
    bgl_file.write_text(
        "\n".join(
            [
                "- 1117838570 2005.06.03 R02-M1-N0-C:J12-U11 2005-06-03-15.42.50.363779 R02-M1-N0-C:J12-U11 RAS KERNEL INFO cache corrected",
                "KERNDTLB 1119048170 2005.06.17 R02-M1-N0-C:J12-U11 2005-06-17-15.42.50.675872 R02-M1-N0-C:J12-U11 RAS KERNEL FATAL data TLB error",
            ]
        ),
        encoding="utf-8",
    )
    b_win, b_logs = build_bgl_stream_features(bgl_file, case_id="bgl_unit", max_dense_minutes=10_080)
    assert b_win["window_index"].nunique() == 2
    assert int(b_win["error_count"].sum()) == 1
    assert b_win["cpu_mean_pct"].isna().all()
    stored_b_ids = set(b_logs["log_id"].astype(str).tolist())
    for raw_ids in b_win["sample_log_ids"].tolist():
        assert set(json.loads(raw_ids)).issubset(stored_b_ids)

    # 3. Hadoop streaming builder (application_*/container_*.log, ignoring abnormal_label.txt)
    had_root = tmp_path / "Hadoop"
    app_dir = had_root / "application_1445062781478_0011"
    app_dir.mkdir(parents=True)
    (had_root / "abnormal_label.txt").write_text("application_1445062781478_0011\n", encoding="utf-8")
    (app_dir / "container_1445062781478_0011_01_000001.log").write_text(
        "\n".join(
            [
                "2015-10-17 15:37:56,547 INFO [main] org.apache.hadoop.mapreduce.v2.app.MRAppMaster: Created MRAppMaster",
                "2015-10-17 15:38:01,100 ERROR [main] org.apache.hadoop.hdfs.DFSClient: Block failure",
                "java.io.IOException: Bad response from datanode",
                "\tat org.apache.hadoop.hdfs.DFSClient.run(DFSClient.java:100)",
            ]
        ),
        encoding="utf-8",
    )
    (app_dir / "container_1445062781478_0011_01_000002.log").write_text(
        "2015-10-17 15:38:05,200 INFO [main] org.apache.hadoop.mapred.YarnChild: Task finished\n",
        encoding="utf-8",
    )
    had_win, had_logs, had_sess = build_hadoop_stream_features(had_root, case_id="hadoop_unit")
    assert set(had_win["service"].unique().tolist()) == {"mr-appmaster", "mr-task-worker"}
    assert len(had_sess) == 1 and had_sess.iloc[0]["entity_id"] == "application_1445062781478_0011"
    assert int(had_win[had_win["service"] == "mr-appmaster"]["error_count"].sum()) == 3  # ERROR + 2 stacktrace lines
    stored_had_ids = set(had_logs["log_id"].astype(str).tolist())
    for raw_ids in had_win["sample_log_ids"].tolist():
        assert set(json.loads(raw_ids)).issubset(stored_had_ids)


def test_openstack_entity_sessions_smoke() -> None:
    cfg = get_settings()
    abn_path = cfg.raw_slices_dir / "OpenStack" / "openstack_abnormal.log"
    if not abn_path.exists():
        pytest.skip("OpenStack abnormal log not present on disk")

    agent = LogParserAgent()
    events = agent.parse_file(abn_path, case_id="os_abn_smoke", format_hint="openstack", max_lines=500)
    logs_df = events_to_dataframe(events)
    sessions_df = build_entity_sessions_df(logs_df)
    assert not sessions_df.empty
    assert {"entity_id", "start_time", "end_time", "window_index", "service", "template_sequence", "duration_sec", "event_count", "sample_log_ids"}.issubset(sessions_df.columns)
    first_seq = json.loads(sessions_df.iloc[0]["template_sequence"])
    assert isinstance(first_seq, list) and len(first_seq) >= 1


def test_five_validation_scenarios() -> None:
    bundles = generate_all_scenarios()
    assert len(bundles) == 5
    by_id = {b.summary.case_id: b for b in bundles}
    assert set(by_id.keys()) == {
        "scenario_db_pool_cascade",
        "scenario_memory_leak_oom",
        "scenario_hdfs_io_storm",
        "scenario_gateway_cache_latency",
        "scenario_benign_batch_burst",
    }

    # Scenario 2 must show OOM heartbeat silence AND zero false timeout_or_restart matches on req-oom-* during warmup
    oom_win = by_id["scenario_memory_leak_oom"].windows_df
    assert oom_win[oom_win["service"] == "telemetry-ingest"]["heartbeat_missing"].any()
    assert int(oom_win[oom_win["window_index"] < 10]["timeout_or_restart_count"].sum()) == 0
    assert int(oom_win[oom_win["window_index"] >= 25]["timeout_or_restart_count"].sum()) > 0

    # Scenario 5 benign burst: ~3.5x INFO volume with 0 errors and stable latency
    benign_win = by_id["scenario_benign_batch_burst"].windows_df
    ti = benign_win[benign_win["service"] == "telemetry-ingest"]
    base_vol = ti[ti["window_index"] < 12]["log_volume"].mean()
    burst_vol = ti[(ti["window_index"] >= 12) & (ti["window_index"] <= 21)]["log_volume"].mean()
    assert burst_vol / base_vol == pytest.approx(3.5, rel=0.1)
    assert ti["error_count"].sum() == 0
    assert ti["p95_latency_ms"].max() < 45.0


def test_sqlite_wal_store_search_and_verify(tmp_path: Path) -> None:
    db_file = tmp_path / "test_wal.db"
    store = LogPulseStore(db_file)

    conn = sqlite3.connect(str(db_file))
    mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
    conn.close()
    assert str(mode).lower() == "wal"

    bundle = generate_all_scenarios()[0]
    store.replace_case_data(bundle.summary, bundle.logs_df, bundle.windows_df, bundle.edges_df)

    cases = store.list_cases()
    assert len(cases) == 1 and cases[0].case_id == bundle.summary.case_id

    sample_ids = bundle.logs_df["log_id"].head(5).tolist()
    verified = store.verify_log_ids(bundle.summary.case_id, [*sample_ids, "hallucinated-id-999"])
    assert verified == set(sample_ids)

    total, matches = store.search_logs(
        case_id=bundle.summary.case_id,
        service="postgres-state-db",
        severity="ERROR",
        q="pool",
        limit=20,
    )
    assert total > 0 and len(matches) > 0
    assert all(m.service == "postgres-state-db" and m.severity == "ERROR" for m in matches)

    edges = store.get_service_edges(bundle.summary.case_id)
    assert len(edges) == 4


def test_cli_smoke_end_to_end(tmp_path: Path) -> None:
    out_dir = tmp_path / "v2_smoke"
    db_path = tmp_path / "smoke.db"
    report = run_ingest(smoke=True, force=True, out_dir=out_dir, db_path=db_path)
    assert report["mode"] == "smoke"
    assert report["cases_in_db"] == 15
    assert report["total_elapsed_s"] < 15.0

    # Verify 100% of TelemetryWindow.sample_log_ids exist in SQLite across all 15 cases
    store = LogPulseStore(db_path)
    for case in store.list_cases():
        windows = store.get_telemetry_windows(case.case_id)
        cited: set[str] = set()
        for w in windows:
            cited.update(w.sample_log_ids)
        if cited:
            verified = store.verify_log_ids(case.case_id, cited)
            assert verified == cited, f"Missing sample_log_ids in SQLite for {case.case_id}"

    # Second run without force should hit checkpoints cleanly
    report2 = run_ingest(smoke=True, force=False, out_dir=out_dir, db_path=db_path)
    assert all(d["status"] == "skipped_cached" for d in report2["datasets"] if d["status"] != "missing_raw_source")
