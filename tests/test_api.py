"""FastAPI TestClient integration tests for Phase 4 stateless REST API."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.api.app import create_app
from backend.config import get_settings


@pytest.fixture(scope="module")
def api_client(tmp_path_factory: pytest.TempPathFactory) -> TestClient:
    cfg = get_settings()
    if not cfg.db_path.exists():
        pytest.skip("Run Phase 1 full ingest first")

    # Copy SQLite DB to a temporary directory so upload tests never mutate production DB
    tmp_dir = tmp_path_factory.mktemp("api_test_db")
    db_copy = tmp_dir / "logpulse_v2_test.db"
    shutil.copy2(cfg.db_path, db_copy)

    application = create_app(
        settings=cfg,
        db_path=db_copy,
        processed_dir=cfg.processed_dir,
        models_dir=cfg.models_dir,
    )
    with TestClient(application) as client:
        # Force air_gap_mode=True so tests never wait on external Ollama sockets
        client.patch("/api/system/config", json={"air_gap_mode": True})
        yield client


def test_health_and_config_toggle(api_client: TestClient) -> None:
    res = api_client.get("/api/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["orchestrator"] == "langgraph"
    assert body["sha256_verified"] is True
    assert body["cases_loaded"] == 15
    assert body["air_gap_mode"] is True
    assert body["ollama_reachable"] is False

    # PATCH runtime config and inspect telemetry
    p_res = api_client.patch(
        "/api/system/config",
        json={"air_gap_mode": True, "ollama_model": "qwen2.5:3b", "safety_confidence_clamp": 0.78},
    )
    assert p_res.status_code == 200
    tel = p_res.json()
    assert tel["air_gap_mode"] is True
    assert tel["ollama_model"] == "qwen2.5:3b"
    assert tel["process_rss_mb"] > 0.0

    t_res = api_client.get("/api/system/telemetry")
    assert t_res.status_code == 200
    assert t_res.json()["cases_loaded"] == 15


def test_cases_list_ordering_and_validation(api_client: TestClient) -> None:
    all_res = api_client.get("/api/cases?kind=all")
    assert all_res.status_code == 200
    cases = all_res.json()
    assert len(cases) == 15
    # Scenarios come first in canonical order
    assert cases[0]["kind"] == "scenario"
    assert cases[0]["case_id"] == "scenario_db_pool_cascade"

    sc_res = api_client.get("/api/cases?kind=scenario")
    assert sc_res.status_code == 200
    assert len(sc_res.json()) == 5

    real_res = api_client.get("/api/cases?kind=real")
    assert real_res.status_code == 200
    real_ids = [c["case_id"] for c in real_res.json()]
    assert real_ids == [
        "aiops_complex_case1",
        "aiops_complex_case2",
        "aiops_single_case1",
        "aiops_single_case2",
        "openstack_abnormal",
        "openstack_normal1",
        "openstack_normal2",
        "hdfs_v1",
        "hadoop_jobs",
        "bgl_full",
    ]

    bad_kind = api_client.get("/api/cases?kind=invalid")
    assert bad_kind.status_code == 400
    assert bad_kind.json()["code"] == "INVALID_KIND_FILTER"


def test_snapshot_scrubbing_scenario_and_real_datasets(api_client: TestClient) -> None:
    # Scenario nominal window -> heavy Agent 3 & Agent 4 skipped
    nom = api_client.get("/api/cases/scenario_db_pool_cascade/snapshot?window=2")
    assert nom.status_code == 200
    nom_body = nom.json()
    trace_nom = {s["agent_name"]: s["status"] for s in nom_body["agent_trace"]}
    assert trace_nom["Agent 3: CorrelationAgent"] == "skipped"
    assert nom_body["prediction"]["risk_level"] == "Low"

    # Scenario incident window -> full 6-node execution + Tier-0 safety clamp
    inc = api_client.get("/api/cases/scenario_db_pool_cascade/snapshot?window=24")
    assert inc.status_code == 200
    inc_body = inc.json()
    assert inc_body["correlation"]["root_cause_service"] == "postgres-state-db"
    assert inc_body["prediction"]["risk_level"] == "High"
    assert len(inc_body["prediction"]["shap_drivers"]) == 5
    assert inc_body["remediations"][0]["safety_status"] == "CLAMPED_HUMAN_APPROVAL"

    # Real AIOpsArena Single Case-2 (via legacy alias `aiops_case2`) + Complex Case-1
    real_c2 = api_client.get("/api/cases/aiops_case2/snapshot?window=172")
    assert real_c2.status_code == 200
    assert real_c2.json()["case_id"] == "aiops_single_case2"
    assert len(real_c2.json()["windows"]) == 9

    real_cx1 = api_client.get("/api/cases/aiops_complex_case1/snapshot?window=1613")
    assert real_cx1.status_code == 200
    assert real_cx1.json()["case_id"] == "aiops_complex_case1"
    assert len(real_cx1.json()["windows"]) == 9

    # Real BGL, HDFS_v1, Hadoop, and OpenStack snapshots
    real_bgl = api_client.get("/api/cases/bgl_full/snapshot?window=22523")
    assert real_bgl.status_code == 200
    assert real_bgl.json()["case_id"] == "bgl_full"
    assert len(real_bgl.json()["windows"]) == 10

    real_hdfs = api_client.get("/api/cases/hdfs_v1/snapshot?window=2187")
    assert real_hdfs.status_code == 200
    assert real_hdfs.json()["case_id"] == "hdfs_v1"

    real_had = api_client.get("/api/cases/hadoop_jobs/snapshot?window=2900")
    assert real_had.status_code == 200
    assert real_had.json()["case_id"] == "hadoop_jobs"

    real_os = api_client.get("/api/cases/openstack_abnormal/snapshot?window=88")
    assert real_os.status_code == 200
    assert real_os.json()["case_id"] == "openstack_abnormal"

    # Sanitization and 404 envelope
    bad_id = api_client.get("/api/cases/bad$id!/snapshot?window=0")
    assert bad_id.status_code == 400
    assert bad_id.json()["code"] == "INVALID_CASE_ID"

    not_found = api_client.get("/api/cases/does_not_exist_99/snapshot?window=0")
    assert not_found.status_code == 404
    assert not_found.json()["code"] == "CASE_NOT_FOUND"


def test_timeseries_past_only_baseline_and_missing_metrics(api_client: TestClient) -> None:
    res = api_client.get(
        "/api/cases/scenario_memory_leak_oom/timeseries?service=telemetry-ingest&metric=mem_mean_pct&limit=500"
    )
    assert res.status_code == 200
    body = res.json()
    assert body["case_id"] == "scenario_memory_leak_oom"
    assert body["metric"] == "mem_mean_pct"
    assert "mem_mean_pct" in body["available_metrics"]
    assert len(body["points"]) == 30
    # First 3 points must have baseline=None (min_periods=3 after shift(1))
    assert body["points"][0]["baseline"] is None
    assert body["points"][1]["baseline"] is None
    assert body["points"][2]["baseline"] is None
    assert body["points"][5]["baseline"] is not None
    # OOM silence windows w=26..27 must show heartbeat_missing=True
    by_w = {p["window_index"]: p for p in body["points"]}
    assert by_w[26]["heartbeat_missing"] is True

    # OpenStack has no CPU/RAM -> honestly omitted from available_metrics
    os_res = api_client.get("/api/cases/openstack_abnormal/timeseries?limit=200")
    assert os_res.status_code == 200
    assert "cpu_mean_pct" not in os_res.json()["available_metrics"]
    assert "mem_mean_pct" not in os_res.json()["available_metrics"]


def test_logs_search_and_exact_citation_lookup(api_client: TestClient) -> None:
    res = api_client.get(
        "/api/cases/scenario_db_pool_cascade/logs?service=postgres-state-db&severity=ERROR&q=pool&limit=10"
    )
    assert res.status_code == 200
    body = res.json()
    assert body["total"] > 0
    assert len(body["items"]) > 0
    assert len(body["top_templates"]) > 0
    assert all(item["service"] == "postgres-state-db" and item["severity"] == "ERROR" for item in body["items"])

    # Exact citation chip lookup via comma-separated log_ids
    ids = [item["log_id"] for item in body["items"][:2]]
    exact = api_client.get(f"/api/cases/scenario_db_pool_cascade/logs?log_ids={','.join(ids)}")
    assert exact.status_code == 200
    exact_body = exact.json()
    assert exact_body["total"] == len(ids)
    assert {item["log_id"] for item in exact_body["items"]} == set(ids)


def test_custom_upload_json_multipart_and_size_limit(api_client: TestClient) -> None:
    sample_logs = "\n".join(
        [
            "2026-12-07T12:00:05Z [INFO] service=custom-api latency_ms=20.0 cpu_pct=25.0 mem_pct=40.0 request ok",
            "2026-12-07T12:01:05Z [INFO] service=custom-api latency_ms=22.0 cpu_pct=27.0 mem_pct=41.0 request ok",
            "2026-12-07T12:02:05Z [ERROR] service=custom-api latency_ms=950.0 cpu_pct=88.0 mem_pct=86.0 connection timeout HTTP_503",
        ]
    )

    # 1. JSON upload
    r_json = api_client.post(
        "/api/cases/upload",
        json={"title": "Custom JSON Upload", "raw_text": sample_logs},
    )
    assert r_json.status_code == 201
    up = r_json.json()
    assert up["case_id"].startswith("upload_")
    assert up["kind"] == "upload"
    assert up["total_windows"] == 3

    # Query uploaded case snapshot & logs immediately
    snap = api_client.get(f"/api/cases/{up['case_id']}/snapshot?window=2")
    assert snap.status_code == 200
    logs_res = api_client.get(f"/api/cases/{up['case_id']}/logs")
    assert logs_res.status_code == 200 and logs_res.json()["total"] == 3

    # 2. Multipart file upload
    r_file = api_client.post(
        "/api/cases/upload",
        files={"file": ("demo_trace.log", sample_logs.encode("utf-8"), "text/plain")},
        data={"title": "Multipart Demo"},
    )
    assert r_file.status_code == 201
    assert r_file.json()["case_id"].startswith("upload_")

    # 3. Exceed 5 MB size limit -> 413
    too_big = "2026-12-07T12:00:00Z [INFO] service=big " + ("x" * (5 * 1024 * 1024 + 128))
    r_big = api_client.post("/api/cases/upload", json={"title": "Too Big", "raw_text": too_big})
    assert r_big.status_code == 413
    assert r_big.json()["code"] == "UPLOAD_TOO_LARGE"


def test_advisor_query_and_evaluation_endpoint(api_client: TestClient) -> None:
    adv = api_client.post(
        "/api/cases/scenario_db_pool_cascade/advisor/query",
        json={"question": "What is the root cause and show recent timeouts?", "window_index": 24},
    )
    assert adv.status_code == 200
    adv_body = adv.json()
    assert adv_body["source_tier"] == "deterministic_offline"
    assert adv_body["question"] == "What is the root cause and show recent timeouts?"
    assert "postgres-state-db" in adv_body["answer"]
    assert "Queried SQLite logs" in adv_body["tools_used"]
    assert len(adv_body["cited_log_ids"]) > 0
    assert len(adv_body["matched_runbooks"]) > 0

    # Evaluation report read-only with all 8 real holdouts
    ev = api_client.get("/api/evaluation")
    assert ev.status_code == 200
    ev_body = ev.json()
    real_bench = ev_body["ablation_summary"]["real_held_out_benchmarks"]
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
        assert key in real_bench
    assert "scenario_controlled_ablation" in ev_body["ablation_summary"]


def test_evaluation_returns_404_when_missing(tmp_path: Path) -> None:
    cfg = get_settings()
    empty_dir = tmp_path / "empty_processed"
    empty_dir.mkdir()
    app_missing = create_app(
        settings=cfg,
        db_path=tmp_path / "empty.db",
        processed_dir=empty_dir,
        models_dir=tmp_path / "empty_models",
    )
    with TestClient(app_missing) as client:
        res = client.get("/api/evaluation")
        assert res.status_code == 404
        assert res.json()["code"] == "EVAL_REPORT_NOT_FOUND"
        assert "backend.ml.evaluate" in str(res.json()["detail"])


def test_agents_crew_spec_and_advisor_metadata(api_client: TestClient) -> None:
    res = api_client.get("/api/agents")
    assert res.status_code == 200
    body = res.json()
    assert body["crew_name"] == "LogPulse Predictive Incident Intelligence Crew"
    assert "CrewAI-style" in body["agent_style"]
    assert len(body["agents"]) == 6
    assert len(body["validation_layers"]) == 4
    assert "ollama_model" in body["llm_runtime"]
    for agent in body["agents"]:
        assert agent["role"]
        assert agent["goal"]
        assert agent["backstory"]
        assert agent["system_prompt"]
        assert len(agent["tools"]) >= 4
        assert len(agent["evidence_contract"]) >= 2
        assert len(agent["validation_protocol"]) >= 2

    # Verify enriched trace fields in snapshot and role/validation metadata in advisor response
    snap = api_client.get("/api/cases/scenario_db_pool_cascade/snapshot?window=24").json()
    assert len(snap["agent_trace"]) == 6
    assert all(step["role"] and step["llm_used"] and len(step["validation_checks"]) >= 1 for step in snap["agent_trace"])

    adv = api_client.post(
        "/api/cases/scenario_db_pool_cascade/advisor/query",
        json={"question": "Which fix is safest and why?", "window_index": 24},
    ).json()
    assert adv["agent_role"] == "Principal Incident Remediation & Natural-Language SRE Advisor"
    assert adv["system_prompt_id"] == "advisor_agent_v2"
    assert adv["llm_model"] == "deterministic_offline_synthesizer"
    assert "0 future-window leakage" in adv["validation_summary"]

