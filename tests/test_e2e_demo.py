"""End-to-end demo walkthrough integration test verifying the full LogPulse v2 stack.

Covers:
- Compiled Material UI v6 SPA served at `/` without shadowing `/api/*`
- All 5 official prompt scenarios (including Benign Burst suppression & Tier-0 SafetyValidator clamp)
- Real held-out datasets (`aiops_case1`, `aiops_case2`, `openstack_abnormal`)
- Log Explorer exact citation lookup (`log_ids=...`)
- Offline Air-Gap AI Advisor Q&A with verified `cited_log_ids` and `tools_used`
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from backend.api.app import create_app
from backend.config import get_settings


@pytest.fixture(scope="module")
def e2e_client() -> TestClient:
    cfg = get_settings()
    if not cfg.db_path.exists():
        pytest.skip("Run Phase 1 full ingest first")
    application = create_app(settings=cfg)
    with TestClient(application) as client:
        client.patch("/api/system/config", json={"air_gap_mode": True})
        yield client


def test_spa_root_and_api_health(e2e_client: TestClient) -> None:
    root = e2e_client.get("/")
    assert root.status_code == 200
    assert "text/html" in root.headers.get("content-type", "")
    assert "LogPulse" in root.text

    health = e2e_client.get("/api/health")
    assert health.status_code == 200
    body = health.json()
    assert body["status"] == "ok"
    assert body["orchestrator"] == "langgraph"
    assert body["sha256_verified"] is True
    assert body["cases_loaded"] == 15


def test_all_five_validation_scenarios_walkthrough(e2e_client: TestClient) -> None:
    expected_faults = [
        ("scenario_db_pool_cascade", 24, "postgres-state-db", "CLAMPED_HUMAN_APPROVAL"),
        ("scenario_memory_leak_oom", 25, "telemetry-ingest", None),
        ("scenario_hdfs_io_storm", 22, "hdfs-datanode", None),
        ("scenario_gateway_cache_latency", 23, "redis-session-cache", "CLAMPED_HUMAN_APPROVAL"),
    ]

    for case_id, win, expected_root, expected_safety in expected_faults:
        res = e2e_client.get(f"/api/cases/{case_id}/snapshot?window={win}")
        assert res.status_code == 200, f"Failed on {case_id}"
        snap = res.json()
        assert snap["correlation"]["root_cause_service"] == expected_root
        assert snap["prediction"]["risk_level"] in {"Medium", "High"}
        assert len(snap["prediction"]["shap_drivers"]) == 5
        assert len(snap["remediations"]) >= 1
        if expected_safety:
            assert snap["remediations"][0]["safety_status"] == expected_safety

    # Scenario 5: Benign Scheduled Batch Burst -> suppressed, Low risk, RB-BENIGN inspect_only APPROVED
    benign = e2e_client.get("/api/cases/benign_batch_burst/snapshot?window=16")
    assert benign.status_code == 200
    b_snap = benign.json()
    assert b_snap["prediction"]["risk_level"] == "Low"
    assert any(a["category"] == "BENIGN_SPIKE_SUPPRESSED" for a in b_snap["anomalies"])
    assert b_snap["remediations"][0]["action_type"] == "inspect_only"
    assert b_snap["remediations"][0]["safety_status"] == "APPROVED"


def test_real_datasets_snapshots_and_aliases(e2e_client: TestClient) -> None:
    c1 = e2e_client.get("/api/cases/aiopsarena_case1/snapshot?window=543")
    assert c1.status_code == 200
    assert c1.json()["case_id"] == "aiops_single_case1"
    assert len(c1.json()["windows"]) == 9

    c2 = e2e_client.get("/api/cases/aiops_case2/snapshot?window=172")
    assert c2.status_code == 200
    assert c2.json()["case_id"] == "aiops_single_case2"
    assert c2.json()["correlation"]["root_cause_service"] == "currencyservice"

    cx1 = e2e_client.get("/api/cases/aiops_complex_case1/snapshot?window=1613")
    assert cx1.status_code == 200
    assert cx1.json()["case_id"] == "aiops_complex_case1"
    assert cx1.json()["correlation"]["root_cause_service"] == "frontend"

    bgl = e2e_client.get("/api/cases/bgl_full/snapshot?window=22523")
    assert bgl.status_code == 200
    assert bgl.json()["case_id"] == "bgl_full"
    assert bgl.json()["prediction"]["risk_level"] in {"Medium", "High"}

    hdfs = e2e_client.get("/api/cases/hdfs_v1/snapshot?window=2187")
    assert hdfs.status_code == 200
    assert hdfs.json()["case_id"] == "hdfs_v1"

    had = e2e_client.get("/api/cases/hadoop_jobs/snapshot?window=2900")
    assert had.status_code == 200
    assert had.json()["case_id"] == "hadoop_jobs"
    assert had.json()["prediction"]["risk_level"] in {"Medium", "High"}

    os_abn = e2e_client.get("/api/cases/openstack_abnormal/snapshot?window=88")
    assert os_abn.status_code == 200
    assert os_abn.json()["case_id"] == "openstack_abnormal"


def test_citation_click_through_and_offline_advisor(e2e_client: TestClient) -> None:
    snap = e2e_client.get("/api/cases/cascading_db_pool/snapshot?window=24").json()
    cited_ids = snap["remediations"][0]["cited_log_ids"]
    assert len(cited_ids) > 0

    # Simulate clicking "Inspect Cited Logs" -> exact SQLite log lookup
    logs_res = e2e_client.get(
        f"/api/cases/cascading_db_pool/logs?log_ids={','.join(cited_ids)}"
    )
    assert logs_res.status_code == 200
    logs_body = logs_res.json()
    assert logs_body["total"] == len(cited_ids)
    assert {item["log_id"] for item in logs_body["items"]} == set(cited_ids)

    # Offline AI Advisor query with AIR_GAP_MODE=true
    adv = e2e_client.post(
        "/api/cases/cascading_db_pool/advisor/query",
        json={"question": "What is the root cause and which fix is safest?", "window_index": 24},
    )
    assert adv.status_code == 200
    adv_body = adv.json()
    assert adv_body["source_tier"] == "deterministic_offline"
    assert "postgres-state-db" in adv_body["answer"]
    assert len(adv_body["tools_used"]) == 4
    assert len(adv_body["cited_log_ids"]) > 0
