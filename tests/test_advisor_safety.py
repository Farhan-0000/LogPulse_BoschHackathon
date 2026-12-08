"""Unit and integration tests for Phase 3: AdvisorAgent, SafetyValidator, LangGraph Orchestrator, Telemetry."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx
import pytest

from backend.agents.advisor import AdvisorAgent, HybridRunbookIndex
from backend.agents.graph import LogPulseOrchestrator
from backend.agents.safety import SafetyValidator
from backend.config import get_settings
from backend.ingest.scenarios import build_scenario_1_db_pool_cascade
from backend.ingest.store import LogPulseStore
from backend.schemas import AdvisorQueryRequest, RemediationAction


def test_hybrid_runbook_index_rrf_matching() -> None:
    cfg = get_settings()
    index = HybridRunbookIndex(cfg.runbooks_v2_path)
    assert len(index.runbooks) == 12
    rb_ids = {r["runbook_id"] for r in index.runbooks}
    assert {"RB-HADOOP-MR-11", "RB-BGL-HW-12"}.issubset(rb_ids)

    db_hits = index.search("postgres-state-db SQLSTATE connection pool exhausted deadlock", top_k=2)
    assert db_hits[0][0]["runbook_id"] == "RB-DB-POOL-01"

    pod_hits = index.search("heartbeat_missing consecutive_silent_mins pod-failure currencyservice", top_k=2)
    assert pod_hits[0][0]["runbook_id"] == "RB-POD-SILENCE-06"

    vm_hits = index.search("nova-compute VM stall entity_sequence_anomaly libvirt", top_k=2)
    assert vm_hits[0][0]["runbook_id"] == "RB-VM-STALL-08"

    benign_hits = index.search("benign_spike_suppressed scheduled batch healthy traffic", top_k=2)
    assert benign_hits[0][0]["runbook_id"] == "RB-BENIGN-10"


def test_safety_validator_blocks_clamps_cooldown_and_strips_hallucinations(tmp_path: Path) -> None:
    bundle = build_scenario_1_db_pool_cascade()
    store = LogPulseStore(tmp_path / "safety_test.db")
    store.replace_case_data(bundle.summary, bundle.logs_df, bundle.windows_df, bundle.edges_df)

    real_id = str(bundle.logs_df["log_id"].iloc[0])
    fallback_id = str(bundle.logs_df["log_id"].iloc[1])
    validator = SafetyValidator(store=store)

    actions = [
        # 1. Destructive command -> BLOCKED
        RemediationAction(
            action_id="a1",
            action_type="flush_queue_or_pool",
            target_service="api-gateway",
            title="Wipe database",
            command_hint="rm -rf /var/lib/postgresql && DROP DATABASE prod",
            explanation="unsafe",
            confidence=0.95,
            expected_impact="destructive",
            estimated_recovery_min=1,
            cited_log_ids=[real_id, "hallucinated-fake-id-1"],
        ),
        # 2. Disallowed action_type -> BLOCKED
        RemediationAction(
            action_id="a2",
            action_type="delete_namespace",
            target_service="api-gateway",
            title="Delete namespace",
            command_hint="kubectl delete ns prod",
            explanation="unlisted",
            confidence=0.95,
            expected_impact="bad",
            estimated_recovery_min=1,
            cited_log_ids=["hallucinated-only-id"],
        ),
        # 3. Tier-0 stateful service mutation -> CLAMPED_HUMAN_APPROVAL
        RemediationAction(
            action_id="a3",
            action_type="flush_queue_or_pool",
            target_service="postgres-state-db",
            title="Reload pgbouncer pool",
            command_hint="pgbouncer RELOAD pool_size=120",
            explanation="clear idle locks",
            confidence=0.90,
            expected_impact="restores db",
            estimated_recovery_min=3,
            cited_log_ids=[real_id, "hallucinated-fake-id-2"],
        ),
        # 4. Low confidence (<0.75) on stateless service -> CLAMPED_HUMAN_APPROVAL
        RemediationAction(
            action_id="a4",
            action_type="scale_replicas",
            target_service="api-gateway",
            title="Scale gateway",
            command_hint="scale-deployment --replicas=+2",
            explanation="low conf",
            confidence=0.62,
            expected_impact="more capacity",
            estimated_recovery_min=2,
            cited_log_ids=[real_id],
        ),
        # 5. Clean high-confidence stateless action -> APPROVED
        RemediationAction(
            action_id="a5",
            action_type="graceful_restart",
            target_service="telemetry-ingest",
            title="Drain & restart telemetry-ingest",
            command_hint="drain-worker --grace-period=45s && systemctl reload telemetry-ingest",
            explanation="reclaim RSS",
            confidence=0.88,
            expected_impact="prevents OOM",
            estimated_recovery_min=4,
            cited_log_ids=[real_id],
        ),
    ]

    validated, stats = validator.validate(
        case_id=bundle.summary.case_id,
        window_index=15,
        actions=actions,
        fallback_log_ids=[fallback_id],
        confidence_clamp=0.75,
        restart_cooldown_minutes=10,
    )
    by_id = {a.action_id: a for a in validated}

    assert by_id["a1"].safety_status == "BLOCKED"
    assert by_id["a1"].cited_log_ids == [real_id]  # stripped hallucinated ID
    assert by_id["a2"].safety_status == "BLOCKED"
    assert by_id["a2"].cited_log_ids == [fallback_id]  # replaced empty citations with verified fallback
    assert by_id["a3"].safety_status == "CLAMPED_HUMAN_APPROVAL"
    assert "Tier-0" in by_id["a3"].safety_reason
    assert by_id["a3"].cited_log_ids == [real_id]
    assert by_id["a4"].safety_status == "CLAMPED_HUMAN_APPROVAL"
    assert "confidence" in by_id["a4"].safety_reason
    assert by_id["a5"].safety_status == "APPROVED"
    assert stats["blocked"] == 2 and stats["clamped"] == 2 and stats["approved"] == 1
    assert stats["stripped_citations"] == 3

    # Cooldown check: second graceful_restart on same (case_id, telemetry-ingest) within 10m -> CLAMPED
    val_cd, _ = validator.validate(
        case_id=bundle.summary.case_id,
        window_index=20,  # 5m < 10m cooldown
        actions=[actions[4]],
        fallback_log_ids=[fallback_id],
        restart_cooldown_minutes=10,
    )
    assert val_cd[0].safety_status == "CLAMPED_HUMAN_APPROVAL"
    assert "cooldown" in val_cd[0].safety_reason

    # Zero cross-case cooldown leakage: different case_id at same w=20 -> APPROVED
    val_other_case, _ = validator.validate(
        case_id="other_case_xyz",
        window_index=20,
        actions=[actions[4]],
        fallback_log_ids=[],
        restart_cooldown_minutes=10,
    )
    assert val_other_case[0].safety_status == "APPROVED"


def test_langgraph_conditional_routing_and_stateless_execution() -> None:
    cfg = get_settings()
    if not cfg.db_path.exists():
        pytest.skip("Run Phase 1 full ingest first")

    orch = LogPulseOrchestrator(settings=cfg)
    assert orch._compiled_graph is not None

    # 1. Nominal window: heavy Agent 3 & Agent 4 must be skipped
    snap_nom = orch.run_window("scenario_db_pool_cascade", window_index=2, air_gap_mode=True)
    trace_nom = {step.agent_name: step.status for step in snap_nom.agent_trace}
    assert trace_nom["Agent 1: ParserAgent"] == "ok"
    assert trace_nom["Agent 2: AnomalyAgent"] == "ok"
    assert trace_nom["Agent 3: CorrelationAgent"] == "skipped"
    assert trace_nom["Agent 4: PredictorAgent"] == "skipped"
    assert trace_nom["Guardrail: SafetyValidator"] == "ok"
    assert snap_nom.prediction is not None and snap_nom.prediction.risk_level == "Low"
    assert snap_nom.remediations == []

    # 2. Benign batch burst window: RCA/Predictor skipped, RB-BENIGN inspect_only APPROVED
    snap_benign = orch.run_window("scenario_benign_batch_burst", window_index=16, air_gap_mode=True)
    trace_benign = {step.agent_name: step.status for step in snap_benign.agent_trace}
    assert trace_benign["Agent 3: CorrelationAgent"] == "skipped"
    assert trace_benign["Agent 4: PredictorAgent"] == "skipped"
    assert any(a.category == "BENIGN_SPIKE_SUPPRESSED" for a in snap_benign.anomalies)
    assert len(snap_benign.remediations) == 1
    assert snap_benign.remediations[0].action_type == "inspect_only"
    assert snap_benign.remediations[0].safety_status == "APPROVED"

    # 3. Incident window: ALL 6 nodes execute end-to-end
    snap_inc = orch.run_window("scenario_db_pool_cascade", window_index=24, air_gap_mode=True)
    trace_inc = {step.agent_name: step.status for step in snap_inc.agent_trace}
    assert len(snap_inc.agent_trace) == 6
    assert all(st in {"ok", "fallback"} for st in trace_inc.values())
    assert snap_inc.correlation.root_cause_service == "postgres-state-db"
    assert snap_inc.prediction is not None and snap_inc.prediction.risk_level == "High"
    assert len(snap_inc.prediction.shap_drivers) == 5
    assert len(snap_inc.remediations) >= 1
    # Tier-0 postgres-state-db mutation must be clamped to CLAMPED_HUMAN_APPROVAL
    assert snap_inc.remediations[0].safety_status == "CLAMPED_HUMAN_APPROVAL"
    # 100% SQLite citation verification
    cited = snap_inc.remediations[0].cited_log_ids
    assert len(cited) > 0
    assert orch.store.verify_log_ids("scenario_db_pool_cascade", cited) == set(cited)

    # 4. Stateless check across cases + telemetry verification
    snap_oom = orch.run_window("scenario_memory_leak_oom", window_index=25, air_gap_mode=True)
    assert snap_oom.case_id == "scenario_memory_leak_oom"
    assert snap_oom.correlation.root_cause_service == "telemetry-ingest"

    tel = orch.telemetry.snapshot(cases_loaded=len(orch.list_cases()), air_gap_mode=True)
    assert tel.p50_latency_ms >= 0.0
    assert tel.p95_latency_ms >= tel.p50_latency_ms
    assert tel.process_rss_mb > 0.0
    assert tel.safety_clamps_total >= 1
    assert tel.ollama_available is False
    assert "Agent 2: AnomalyAgent" in tel.agent_latencies_ms


def test_advisor_agent_mocked_ollama_and_offline_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = get_settings()
    if not cfg.db_path.exists():
        pytest.skip("Run Phase 1 full ingest first")

    orch = LogPulseOrchestrator(settings=cfg)
    req = AdvisorQueryRequest(
        case_id="scenario_db_pool_cascade",
        window_index=24,
        question="What is the root cause and show recent timeouts?",
    )

    # 1. Air-Gap Mode -> Offline Synthesizer with all 4 read-only tools & verified log IDs
    res_offline = orch.answer_advisor_query(req, air_gap_mode=True)
    assert res_offline.advisor_source == "offline_synthesizer"
    assert "postgres-state-db" in res_offline.answer
    assert set(res_offline.tools_used) == {
        "Queried SQLite logs",
        "Checked Causal Graph",
        "Inspected TreeSHAP Drivers",
        "Searched Runbook Index",
    }
    assert len(res_offline.cited_log_ids) > 0
    assert orch.store.verify_log_ids(req.case_id, res_offline.cited_log_ids) == set(res_offline.cited_log_ids)

    # 2. Mocked Local Ollama HTTP 200 success
    class _MockResponse:
        status_code = 200

        def json(self) -> dict[str, Any]:
            return {
                "message": {
                    "role": "assistant",
                    "content": "- **Root Cause:** `postgres-state-db` connection pool exhaustion cascading to `nova-compute` and `api-gateway`.",
                }
            }

    monkeypatch.setattr(httpx, "post", lambda *args, **kwargs: _MockResponse())
    res_ollama = orch.answer_advisor_query(req, air_gap_mode=False, ollama_model="qwen2.5:3b")
    assert res_ollama.advisor_source == "ollama:qwen2.5:3b"
    assert "postgres-state-db" in res_ollama.answer
    assert "Queried SQLite logs" in res_ollama.tools_used
    assert len(res_ollama.cited_log_ids) > 0

    # 3. Mocked Ollama connection error -> clean automatic fallback to offline synthesizer
    def _raise_connect(*args: Any, **kwargs: Any) -> Any:
        raise httpx.ConnectError("Ollama stopped")

    monkeypatch.setattr(httpx, "post", _raise_connect)
    res_fb = orch.answer_advisor_query(req, air_gap_mode=False)
    assert res_fb.advisor_source == "offline_synthesizer"
    assert len(res_fb.cited_log_ids) > 0
