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


def test_advisor_starter_prompt_routing_and_no_future_log_leakage() -> None:
    cfg = get_settings()
    if not cfg.db_path.exists():
        pytest.skip("Run Phase 1 full ingest first")

    orch = LogPulseOrchestrator(settings=cfg)

    # 1. "Which fix is safest and why?" -> Remediation + Safety Gate Note (NOT Root Cause Isolation)
    req_fix = AdvisorQueryRequest(
        case_id="scenario_db_pool_cascade",
        window_index=24,
        question="Which fix is safest and why?",
    )
    res_fix = orch.answer_advisor_query(req_fix, air_gap_mode=True)
    assert "Recommended Action" in res_fix.answer
    assert "Safety Gate Note" in res_fix.answer
    assert "Root Cause Isolation" not in res_fix.answer

    # 2. "What's wrong with these logs?" -> Executive summary (NOT raw SQLite Log Inspection)
    req_overview = AdvisorQueryRequest(
        case_id="scenario_db_pool_cascade",
        window_index=24,
        question="What's wrong with these logs?",
    )
    res_overview = orch.answer_advisor_query(req_overview, air_gap_mode=True)
    assert "Incident Risk Summary" in res_overview.answer
    assert "Top Action" in res_overview.answer
    assert "SQLite Log Inspection" not in res_overview.answer

    # 3. No future-log leakage at early-warning W18 of scenario_db_pool_cascade
    snap_w18 = orch.run_window("scenario_db_pool_cascade", window_index=18, air_gap_mode=True)
    assert snap_w18.window_end is not None

    req_w18 = AdvisorQueryRequest(
        case_id="scenario_db_pool_cascade",
        window_index=18,
        question="Show recent fatal timeout errors",
    )
    res_w18 = orch.answer_advisor_query(req_w18, air_gap_mode=True)
    assert "SQLite Log Inspection" in res_w18.answer
    assert "req-db-29" not in res_w18.answer
    assert len(res_w18.cited_log_ids) > 0
    cited_events = orch.store.get_logs_by_ids("scenario_db_pool_cascade", res_w18.cited_log_ids)
    assert len(cited_events) == len(res_w18.cited_log_ids)
    for ev in cited_events:
        assert ev.timestamp <= snap_w18.window_end


def test_monotone_shap_risk_patterns_and_runbook_matching() -> None:
    from backend.schemas import AnomalyFinding, CorrelationResult, FailurePrediction

    cfg = get_settings()
    index = HybridRunbookIndex(cfg.runbooks_v2_path)
    mem_rb = index.get_by_prefix("RB-MEM-OOM")
    assert mem_rb is not None
    assert "<target_service>" in str(mem_rb.get("command_hint", ""))
    assert "telemetry-ingest" not in str(mem_rb.get("command_hint", ""))

    # Verify RB-MEM-OOM-02 dynamically substitutes <target_service> for any service
    adv = AdvisorAgent(settings=cfg, runbook_index=index)
    mock_finding = AnomalyFinding(
        window_index=20,
        service="custom-worker-svc",
        anomaly_score=0.95,
        is_anomalous=True,
        category="ERROR_SPIKE",
        summary="Monotonic heap allocation RSS creep OOM pressure",
    )
    mock_corr = CorrelationResult(
        root_cause_service="custom-worker-svc",
        root_cause_confidence=0.92,
        affected_services=["custom-worker-svc"],
        summary="Memory leak on custom-worker-svc",
    )
    mock_pred = FailurePrediction(
        incident_id="test-oom",
        target_service="custom-worker-svc",
        failure_probability=0.95,
        risk_level="High",
        risk_pattern="memory_leak_oom",
    )
    mock_acts = adv.recommend("test_case", 20, [mock_finding], mock_corr, mock_pred, max_actions=2)
    assert mock_acts[0].runbook_id == "RB-MEM-OOM-02"
    assert "custom-worker-svc" in mock_acts[0].command_hint
    assert "telemetry-ingest" not in mock_acts[0].command_hint

    if not cfg.db_path.exists():
        pytest.skip("Run Phase 1 full ingest first")

    orch = LogPulseOrchestrator(settings=cfg)

    # 1. aiops_single_case1 W543: LATENCY_SPIKE -> latency_saturation, RB-LATENCY-CB-05/RB-NET-LOSS-07, no silent_mins=0 positive SHAP
    s_c1 = orch.run_window("aiops_single_case1", window_index=543, air_gap_mode=True)
    assert s_c1.prediction is not None
    assert s_c1.prediction.risk_pattern == "latency_saturation"
    for drv in s_c1.prediction.shap_drivers:
        if drv.feature == "consecutive_silent_mins" and (drv.value is None or drv.value <= 0):
            assert drv.shap_impact <= 0.0
    assert len(s_c1.remediations) >= 1
    assert s_c1.remediations[0].runbook_id in {"RB-LATENCY-CB-05", "RB-NET-LOSS-07"}
    assert s_c1.remediations[0].runbook_id != "RB-POD-SILENCE-06"

    # 2. aiops_single_case2 W172: High/Medium risk must never report risk_pattern="nominal"
    s_c2 = orch.run_window("aiops_single_case2", window_index=172, air_gap_mode=True)
    assert s_c2.prediction is not None
    if s_c2.prediction.risk_level in {"High", "Medium"}:
        assert s_c2.prediction.risk_pattern != "nominal"

    # 3. scenario_gateway_cache_latency W23 on redis-session-cache: not memory_leak_oom
    s_gw = orch.run_window("scenario_gateway_cache_latency", window_index=23, air_gap_mode=True)
    assert s_gw.prediction is not None
    assert s_gw.prediction.risk_pattern != "memory_leak_oom"
    assert s_gw.remediations[0].runbook_id == "RB-LATENCY-CB-05"


def test_topology_enrichment_aiops_and_nominal_fast_path() -> None:
    cfg = get_settings()
    if not cfg.db_path.exists():
        pytest.skip("Run Phase 1 full ingest first")

    orch = LogPulseOrchestrator(settings=cfg)

    # 1. Nominal window (W2 of scenario_db_pool_cascade) preserves topology metadata + structural edges
    s_nom = orch.run_window("scenario_db_pool_cascade", window_index=2, air_gap_mode=True)
    node_map = {n.service: n for n in s_nom.correlation.nodes}
    assert node_map["postgres-state-db"].tier == 0
    assert node_map["postgres-state-db"].environment == "prod-in-south"
    assert node_map["postgres-state-db"].version != "unknown"
    assert len(s_nom.correlation.causal_edges) >= 3

    # 2. Benign burst (W16 of scenario_benign_batch_burst) keeps enriched nodes + structural edges
    s_ben = orch.run_window("scenario_benign_batch_burst", window_index=16, air_gap_mode=True)
    assert len(s_ben.correlation.causal_edges) >= 1
    assert all(n.version != "unknown" for n in s_ben.correlation.nodes)

    # 3. AIOpsArena Online Boutique metadata (nominal + incident windows)
    s_aiops = orch.run_window("aiops_single_case1", window_index=543, air_gap_mode=True)
    aiops_nodes = {n.service: n for n in s_aiops.correlation.nodes}
    assert aiops_nodes["frontend"].environment == "prod-k8s-boutique"
    assert aiops_nodes["frontend"].tier == 1
    assert aiops_nodes["frontend"].version != "unknown"
    assert aiops_nodes["currencyservice"].tier == 2
    assert len(s_aiops.correlation.causal_edges) >= 1

    # Also check a nominal AIOpsArena window keeps edges + metadata
    s_aiops_nom = orch.run_window("aiops_single_case1", window_index=5, air_gap_mode=True)
    assert len(s_aiops_nom.correlation.causal_edges) >= 1
    assert all(n.environment == "prod-k8s-boutique" for n in s_aiops_nom.correlation.nodes)


def test_readonly_snapshot_playback_is_stateless_for_restart_cooldown() -> None:
    cfg = get_settings()
    if not cfg.db_path.exists():
        pytest.skip("Run Phase 1 full ingest first")

    orch = LogPulseOrchestrator(settings=cfg)
    # Scrubbing W16 -> W21 -> W25 on scenario_memory_leak_oom must NOT mutate restart cooldown state
    orch.run_window("scenario_memory_leak_oom", window_index=16, air_gap_mode=True)
    s21 = orch.run_window("scenario_memory_leak_oom", window_index=21, air_gap_mode=True)
    s25 = orch.run_window("scenario_memory_leak_oom", window_index=25, air_gap_mode=True)

    assert len(s21.remediations) >= 1
    assert s21.remediations[0].runbook_id == "RB-MEM-OOM-02"
    assert s21.remediations[0].safety_status == "APPROVED"
    assert "cooldown active" not in s21.remediations[0].safety_reason.lower()

    assert len(s25.remediations) >= 1
    assert s25.remediations[0].runbook_id == "RB-MEM-OOM-02"
    assert s25.remediations[0].safety_status == "APPROVED"
    assert "cooldown active" not in s25.remediations[0].safety_reason.lower()
    assert orch.safety_validator._restart_history == {}


def test_crew_style_agent_manifests_and_enriched_trace() -> None:
    from backend.agents.specs import ADVISOR_SYSTEM_PROMPT, build_agent_manifests, VALIDATION_LAYERS

    manifests = build_agent_manifests(ollama_model="qwen2.5:3b", air_gap_mode=False)
    assert len(manifests) == 6
    assert len(VALIDATION_LAYERS) == 4
    for m in manifests:
        assert m.role
        assert m.goal
        assert m.backstory
        assert "ROLE:" in m.system_prompt
        assert len(m.tools) >= 4
        assert len(m.evidence_contract) >= 2
        assert len(m.validation_protocol) >= 2
    advisor_m = next(m for m in manifests if m.agent_id == "advisor_agent")
    assert advisor_m.system_prompt == ADVISOR_SYSTEM_PROMPT
    assert "qwen2.5:3b" in advisor_m.llm_config.llm_model

    cfg = get_settings()
    if not cfg.db_path.exists():
        pytest.skip("Run Phase 1 full ingest first")
    orch = LogPulseOrchestrator(settings=cfg)
    snap = orch.run_window("scenario_db_pool_cascade", window_index=24, air_gap_mode=True)
    assert len(snap.agent_trace) == 6
    for step in snap.agent_trace:
        assert step.agent_id
        assert step.role
        assert step.llm_used
        assert len(step.evidence_produced) >= 1
        assert len(step.validation_checks) >= 1

