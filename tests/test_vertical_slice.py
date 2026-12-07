"""End-to-end offline vertical-slice & safety guardrail tests for LogPulse."""

from __future__ import annotations

from datetime import datetime, timezone

from src.api.main import (
     RuntimeToggleRequest,
    ask_advisor,
    get_eval_report,
    health_check,
    load_scenario,
    runtime,
    toggle_runtime_settings,
)
from src.ingest.parser import ParserAgent, mine_template
from src.safety.guardrails import SafetyValidator
from src.schemas import AdvisorQueryRequest, RemediationAction


def test_parser_multi_format_and_drain_masking() -> None:
    tpl_id_1, tpl_1 = mine_template("PacketResponder 1 for block blk_10737491 terminating latency_ms=42")
    tpl_id_2, tpl_2 = mine_template("PacketResponder 3 for block blk_99988877 terminating latency_ms=59")
    assert tpl_id_1 == tpl_id_2
    assert "<BLK>" in tpl_1

    parser = ParserAgent()
    sample_lines = [
        "2026-12-07T10:00:05Z nova-compute nova.virt ERROR ERR_GC_THRASH heap high trace=req-11aa22bb latency_ms=310 cpu_pct=82 mem_pct=91",
        "081109 203615 148 INFO dfs.DataNode$PacketResponder: PacketResponder 1 for block blk_38865049064139660 terminating",
        '- 1131566405 2005.11.09 R02-M1-N0 2005-11-09-12.00.05 R02-M1-N0 RAS KERNEL FATAL machine check interrupt',
    ]
    evs = parser.parse_lines(sample_lines, source_prefix="TST")
    assert len(evs) == 3
    assert evs[0].service == "nova-compute"
    assert evs[0].mem_pct == 91.0
    assert evs[1].service == "hdfs-datanode"
    assert evs[2].severity == "FATAL"


def test_cascading_root_cause_and_onnx_prediction() -> None:
    snap = runtime.select_scenario("cascading_db_pool", initial_step=10)
    assert snap.correlation.active_incident is True
    assert snap.correlation.root_cause_service == "postgres-state-db"
    assert len(snap.correlation.causal_edges) >= 1
    assert snap.prediction.risk_level == "High"
    assert snap.prediction.ttf_minutes is not None
    assert len(snap.prediction.shap_drivers) == 5
    assert snap.telemetry.sha256_verified is True


def test_benign_batch_burst_false_positive_suppression() -> None:
    snap = runtime.select_scenario("benign_batch_burst", initial_step=8)
    assert snap.correlation.active_incident is False
    assert snap.prediction.risk_level == "Low"
    suppressed = [a for a in snap.anomalies if a.category == "BENIGN_SPIKE_SUPPRESSED"]
    assert len(suppressed) >= 1
    # Verify classical 3-sigma baseline false-triggers while LogPulse suppresses it
    assert any(a.baseline_triggered and not a.is_anomalous for a in snap.anomalies)


def test_deterministic_safety_validator_blocks_and_clamps() -> None:
    validator = SafetyValidator(
        service_tiers={"postgres-state-db": 0, "nova-compute": 1},
        confidence_clamp=0.78,
        cooldown_minutes=10,
    )
    now = datetime(2026, 12, 7, 10, 10, 0, tzinfo=timezone.utc)
    real_log_id = runtime.scenarios["cascading_db_pool"].events[0].log_id

    unsafe_action = RemediationAction(
        action_id="A-BAD",
        action_type="graceful_restart",
        target_service="nova-compute",
        title="Unsafe wipe",
        command_hint="rm -rf /var/lib/nova && restart",
        explanation="bad",
        confidence=0.95,
        expected_impact="none",
        estimated_recovery_min=2,
        cited_log_ids=["HALLUCINATED-LOG-99999"],
        runbook_id="RB-X",
        advisor_source="deterministic_runbook",
        safety_status="APPROVED",
        safety_reason="",
    )
    tier0_action = unsafe_action.model_copy(
        update={
            "action_id": "A-TIER0",
            "target_service": "postgres-state-db",
            "command_hint": "systemctl restart postgresql",
            "cited_log_ids": [real_log_id, "FAKE-ID-000"],
        }
    )

    checked = validator.validate_actions(
        [unsafe_action, tier0_action],
        window_ts=now,
        store=runtime.store,
        fallback_log_ids=[real_log_id],
    )
    assert checked[0].safety_status == "BLOCKED"
    assert "HALLUCINATED-LOG-99999" not in checked[0].cited_log_ids
    assert checked[1].safety_status == "CLAMPED_HUMAN_APPROVAL"
    assert checked[1].cited_log_ids == [real_log_id]


def test_fastapi_vertical_slice_endpoints() -> None:
    health = health_check()
    assert health["status"] == "ok"
    assert health["sha256_verified"] is True

    snap = load_scenario("memory_leak_oom", step=9)
    assert snap.scenario.scenario_id == "memory_leak_oom"
    assert snap.prediction.risk_level in ("Medium", "High")

    toggled = toggle_runtime_settings(RuntimeToggleRequest(air_gap_mode=True, use_int8_onnx=True))
    assert toggled.telemetry.air_gap_mode is True

    ans = ask_advisor(AdvisorQueryRequest(question="Why is nova-compute memory climbing?"))
    assert ans.source_tier == "deterministic_runbook"
    assert "nova-compute" in ans.answer

    eval_rep = get_eval_report()
    assert eval_rep.total_windows_evaluated == 80
    assert any(r.f1_score >= 0.95 for r in eval_rep.ablation_rows)
