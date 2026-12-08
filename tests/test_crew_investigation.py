"""Offline unit & API integration tests for Phase 2: 5-Agent LangGraph Two-Step Crew Runner."""

from __future__ import annotations

import json
import re
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from backend.agents.crew_runner import AgenticCrewRunner
from backend.agents.graph import LogPulseOrchestrator
from backend.api.app import create_app
from backend.config import get_settings
from backend.schemas import CrewInvestigationRequest


class _MockOllamaResponse:
    def __init__(self, data: dict[str, Any], status_code: int = 200) -> None:
        self._data = data
        self.status_code = status_code
        self.text = json.dumps(data)

    def json(self) -> dict[str, Any]:
        return self._data


def _extract_allowed_ids(user_prompt: str) -> list[str]:
    match = re.search(r"allowed_evidence_ids:\s*(\[.*?\])", user_prompt)
    if not match:
        return []
    try:
        parsed = json.loads(match.group(1))
        return [str(x) for x in parsed] if isinstance(parsed, list) else []
    except json.JSONDecodeError:
        return []


def test_crew_runner_mocked_ollama_two_step_and_hallucination_strip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = get_settings()
    if not cfg.db_path.exists():
        pytest.skip("Run Phase 1 full ingest first")

    orch = LogPulseOrchestrator(settings=cfg)
    runner = AgenticCrewRunner(orch)

    def _mock_post(url: str, json: dict[str, Any] | None = None, timeout: float | None = None) -> Any:
        assert json is not None
        assert json.get("think") is False
        assert json.get("stream") is False
        messages = json.get("messages", [])
        user_msg = str(messages[-1]["content"]) if messages else ""

        # Step 1: tool-calling (mutually exclusive from format)
        if "tools" in json:
            assert "format" not in json
            tools = json["tools"]
            assert len(tools) == 2
            # Request the first allowlisted tool via LLM; the second will be covered by baseline safety-net
            first_tool_name = tools[0]["function"]["name"]
            return _MockOllamaResponse(
                {
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {"function": {"name": first_tool_name, "arguments": {}}}
                        ],
                    }
                }
            )

        # Step 2: structured Pydantic synthesis (mutually exclusive from tools)
        assert "format" in json
        assert "tools" not in json
        allowed_ids = _extract_allowed_ids(user_msg)
        cited = allowed_ids[:2] + ["HALLUCINATED_LOG_999"]
        payload = {
            "summary": "Grounded investigation summary for postgres-state-db cascade at W24.",
            "observed_facts": [
                "Observed elevated error rate and anomaly signal on postgres-state-db in W24."
            ],
            "hypotheses": [
                "Connection pool exhaustion on postgres-state-db is likely driving downstream timeouts."
            ],
            "evidence_ids": cited,
            "limitations": ["No synthetic future-window logs inspected."],
            "confidence": 0.91,
            "handoff_note": "Prioritize postgres-state-db root cause and Tier-0 safety gating.",
        }
        return _MockOllamaResponse(
            {"message": {"role": "assistant", "content": __import__("json").dumps(payload)}}
        )

    monkeypatch.setattr(httpx, "post", _mock_post)

    req = CrewInvestigationRequest(
        window_index=24,
        question="Investigate W24 root cause, failure risk, and safe remediation.",
        force_offline=False,
    )
    res = runner.investigate(
        case_id="scenario_db_pool_cascade",
        request=req,
        air_gap_mode=False,
        ollama_model="qwen3.5:4b",
        ollama_timeout_seconds=10.0,
    )

    assert len(res.agents) == 6
    assert res.execution_mode == "local_ollama"
    assert res.validation_summary.agents_executed_with_llm == 5
    assert res.validation_summary.agents_in_fallback_or_degraded == 0
    assert res.validation_summary.tools_invoked_by_llm == 5
    assert res.validation_summary.tools_filled_by_safety_net == 5
    assert res.validation_summary.hallucinated_evidence_stripped >= 5
    assert res.validation_summary.total_evidence_verified > 0

    for step in res.agents[:5]:
        assert step.execution_tier == "local_ollama"
        assert step.status == "ok"
        assert "HALLUCINATED_LOG_999" in step.stripped_evidence_ids
        assert "HALLUCINATED_LOG_999" not in step.verified_evidence_ids
        assert len(step.observed_facts) >= 1
        assert len(step.hypotheses) >= 1
        assert len(step.verified_evidence_ids) >= 1

    guardrail = res.agents[5]
    assert guardrail.agent_id == "safety_validator_agent"
    assert guardrail.execution_tier == "deterministic_guardrail"
    assert guardrail.status == "ok"

    # Tier-0 postgres-state-db remediation must be deterministically clamped
    assert len(res.remediations) >= 1
    assert res.remediations[0].target_service == "postgres-state-db"
    assert res.remediations[0].safety_status == "CLAMPED_HUMAN_APPROVAL"
    assert res.validation_summary.safety_clamped >= 1


def test_crew_runner_offline_fallback_and_upstream_error_isolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg = get_settings()
    if not cfg.db_path.exists():
        pytest.skip("Run Phase 1 full ingest first")

    orch = LogPulseOrchestrator(settings=cfg)
    runner = AgenticCrewRunner(orch)

    # Warm case cache once so offline crew timing reflects runtime overhead cleanly
    orch.run_window("scenario_db_pool_cascade", 24, air_gap_mode=True)

    # 1. force_offline=True -> all 5 agents complete cleanly in deterministic offline mode
    res_off = runner.investigate(
        case_id="scenario_db_pool_cascade",
        request=CrewInvestigationRequest(window_index=24, force_offline=True),
        air_gap_mode=False,
        ollama_model="qwen3.5:4b",
        ollama_timeout_seconds=10.0,
    )
    assert len(res_off.agents) == 6
    assert res_off.execution_mode == "deterministic_offline"
    assert res_off.validation_summary.agents_executed_with_llm == 0
    assert res_off.validation_summary.total_evidence_verified > 0
    assert res_off.total_latency_ms < 250.0
    assert all(s.execution_tier == "deterministic_offline" for s in res_off.agents[:5])
    assert res_off.agents[5].execution_tier == "deterministic_guardrail"

    # 2. Mid-crew Ollama ConnectError on Agent 3 -> Agent 3 degrades gracefully while Agents 4, 5, 6 finish
    def _mock_mid_crew_failure(
        url: str, json: dict[str, Any] | None = None, timeout: float | None = None
    ) -> Any:
        assert json is not None
        messages = json.get("messages", [])
        sys_msg = str(messages[0]["content"]) if messages else ""
        user_msg = str(messages[-1]["content"]) if messages else ""

        if "Cross-Service Root-Cause Graph Investigator" in sys_msg:
            raise httpx.ConnectError("Simulated Ollama socket drop on Agent 3")

        if "tools" in json:
            tool_name = json["tools"][0]["function"]["name"]
            return _MockOllamaResponse(
                {
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{"function": {"name": tool_name, "arguments": {}}}],
                    }
                }
            )

        allowed_ids = _extract_allowed_ids(user_msg)
        payload = {
            "summary": "Structured LLM analysis completed.",
            "observed_facts": ["Verified tool telemetry and evidence."],
            "hypotheses": ["Upstream fault cascading downstream."],
            "evidence_ids": allowed_ids[:2],
            "limitations": [],
            "confidence": 0.85,
            "handoff_note": "Continue investigation to next agent.",
        }
        return _MockOllamaResponse(
            {"message": {"role": "assistant", "content": __import__("json").dumps(payload)}}
        )

    monkeypatch.setattr(httpx, "post", _mock_mid_crew_failure)

    res_mid = runner.investigate(
        case_id="scenario_db_pool_cascade",
        request=CrewInvestigationRequest(window_index=24, force_offline=False),
        air_gap_mode=False,
        ollama_model="qwen3.5:4b",
        ollama_timeout_seconds=10.0,
    )
    assert len(res_mid.agents) == 6
    assert res_mid.execution_mode == "mixed_fallback"
    assert res_mid.validation_summary.agents_executed_with_llm == 4
    assert res_mid.validation_summary.agents_in_fallback_or_degraded == 1

    by_id = {s.agent_id: s for s in res_mid.agents}
    assert by_id["correlation_agent"].status == "fallback"
    assert by_id["correlation_agent"].execution_tier == "deterministic_offline"
    assert len(by_id["correlation_agent"].observed_facts) >= 1
    assert len(by_id["correlation_agent"].verified_evidence_ids) >= 1

    assert by_id["parser_agent"].status == "ok"
    assert by_id["anomaly_agent"].status == "ok"
    assert by_id["predictor_agent"].status == "ok"
    assert by_id["advisor_agent"].status == "ok"
    assert by_id["safety_validator_agent"].status == "ok"


def test_investigate_api_endpoint() -> None:
    cfg = get_settings()
    if not cfg.db_path.exists():
        pytest.skip("Run Phase 1 full ingest first")

    app = create_app(
        settings=cfg,
        db_path=cfg.db_path,
        processed_dir=cfg.processed_dir,
        models_dir=cfg.models_dir,
    )
    with TestClient(app) as client:
        resp = client.post(
            "/api/cases/scenario_db_pool_cascade/investigate",
            json={"window_index": 24, "force_offline": True},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["case_id"] == "scenario_db_pool_cascade"
        assert data["window_index"] == 24
        assert data["execution_mode"] == "deterministic_offline"
        assert len(data["agents"]) == 6
        assert data["validation_summary"]["total_evidence_verified"] > 0
        assert data["validation_summary"]["safety_clamped"] >= 1
        assert len(data["remediations"]) >= 1
        assert data["remediations"][0]["safety_status"] == "CLAMPED_HUMAN_APPROVAL"
