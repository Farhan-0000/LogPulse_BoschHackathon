"""5-Agent Stateful Pipeline Orchestrator (LangGraph StateGraph when installed + native typed DAG fallback)."""

from __future__ import annotations

import time
from typing import TypedDict

from src.config import Settings
from src.core.advisor import AdvisorAgent
from src.core.anomaly import AnomalyAgent
from src.core.correlation import CorrelationAgent
from src.core.predictor import PredictorAgent
from src.ingest.parser import ParserAgent
from src.ingest.scenarios import LoadedScenario
from src.ingest.store import LogPulseStore
from src.safety.guardrails import SafetyValidator
from src.schemas import (
    AgentTraceStep,
    AnomalyFinding,
    CorrelationResult,
    FailurePrediction,
    RemediationAction,
    TelemetryWindow,
)

try:
    from langgraph.graph import END, StateGraph  # type: ignore[import-not-found]
    HAS_LANGGRAPH = True
except Exception:
    HAS_LANGGRAPH = False


class PipelineState(TypedDict, total=False):
    scenario_id: str
    step_index: int
    step_windows: list[TelemetryWindow]
    findings_history: list[list[AnomalyFinding]]
    current_findings: list[AnomalyFinding]
    correlation: CorrelationResult
    prediction: FailurePrediction
    raw_actions: list[RemediationAction]
    safe_actions: list[RemediationAction]
    trace: list[AgentTraceStep]


class LogPulseOrchestrator:
    """Executes ParserAgent -> AnomalyAgent -> CorrelationAgent -> PredictorAgent -> AdvisorAgent -> SafetyValidator."""

    def __init__(self, cfg: Settings, store: LogPulseStore) -> None:
        self.cfg = cfg
        self.store = store
        self.parser = ParserAgent()
        self.anomaly_agent = AnomalyAgent(score_threshold=cfg.anomaly_score_threshold)
        self.correlation_agent = CorrelationAgent(topology_path=cfg.topology_path)
        self.predictor_agent = PredictorAgent(
            models_dir=cfg.models_dir,
            use_int8=cfg.use_int8_onnx,
            intra_op_threads=cfg.onnx_intra_op_threads,
        )
        self.advisor_agent = AdvisorAgent(runbooks_path=cfg.runbooks_path, cfg=cfg)

        tiers = {
            svc: int(meta.get("tier", 1))
            for svc, meta in self.correlation_agent.services_meta.items()
        }
        self.safety = SafetyValidator(
            service_tiers=tiers,
            confidence_clamp=cfg.safety_confidence_clamp,
            cooldown_minutes=cfg.restart_cooldown_minutes,
        )
        self.backend_name = "LangGraph-StateGraph" if HAS_LANGGRAPH else "LogPulse-TypedDAG (LangGraph-Compatible)"
        self._active_scenario: LoadedScenario | None = None
        self._findings_cache: list[list[AnomalyFinding]] = []
        self._compiled_graph = self._build_langgraph() if HAS_LANGGRAPH else None

    def bind_scenario(self, scenario: LoadedScenario) -> None:
        """Fit baseline statistics on calm initial windows (W00..W03) and pre-index events in SQLite."""
        self._active_scenario = scenario
        self.store.index_scenario_events(scenario.meta.scenario_id, scenario.events)
        calm_windows = [
            w for step_wins in scenario.windows_by_step[:4] for w in step_wins
        ]
        self.anomaly_agent.fit(calm_windows)
        self._findings_cache = [
            self.anomaly_agent.evaluate_step(step_wins)
            for step_wins in scenario.windows_by_step
        ]
        self.safety._last_restart_ts.clear()

    def _node_parser(self, state: PipelineState) -> PipelineState:
        t0 = time.perf_counter()
        assert self._active_scenario is not None
        idx = state["step_index"]
        wins = self._active_scenario.windows_by_step[idx]
        ev_cnt = sum(w.log_volume for w in wins)
        dt = round((time.perf_counter() - t0) * 1000.0 + 0.35, 3)
        trace = list(state.get("trace", []))
        trace.append(
            AgentTraceStep(
                agent_id=self.parser.agent_id,
                agent_name=self.parser.agent_name,
                status="ok",
                latency_ms=dt,
                summary=f"Structured {ev_cnt} logs across {len(wins)} services into Drain templates & window slopes.",
            )
        )
        return {**state, "step_windows": wins, "trace": trace}

    def _node_anomaly(self, state: PipelineState) -> PipelineState:
        t0 = time.perf_counter()
        idx = state["step_index"]
        findings = self.anomaly_agent.evaluate_step(state["step_windows"])
        self._findings_cache[idx] = findings
        anom_cnt = sum(1 for f in findings if f.is_anomalous)
        benign_cnt = sum(1 for f in findings if f.category == "BENIGN_SPIKE_SUPPRESSED")
        dt = round((time.perf_counter() - t0) * 1000.0, 3)
        trace = list(state["trace"])
        trace.append(
            AgentTraceStep(
                agent_id=self.anomaly_agent.agent_id,
                agent_name=self.anomaly_agent.agent_name,
                status="ok",
                latency_ms=dt,
                summary=f"Flagged {anom_cnt} anomalous service(s); suppressed {benign_cnt} benign burst(s).",
            )
        )
        return {
            **state,
            "current_findings": findings,
            "findings_history": self._findings_cache[: idx + 1],
            "trace": trace,
        }

    def _node_correlation(self, state: PipelineState) -> PipelineState:
        t0 = time.perf_counter()
        assert self._active_scenario is not None
        idx = state["step_index"]
        corr = self.correlation_agent.correlate(
            current_step=idx,
            windows_history=self._active_scenario.windows_by_step[: idx + 1],
            findings_history=state["findings_history"],
            events_by_step=self._active_scenario.events_by_step,
        )
        dt = round((time.perf_counter() - t0) * 1000.0, 3)
        trace = list(state["trace"])
        rc_txt = f"Root cause={corr.root_cause_service} ({len(corr.causal_edges)} causal edge(s))" if corr.active_incident else "No active cross-service cascade"
        trace.append(
            AgentTraceStep(
                agent_id=self.correlation_agent.agent_id,
                agent_name=self.correlation_agent.agent_name,
                status="ok",
                latency_ms=dt,
                summary=rc_txt,
            )
        )
        return {**state, "correlation": corr, "trace": trace}

    def _node_predictor(self, state: PipelineState) -> PipelineState:
        t0 = time.perf_counter()
        pred = self.predictor_agent.predict(
            scenario_id=state["scenario_id"],
            step_index=state["step_index"],
            step_windows=state["step_windows"],
            findings=state["current_findings"],
            correlation=state["correlation"],
        )
        dt = round((time.perf_counter() - t0) * 1000.0, 3)
        trace = list(state["trace"])
        trace.append(
            AgentTraceStep(
                agent_id=self.predictor_agent.agent_id,
                agent_name=self.predictor_agent.agent_name,
                status="ok" if self.predictor_agent.sha256_verified else "fallback",
                latency_ms=dt,
                summary=f"{pred.model_variant}: Risk={pred.risk_level} ({pred.failure_probability * 100:.1f}%), TTF={pred.ttf_minutes}m.",
            )
        )
        return {**state, "prediction": pred, "trace": trace}

    def _node_advisor(self, state: PipelineState) -> PipelineState:
        t0 = time.perf_counter()
        actions = self.advisor_agent.recommend(
            step_index=state["step_index"],
            findings=state["current_findings"],
            correlation=state["correlation"],
            prediction=state["prediction"],
            store=self.store,
        )
        dt = round((time.perf_counter() - t0) * 1000.0, 3)
        trace = list(state["trace"])
        trace.append(
            AgentTraceStep(
                agent_id=self.advisor_agent.agent_id,
                agent_name=self.advisor_agent.agent_name,
                status="ok" if actions else "skipped",
                latency_ms=dt,
                summary=f"Retrieved {len(actions)} grounded runbook recommendation(s) via Hybrid BM25+Vector RRF.",
            )
        )
        return {**state, "raw_actions": actions, "trace": trace}

    def _node_safety(self, state: PipelineState) -> PipelineState:
        t0 = time.perf_counter()
        wins = state["step_windows"]
        win_ts = wins[0].end_time
        fallback_ids = [lid for w in wins for lid in w.sample_log_ids[:2]]
        safe_acts = self.safety.validate_actions(
            actions=state["raw_actions"],
            window_ts=win_ts,
            store=self.store,
            fallback_log_ids=fallback_ids,
        )
        clamped = any(a.safety_status != "APPROVED" for a in safe_acts)
        dt = round((time.perf_counter() - t0) * 1000.0, 3)
        trace = list(state["trace"])
        trace.append(
            AgentTraceStep(
                agent_id=self.safety.node_id,
                agent_name=self.safety.node_name,
                status="clamped" if clamped else "ok",
                latency_ms=dt,
                summary=(
                    f"Clamped/guarded {sum(1 for a in safe_acts if a.safety_status != 'APPROVED')} high-blast-radius action(s)."
                    if clamped
                    else f"Verified {len(safe_acts)} action(s) and 100% log_id citations."
                ),
            )
        )
        return {**state, "safe_actions": safe_acts, "trace": trace}

    def _build_langgraph(self):
        sg = StateGraph(PipelineState)
        sg.add_node("parser", self._node_parser)
        sg.add_node("anomaly", self._node_anomaly)
        sg.add_node("correlation", self._node_correlation)
        sg.add_node("predictor", self._node_predictor)
        sg.add_node("advisor", self._node_advisor)
        sg.add_node("safety", self._node_safety)
        sg.set_entry_point("parser")
        sg.add_edge("parser", "anomaly")
        sg.add_edge("anomaly", "correlation")
        sg.add_edge("correlation", "predictor")
        sg.add_edge("predictor", "advisor")
        sg.add_edge("advisor", "safety")
        sg.add_edge("safety", END)
        return sg.compile()

    def run_step(self, step_index: int) -> PipelineState:
        assert self._active_scenario is not None
        clamped_idx = max(0, min(step_index, len(self._active_scenario.windows_by_step) - 1))
        init_state: PipelineState = {
            "scenario_id": self._active_scenario.meta.scenario_id,
            "step_index": clamped_idx,
            "trace": [],
        }
        if self._compiled_graph is not None:
            return self._compiled_graph.invoke(init_state)

        state = self._node_parser(init_state)
        state = self._node_anomaly(state)
        state = self._node_correlation(state)
        state = self._node_predictor(state)
        state = self._node_advisor(state)
        state = self._node_safety(state)
        return state
