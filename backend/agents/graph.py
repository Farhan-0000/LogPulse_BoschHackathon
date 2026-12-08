"""Conditional LangGraph StateGraph Orchestrator for LogPulse (5 Agents + SafetyValidator).

Routing graph:
    START -> load_window (Agent 1)
          -> detect_anomaly (Agent 2)
          --[elevated/anomalous]--> correlate_rca (Agent 3)
                                 -> predict_failure (Agent 4)
                                 -> recommend_actions (Agent 5)
                                 -> validate_safety (SafetyValidator) -> END
          --[nominal/benign]------> nominal_summary (marks heavy RCA/ML skipped)
                                 -> validate_safety (SafetyValidator) -> END

Stateless across requests: case datasets are cached read-only by `case_id`, and every
`run_window(case_id, window_index, ...)` invocation executes over an isolated `PipelineState`.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, TypedDict

import pandas as pd

from backend.agents.advisor import AdvisorAgent
from backend.agents.anomaly import AnomalyAgent
from backend.agents.correlation import CorrelationAgent
from backend.agents.predictor import PredictorAgent
from backend.agents.safety import SafetyValidator
from backend.config import Settings, get_settings
from backend.ingest.features import dataframe_to_telemetry_windows
from backend.ingest.store import LogPulseStore
from backend.schemas import (
    AdvisorQueryRequest,
    AdvisorQueryResponse,
    AgentTraceStep,
    AnomalyFinding,
    CaseSummary,
    CorrelationResult,
    FailurePrediction,
    IncidentSnapshot,
    NormalizedLogEvent,
    RemediationAction,
    ServiceNodeHealth,
    TelemetryWindow,
)
from backend.telemetry.tracker import TelemetryTracker

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CaseCacheEntry:
    """Read-only cached data for a single case (shared safely across concurrent requests)."""

    summary: CaseSummary
    windows_df: pd.DataFrame
    edges: list[dict[str, Any]]
    sessions_df: pd.DataFrame | None
    all_findings: list[AnomalyFinding]


class PipelineState(TypedDict, total=False):
    """Typed LangGraph state passed across all 5 agents and SafetyValidator."""

    case_id: str
    window_index: int
    air_gap_mode: bool
    safety_confidence_clamp: float
    restart_cooldown_minutes: int

    case_entry: CaseCacheEntry
    current_windows: list[TelemetryWindow]
    current_anomalies: list[AnomalyFinding]
    recent_logs: list[NormalizedLogEvent]
    is_elevated: bool

    correlation: CorrelationResult
    prediction: FailurePrediction | None
    remediations: list[RemediationAction]
    safety_stats: dict[str, int]
    agent_trace: list[AgentTraceStep]


class LogPulseOrchestrator:
    """Stateless 5-Agent + SafetyValidator pipeline powered by LangGraph StateGraph."""

    def __init__(
        self,
        settings: Settings | None = None,
        store: LogPulseStore | None = None,
        models_dir: Path | None = None,
        processed_dir: Path | None = None,
        telemetry: TelemetryTracker | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.processed_dir = processed_dir or self.settings.processed_dir
        self.models_dir = models_dir or self.settings.models_dir
        self.store = store or LogPulseStore(self.settings.db_path)
        self.telemetry = telemetry or TelemetryTracker(self.settings)

        self.correlation_agent = CorrelationAgent(topology_path=self.settings.topology_path)
        self.advisor_agent = AdvisorAgent(settings=self.settings, store=self.store)
        self.safety_validator = SafetyValidator(
            settings=self.settings,
            store=self.store,
            topology_path=self.settings.topology_path,
        )

        # Load domain-calibrated AnomalyAgents & SHA-256 verified PredictorAgent
        self._anomaly_models: dict[str, AnomalyAgent] = self._load_anomaly_models()
        self.predictor_agent: PredictorAgent = PredictorAgent.load(
            self.models_dir / "predictor_lgbm.joblib", verify_checksum=True
        )

        self._cache_lock = threading.Lock()
        self._case_cache: dict[str, CaseCacheEntry] = {}
        self._compiled_graph: Any = self._build_langgraph()

    def _load_anomaly_models(self) -> dict[str, AnomalyAgent]:
        loaded: dict[str, AnomalyAgent] = {}
        for key, fname in [
            ("aiops", "anomaly_aiops.joblib"),
            ("openstack", "anomaly_openstack.joblib"),
            ("scenarios", "anomaly_scenarios.joblib"),
        ]:
            path = self.models_dir / fname
            if path.exists():
                try:
                    loaded[key] = AnomalyAgent.load(path)
                except Exception as exc:
                    logger.warning("Failed to load %s: %s", path, exc)
        return loaded

    def _select_anomaly_agent(self, case_id: str) -> AnomalyAgent:
        if case_id.startswith("aiops_") and "aiops" in self._anomaly_models:
            return self._anomaly_models["aiops"]
        if case_id.startswith("openstack_") and "openstack" in self._anomaly_models:
            return self._anomaly_models["openstack"]
        if case_id.startswith("scenario_") and "scenarios" in self._anomaly_models:
            return self._anomaly_models["scenarios"]
        return AnomalyAgent(alpha=self.settings.anomaly_alpha, n_estimators=40)

    def _find_case_parquet_dir(self, case_id: str) -> Path | None:
        for candidate in [
            self.processed_dir / case_id,
            self.processed_dir / "scenarios" / case_id,
        ]:
            if (candidate / "telemetry_windows.parquet").exists():
                return candidate
        return None

    def invalidate_case(self, case_id: str) -> None:
        with self._cache_lock:
            self._case_cache.pop(case_id, None)

    def list_cases(self) -> list[CaseSummary]:
        return self.store.list_cases()

    def get_case_entry(self, case_id: str) -> CaseCacheEntry:
        """Load and cache read-only case telemetry, edges, sessions, and causal Agent 2 findings."""
        with self._cache_lock:
            cached = self._case_cache.get(case_id)
            if cached is not None:
                return cached

        summary = self.store.get_case(case_id)
        if summary is None:
            raise KeyError(f"Unknown case_id: '{case_id}'")

        p_dir = self._find_case_parquet_dir(case_id)
        if p_dir is not None:
            windows_df = pd.read_parquet(p_dir / "telemetry_windows.parquet")
            sess_path = p_dir / "entity_sessions.parquet"
            sessions_df = pd.read_parquet(sess_path) if sess_path.exists() else None
        else:
            win_objs = self.store.get_telemetry_windows(case_id)
            windows_df = pd.DataFrame([w.model_dump() for w in win_objs])
            sessions_df = None

        edges = self.store.get_service_edges(case_id)
        anom_agent = self._select_anomaly_agent(case_id)
        all_findings = anom_agent.score_windows(windows_df, sessions_df=sessions_df)

        entry = CaseCacheEntry(
            summary=summary,
            windows_df=windows_df,
            edges=edges,
            sessions_df=sessions_df,
            all_findings=all_findings,
        )
        with self._cache_lock:
            self._case_cache[case_id] = entry
        return entry

    # ------------------------------------------------------------------
    # LangGraph Nodes
    # ------------------------------------------------------------------

    def _node_load_window(self, state: PipelineState) -> PipelineState:
        t0 = time.perf_counter()
        entry = state["case_entry"]
        w_idx = state["window_index"]
        cur_df = entry.windows_df[entry.windows_df["window_index"] == w_idx]
        current_windows = dataframe_to_telemetry_windows(cur_df)

        # Fetch recent logs for current window (+/- 1m) from SQLite WAL store
        recent_logs: list[NormalizedLogEvent] = []
        if current_windows:
            w_start = current_windows[0].window_start
            w_end = current_windows[0].window_end
            _, recent_logs = self.store.search_logs(
                case_id=state["case_id"],
                window_start=w_start,
                window_end=w_end,
                limit=25,
            )

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        trace = list(state.get("agent_trace", []))
        trace.append(
            AgentTraceStep(
                agent_name="Agent 1: ParserAgent",
                status="ok",
                latency_ms=elapsed_ms,
                summary=f"Loaded {len(current_windows)} service window(s) and {len(recent_logs)} recent log(s) at w={w_idx}.",
            )
        )
        return {
            "current_windows": current_windows,
            "recent_logs": recent_logs,
            "agent_trace": trace,
        }

    def _node_detect_anomaly(self, state: PipelineState) -> PipelineState:
        t0 = time.perf_counter()
        entry = state["case_entry"]
        w_idx = state["window_index"]
        current_anomalies = [f for f in entry.all_findings if f.window_index == w_idx]
        recent_confirmed = any(
            f.is_anomalous and (w_idx - 3 <= f.window_index <= w_idx)
            for f in entry.all_findings
        )
        # Elevate to full RCA/Predictor path if current window is anomalous/early-warning
        # OR a confirmed anomaly occurred in the immediately preceding 3-minute incident window.
        elevated = any(f.is_anomalous or f.early_warning for f in current_anomalies) or recent_confirmed
        n_anom = sum(1 for f in current_anomalies if f.is_anomalous)
        n_warn = sum(1 for f in current_anomalies if f.early_warning)
        n_suppressed = sum(1 for f in current_anomalies if f.category == "BENIGN_SPIKE_SUPPRESSED")

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        trace = list(state.get("agent_trace", []))
        trace.append(
            AgentTraceStep(
                agent_name="Agent 2: AnomalyAgent",
                status="ok",
                latency_ms=elapsed_ms,
                summary=(
                    f"anomalous={n_anom}, early_warning={n_warn}, benign_suppressed={n_suppressed} "
                    f"-> route={'incident' if elevated else 'nominal'}."
                ),
                metadata={"elevated": elevated, "benign_suppressed": n_suppressed},
            )
        )
        return {
            "current_anomalies": current_anomalies,
            "is_elevated": elevated,
            "agent_trace": trace,
        }

    @staticmethod
    def _route_after_anomaly(state: PipelineState) -> Literal["incident", "nominal"]:
        return "incident" if state.get("is_elevated", False) else "nominal"

    def _node_nominal_summary(self, state: PipelineState) -> PipelineState:
        """Fast path for nominal / benign-suppressed windows — skips heavy RCA and LightGBM inference."""
        t0 = time.perf_counter()
        entry = state["case_entry"]
        w_idx = state["window_index"]
        cur_windows = state.get("current_windows", [])
        cur_anomalies = state.get("current_anomalies", [])
        benign = [a for a in cur_anomalies if a.category == "BENIGN_SPIKE_SUPPRESSED"]

        # Build lightweight healthy service nodes so the UI topology still renders cleanly
        nodes = [
            ServiceNodeHealth(
                service=w.service,
                status="HEALTHY",
                error_rate=w.error_rate,
                p95_latency_ms=w.p95_latency_ms,
                cpu_mean_pct=w.cpu_mean_pct,
                mem_mean_pct=w.mem_mean_pct,
                heartbeat_missing=w.heartbeat_missing,
            )
            for w in cur_windows
        ]
        summary_txt = (
            f"Benign burst suppressed on {', '.join(a.service for a in benign)}; all services healthy."
            if benign
            else f"All {len(nodes)} services nominal at window {w_idx}; heavy RCA skipped."
        )
        correlation = CorrelationResult(nodes=nodes, summary=summary_txt)

        target_svc = benign[0].service if benign else (cur_windows[0].service if cur_windows else "cluster")
        prediction = FailurePrediction(
            incident_id=f"{state['case_id']}-w{w_idx:04d}-{target_svc}",
            target_service=target_svc,
            affected_services=[],
            failure_probability=0.05 if not benign else 0.12,
            risk_level="Low",
            ttf_minutes=None,
            ttf_metric=None,
            risk_pattern="benign_batch_burst" if benign else "nominal",
            model_variant="fast_path_nominal",
            shap_drivers=[],
            explanation=summary_txt,
        )

        # Emit RB-BENIGN inspect_only action if benign burst was suppressed; empty otherwise
        remediations = (
            self.advisor_agent.recommend(
                case_id=state["case_id"],
                window_index=w_idx,
                anomalies=cur_anomalies,
                correlation=correlation,
                prediction=prediction,
                recent_logs=state.get("recent_logs", []),
                max_actions=1,
            )
            if benign
            else []
        )

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        trace = list(state.get("agent_trace", []))
        trace.extend(
            [
                AgentTraceStep(
                    agent_name="Agent 3: CorrelationAgent",
                    status="skipped",
                    latency_ms=0.0,
                    summary="Skipped heavy causal RCA on nominal/benign window.",
                ),
                AgentTraceStep(
                    agent_name="Agent 4: PredictorAgent",
                    status="skipped",
                    latency_ms=0.0,
                    summary="Skipped LightGBM TreeSHAP inference on nominal/benign window.",
                ),
                AgentTraceStep(
                    agent_name="Agent 5: AdvisorAgent",
                    status="ok" if benign else "skipped",
                    latency_ms=elapsed_ms if benign else 0.0,
                    summary=(
                        "Issued benign-burst inspect_only observation card (RB-BENIGN)."
                        if benign
                        else "Skipped remediation retrieval on nominal window."
                    ),
                ),
            ]
        )
        return {
            "correlation": correlation,
            "prediction": prediction,
            "remediations": remediations,
            "agent_trace": trace,
        }

    def _node_correlate_rca(self, state: PipelineState) -> PipelineState:
        t0 = time.perf_counter()
        entry = state["case_entry"]
        w_idx = state["window_index"]
        correlation = self.correlation_agent.correlate(
            windows_df=entry.windows_df,
            findings=entry.all_findings,
            current_window_index=w_idx,
            service_edges=entry.edges,
            recent_logs=state.get("recent_logs", []),
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        trace = list(state.get("agent_trace", []))
        trace.append(
            AgentTraceStep(
                agent_name="Agent 3: CorrelationAgent",
                status="ok",
                latency_ms=elapsed_ms,
                summary=correlation.summary,
                metadata={"root_cause": correlation.root_cause_service},
            )
        )
        return {"correlation": correlation, "agent_trace": trace}

    def _node_predict_failure(self, state: PipelineState) -> PipelineState:
        t0 = time.perf_counter()
        entry = state["case_entry"]
        w_idx = state["window_index"]
        prediction = self.predictor_agent.predict_incident(
            case_id=state["case_id"],
            windows_df=entry.windows_df,
            findings=entry.all_findings,
            correlation=state["correlation"],
            current_window_index=w_idx,
            correlation_agent=self.correlation_agent,
            service_edges=entry.edges,
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        trace = list(state.get("agent_trace", []))
        trace.append(
            AgentTraceStep(
                agent_name="Agent 4: PredictorAgent",
                status="ok" if prediction.model_variant == "lightgbm" else "fallback",
                latency_ms=elapsed_ms,
                summary=(
                    f"{prediction.risk_level} ({prediction.failure_probability:.0%}) on "
                    f"{prediction.target_service} [{prediction.model_variant}]."
                ),
                metadata={"risk_level": prediction.risk_level, "ttf_minutes": prediction.ttf_minutes},
            )
        )
        return {"prediction": prediction, "agent_trace": trace}

    def _node_recommend_actions(self, state: PipelineState) -> PipelineState:
        t0 = time.perf_counter()
        remediations = self.advisor_agent.recommend(
            case_id=state["case_id"],
            window_index=state["window_index"],
            anomalies=state.get("current_anomalies", []),
            correlation=state["correlation"],
            prediction=state.get("prediction"),
            recent_logs=state.get("recent_logs", []),
            max_actions=2,
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        trace = list(state.get("agent_trace", []))
        trace.append(
            AgentTraceStep(
                agent_name="Agent 5: AdvisorAgent",
                status="ok",
                latency_ms=elapsed_ms,
                summary=f"Retrieved {len(remediations)} grounded runbook remediation action(s).",
            )
        )
        return {"remediations": remediations, "agent_trace": trace}

    def _node_validate_safety(self, state: PipelineState) -> PipelineState:
        t0 = time.perf_counter()
        fallback_ids: list[str] = [ev.log_id for ev in state.get("recent_logs", [])[:6]]
        for a in state.get("current_anomalies", []):
            fallback_ids.extend(a.evidence_log_ids[:2])

        validated, stats = self.safety_validator.validate(
            case_id=state["case_id"],
            window_index=state["window_index"],
            actions=state.get("remediations", []),
            fallback_log_ids=fallback_ids,
            confidence_clamp=state.get("safety_confidence_clamp"),
            restart_cooldown_minutes=state.get("restart_cooldown_minutes"),
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        trace = list(state.get("agent_trace", []))
        trace.append(
            AgentTraceStep(
                agent_name="Guardrail: SafetyValidator",
                status="ok",
                latency_ms=elapsed_ms,
                summary=(
                    f"approved={stats['approved']}, clamped={stats['clamped']}, "
                    f"blocked={stats['blocked']}, stripped_citations={stats['stripped_citations']}."
                ),
                metadata=stats,
            )
        )
        return {
            "remediations": validated,
            "safety_stats": stats,
            "agent_trace": trace,
        }

    # ------------------------------------------------------------------
    # LangGraph Compilation & Sequential Fallback
    # ------------------------------------------------------------------

    def _build_langgraph(self) -> Any:
        try:
            from langgraph.graph import END, START, StateGraph

            graph = StateGraph(PipelineState)
            graph.add_node("load_window", self._node_load_window)
            graph.add_node("detect_anomaly", self._node_detect_anomaly)
            graph.add_node("nominal_summary", self._node_nominal_summary)
            graph.add_node("correlate_rca", self._node_correlate_rca)
            graph.add_node("predict_failure", self._node_predict_failure)
            graph.add_node("recommend_actions", self._node_recommend_actions)
            graph.add_node("validate_safety", self._node_validate_safety)

            graph.add_edge(START, "load_window")
            graph.add_edge("load_window", "detect_anomaly")
            graph.add_conditional_edges(
                "detect_anomaly",
                self._route_after_anomaly,
                {
                    "incident": "correlate_rca",
                    "nominal": "nominal_summary",
                },
            )
            graph.add_edge("correlate_rca", "predict_failure")
            graph.add_edge("predict_failure", "recommend_actions")
            graph.add_edge("recommend_actions", "validate_safety")
            graph.add_edge("nominal_summary", "validate_safety")
            graph.add_edge("validate_safety", END)
            return graph.compile()
        except Exception as exc:
            logger.warning("Failed to compile LangGraph StateGraph (%s); will use sequential fallback.", exc)
            return None

    def _run_sequential_fallback(self, state: PipelineState) -> PipelineState:
        cur: PipelineState = dict(state)
        cur.update(self._node_load_window(cur))
        cur.update(self._node_detect_anomaly(cur))
        if self._route_after_anomaly(cur) == "incident":
            cur.update(self._node_correlate_rca(cur))
            cur.update(self._node_predict_failure(cur))
            cur.update(self._node_recommend_actions(cur))
        else:
            cur.update(self._node_nominal_summary(cur))
        cur.update(self._node_validate_safety(cur))
        return cur

    # ------------------------------------------------------------------
    # Stateless Public Execution API
    # ------------------------------------------------------------------

    def run_window(
        self,
        case_id: str,
        window_index: int,
        air_gap_mode: bool | None = None,
        safety_confidence_clamp: float | None = None,
        restart_cooldown_minutes: int | None = None,
    ) -> IncidentSnapshot:
        """Execute the stateless 5-agent + SafetyValidator pipeline at `(case_id, window_index)`."""
        t0 = time.perf_counter()
        entry = self.get_case_entry(case_id)
        total_windows = max(entry.summary.total_windows, 1)
        clamped_w = max(0, min(int(window_index), total_windows - 1))

        init_state: PipelineState = {
            "case_id": case_id,
            "window_index": clamped_w,
            "air_gap_mode": self.settings.air_gap_mode if air_gap_mode is None else bool(air_gap_mode),
            "safety_confidence_clamp": (
                self.settings.safety_confidence_clamp
                if safety_confidence_clamp is None
                else float(safety_confidence_clamp)
            ),
            "restart_cooldown_minutes": (
                self.settings.restart_cooldown_minutes
                if restart_cooldown_minutes is None
                else int(restart_cooldown_minutes)
            ),
            "case_entry": entry,
            "agent_trace": [],
        }

        if self._compiled_graph is not None:
            try:
                final_state: PipelineState = self._compiled_graph.invoke(init_state)
            except Exception as exc:
                logger.warning("LangGraph invocation failed (%s); falling back to sequential runner.", exc)
                final_state = self._run_sequential_fallback(init_state)
        else:
            final_state = self._run_sequential_fallback(init_state)

        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        trace = final_state.get("agent_trace", [])
        s_stats = final_state.get("safety_stats", {})
        self.telemetry.record_pipeline_run(
            total_latency_ms=total_ms,
            agent_trace=trace,
            clamped_count=int(s_stats.get("clamped", 0)),
            blocked_count=int(s_stats.get("blocked", 0)),
        )

        cur_windows = final_state.get("current_windows", [])
        w_start = cur_windows[0].window_start if cur_windows else None
        w_end = cur_windows[0].window_end if cur_windows else None

        return IncidentSnapshot(
            case_id=case_id,
            window_index=clamped_w,
            total_windows=entry.summary.total_windows,
            window_start=w_start,
            window_end=w_end,
            windows=cur_windows,
            anomalies=final_state.get("current_anomalies", []),
            correlation=final_state.get("correlation", CorrelationResult()),
            prediction=final_state.get("prediction"),
            remediations=final_state.get("remediations", []),
            recent_logs=final_state.get("recent_logs", []),
            agent_trace=trace,
            total_latency_ms=total_ms,
        )

    def answer_advisor_query(
        self,
        request: AdvisorQueryRequest,
        air_gap_mode: bool | None = None,
        ollama_model: str | None = None,
        ollama_timeout_seconds: float | None = None,
    ) -> AdvisorQueryResponse:
        """Compute stateless snapshot at `request.window_index` and answer NL query via Agent 5."""
        entry = self.get_case_entry(request.case_id)
        resolved_w = (
            request.window_index
            if request.window_index is not None
            else (
                entry.summary.failure_window_index
                if entry.summary.failure_window_index is not None
                else max(0, entry.summary.total_windows - 1)
            )
        )
        snapshot = self.run_window(
            case_id=request.case_id,
            window_index=resolved_w,
            air_gap_mode=air_gap_mode,
        )
        return self.advisor_agent.answer_query(
            request=request,
            snapshot=snapshot,
            air_gap_mode=air_gap_mode,
            ollama_model=ollama_model,
            ollama_timeout_seconds=ollama_timeout_seconds,
        )
