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

import json
import logging
import math
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, TypedDict

import pandas as pd

from backend.agents.advisor import AdvisorAgent
from backend.agents.anomaly import AnomalyAgent
from backend.agents.correlation import CorrelationAgent
from backend.agents.predictor import PredictorAgent
from backend.agents.safety import SafetyValidator
from backend.agents.specs import AGENT_ROLES
from backend.config import Settings, get_settings
from backend.ingest.features import dataframe_to_telemetry_windows
from backend.ingest.store import LogPulseStore
from backend.schemas import (
    AdvisorQueryRequest,
    AdvisorQueryResponse,
    AgentTraceStep,
    AnomalyFinding,
    CaseSummary,
    CausalEdge,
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
    findings_df: pd.DataFrame | None = None

    def findings_in_range(self, start_w: int, end_w: int) -> list[AnomalyFinding]:
        """Return `AnomalyFinding` objects for `[start_w, end_w]`, materializing lazily for massive cases."""
        if self.findings_df is None:
            return [f for f in self.all_findings if start_w <= f.window_index <= end_w]

        sub_f = self.findings_df[
            (self.findings_df["window_index"] >= start_w) & (self.findings_df["window_index"] <= end_w)
        ]
        if sub_f.empty:
            return []
        sub_w = self.windows_df[
            (self.windows_df["window_index"] >= start_w) & (self.windows_df["window_index"] <= end_w)
        ]
        merged = sub_f.merge(
            sub_w[
                [
                    "window_index",
                    "service",
                    "error_rate",
                    "error_count",
                    "p95_latency_ms",
                    "cpu_mean_pct",
                    "mem_mean_pct",
                    "log_volume",
                    "heartbeat_missing",
                    "consecutive_silent_mins",
                    "sample_log_ids",
                ]
            ],
            on=["window_index", "service"],
            how="left",
        )
        out: list[AnomalyFinding] = []
        for r in merged.itertuples(index=False):
            score = float(r.anomaly_score)
            is_anom = bool(r.is_anomalous)
            early_w = bool(r.early_warning)
            err_rate = float(r.error_rate) if pd.notna(r.error_rate) else 0.0
            err_cnt = int(r.error_count) if pd.notna(r.error_count) else 0
            hb_miss = bool(r.heartbeat_missing) if pd.notna(r.heartbeat_missing) else False
            sil_mins = int(r.consecutive_silent_mins) if pd.notna(r.consecutive_silent_mins) else 0
            c1 = float(r.ch1_metric_score)
            c2 = float(r.ch2_iforest_score)
            c3 = float(r.ch3_sequence_score)
            if not is_anom and not early_w:
                cat = "NORMAL"
                summ = f"{r.service} nominal (score={score:.2f})"
            elif hb_miss and sil_mins >= 1:
                cat = "HEARTBEAT_SILENCE"
                summ = f"Anomaly (HEARTBEAT_SILENCE) on {r.service}: silent={sil_mins}m"
            elif err_rate >= 0.05 or err_cnt >= 3:
                cat = "ERROR_SPIKE"
                summ = f"{'Anomaly' if is_anom else 'Early warning'} (ERROR_SPIKE) on {r.service}: error_rate={err_rate:.2%}"
            elif c3 >= max(c1, c2) and c3 >= 0.45:
                cat = "SEQUENCE_ANOMALY"
                summ = f"{'Anomaly' if is_anom else 'Early warning'} (SEQUENCE_ANOMALY) on {r.service}: ch3={c3:.2f}"
            else:
                cat = "METRIC_DRIFT"
                summ = f"{'Anomaly' if is_anom else 'Early warning'} (METRIC_DRIFT) on {r.service}: ch1={c1:.2f}, ch2={c2:.2f}"

            raw_sids = getattr(r, "sample_log_ids", "[]")
            if isinstance(raw_sids, str):
                try:
                    ev_ids = json.loads(raw_sids)
                except json.JSONDecodeError:
                    ev_ids = []
            elif isinstance(raw_sids, list):
                ev_ids = [str(x) for x in raw_sids]
            else:
                ev_ids = []

            def _opt_num(val: Any) -> float | None:
                if val is None or pd.isna(val):
                    return None
                fv = float(val)
                return None if math.isnan(fv) else fv

            out.append(
                AnomalyFinding(
                    window_index=int(r.window_index),
                    service=str(r.service),
                    anomaly_score=score,
                    channel_scores={
                        "ch1_metric_silence": c1,
                        "ch2_iforest": c2,
                        "ch3_markov_sequence": c3,
                    },
                    baseline_triggered=False,
                    is_anomalous=is_anom,
                    category=cat,  # type: ignore[arg-type]
                    early_warning=early_w,
                    summary=summ,
                    evidence_log_ids=ev_ids,
                    metric_evidence={
                        "error_rate": err_rate,
                        "p95_latency_ms": _opt_num(r.p95_latency_ms),
                        "cpu_mean_pct": _opt_num(r.cpu_mean_pct),
                        "mem_mean_pct": _opt_num(r.mem_mean_pct),
                        "log_volume": float(r.log_volume) if pd.notna(r.log_volume) else 0.0,
                        "consecutive_silent_mins": float(sil_mins),
                    },
                )
            )
        out.sort(key=lambda f: (f.window_index, f.service))
        return out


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
        self._case_cache: OrderedDict[str, CaseCacheEntry] = OrderedDict()
        self._max_heavy_cached: int = 4
        self._compiled_graph: Any = self._build_langgraph()

    def _load_anomaly_models(self) -> dict[str, AnomalyAgent]:
        loaded: dict[str, AnomalyAgent] = {}
        for key, fname in [
            ("aiops", "anomaly_aiops.joblib"),
            ("openstack", "anomaly_openstack.joblib"),
            ("bgl", "anomaly_bgl.joblib"),
            ("hdfs", "anomaly_hdfs.joblib"),
            ("hadoop", "anomaly_hadoop.joblib"),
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
        if case_id.startswith("bgl_") and "bgl" in self._anomaly_models:
            return self._anomaly_models["bgl"]
        if case_id.startswith("hdfs_") and "hdfs" in self._anomaly_models:
            return self._anomaly_models["hdfs"]
        if case_id.startswith("hadoop_") and "hadoop" in self._anomaly_models:
            return self._anomaly_models["hadoop"]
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
                self._case_cache.move_to_end(case_id)
                return cached

        summary = self.store.get_case(case_id)
        if summary is None:
            raise KeyError(f"Unknown case_id: '{case_id}'")

        p_dir = self._find_case_parquet_dir(case_id)
        if p_dir is not None:
            windows_df = pd.read_parquet(p_dir / "telemetry_windows.parquet")
            sess_path = p_dir / "entity_sessions.parquet"
            # Skip retaining multi-hundred-MB raw entity sessions (e.g. 575k HDFS blocks) in RAM
            sessions_df = (
                pd.read_parquet(sess_path)
                if (sess_path.exists() and sess_path.stat().st_size <= 2_000_000)
                else None
            )
        else:
            win_objs = self.store.get_telemetry_windows(case_id)
            windows_df = pd.DataFrame([w.model_dump() for w in win_objs])
            sessions_df = None

        edges = self.store.get_service_edges(case_id)
        anom_agent = self._select_anomaly_agent(case_id)
        if len(windows_df) > 25_000:
            # Keep compact vectorized DataFrame for 274k-row BGL to stay well inside 512 MB RAM
            findings_df = anom_agent.score_windows_frame(windows_df, sessions_df=sessions_df)
            all_findings: list[AnomalyFinding] = []
        else:
            findings_df = None
            all_findings = anom_agent.score_windows(windows_df, sessions_df=sessions_df)

        entry = CaseCacheEntry(
            summary=summary,
            windows_df=windows_df,
            edges=edges,
            sessions_df=sessions_df,
            all_findings=all_findings,
            findings_df=findings_df,
        )
        with self._cache_lock:
            self._case_cache[case_id] = entry
            self._case_cache.move_to_end(case_id)
            # Evict oldest non-scenario heavy real cases if cache exceeds edge budget
            heavy_keys = [k for k in self._case_cache if not k.startswith("scenario_")]
            while len(heavy_keys) > self._max_heavy_cached:
                evict_k = heavy_keys.pop(0)
                self._case_cache.pop(evict_k, None)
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
        sample_ids = [ev.log_id for ev in recent_logs[:3]]
        unique_templates = len({ev.template_id for ev in recent_logs if ev.template_id})
        trace = list(state.get("agent_trace", []))
        trace.append(
            AgentTraceStep(
                agent_name="Agent 1: ParserAgent",
                agent_id="parser_agent",
                role=AGENT_ROLES["parser_agent"],
                status="ok",
                latency_ms=elapsed_ms,
                llm_used="deterministic:drain3+sqlite_wal",
                summary=f"Loaded {len(current_windows)} service window(s) and {len(recent_logs)} recent log(s) at w={w_idx}.",
                tools_invoked=["drain3_template_miner", "dense_window_aggregator", "sqlite_wal_log_store"],
                evidence_produced=[
                    f"{len(current_windows)} dense 1m telemetry window(s)",
                    f"{unique_templates} Drain3 template(s) in {len(recent_logs)} recent log(s)",
                    *(f"log_id:{lid}" for lid in sample_ids),
                ],
                validation_checks=[
                    "Zero label columns read into features",
                    "SQLite WAL temporal range bound [window_start, window_end]",
                ],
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
        recent_slice = entry.findings_in_range(max(0, w_idx - 3), w_idx)
        current_anomalies = [f for f in recent_slice if f.window_index == w_idx]
        recent_confirmed = any(f.is_anomalous for f in recent_slice)
        # Elevate to full RCA/Predictor path if current window is anomalous/early-warning
        # OR a confirmed anomaly occurred in the immediately preceding 3-minute incident window.
        elevated = any(f.is_anomalous or f.early_warning for f in current_anomalies) or recent_confirmed
        n_anom = sum(1 for f in current_anomalies if f.is_anomalous)
        n_warn = sum(1 for f in current_anomalies if f.early_warning)
        n_suppressed = sum(1 for f in current_anomalies if f.category == "BENIGN_SPIKE_SUPPRESSED")

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        top_finding = max(current_anomalies, key=lambda f: f.anomaly_score) if current_anomalies else None
        anom_evidence: list[str] = []
        if top_finding is not None:
            anom_evidence.append(
                f"top={top_finding.service} ({top_finding.category}, score={top_finding.anomaly_score:.2f})"
            )
            ch = top_finding.channel_scores
            if ch:
                anom_evidence.append(
                    f"channels: ch1={ch.get('ch1_metric_silence', 0.0):.2f}, "
                    f"ch2={ch.get('ch2_iforest', 0.0):.2f}, ch3={ch.get('ch3_markov_sequence', 0.0):.2f}"
                )
        if n_suppressed > 0:
            anom_evidence.append(f"benign_burst_suppressed={n_suppressed} service(s)")

        trace = list(state.get("agent_trace", []))
        trace.append(
            AgentTraceStep(
                agent_name="Agent 2: AnomalyAgent",
                agent_id="anomaly_agent",
                role=AGENT_ROLES["anomaly_agent"],
                status="ok",
                latency_ms=elapsed_ms,
                llm_used="deterministic:mad+iforest+markov",
                summary=(
                    f"anomalous={n_anom}, early_warning={n_warn}, benign_suppressed={n_suppressed} "
                    f"-> route={'incident' if elevated else 'nominal'}."
                ),
                tools_invoked=[
                    "ch1_past_only_mad_and_silence",
                    "ch2_excess_iforest_benign_gate",
                    "ch3_order1_markov_sequence",
                    "langgraph_conditional_router",
                ],
                evidence_produced=anom_evidence or ["All services within calibrated past-only envelope"],
                validation_checks=[
                    "Strictly past-only rolling baseline (0 future leakage)",
                    "Benign-Burst Gate evaluated before escalation",
                    f"Conditional LangGraph route={'incident' if elevated else 'nominal'}",
                ],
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

        # Build lightweight healthy service nodes enriched from topology metadata
        topo_meta = self.correlation_agent.topology_meta
        nodes = [
            ServiceNodeHealth(
                service=w.service,
                status="HEALTHY",
                tier=int(topo_meta.get(w.service, {}).get("tier", 2)),
                environment=str(topo_meta.get(w.service, {}).get("environment", "prod")),
                version=str(topo_meta.get(w.service, {}).get("version", "unknown")),
                error_rate=w.error_rate,
                p95_latency_ms=w.p95_latency_ms,
                cpu_mean_pct=w.cpu_mean_pct,
                mem_mean_pct=w.mem_mean_pct,
                heartbeat_missing=w.heartbeat_missing,
            )
            for w in cur_windows
        ]

        # Populate passive structural edges so ReactFlow topology stays connected on nominal/benign windows
        services = [w.service for w in cur_windows]
        service_set = set(services)
        g = self.correlation_agent.build_propagation_graph(services, service_edges=entry.edges)
        causal_edges: list[CausalEdge] = []
        for u, v, data in g.edges(data=True):
            if u not in service_set or v not in service_set:
                continue
            edge_src = str(data.get("edge_source", "topology"))
            calls = int(data.get("call_count", 0))
            ev_parts = [f"source={edge_src}"]
            if calls > 0:
                ev_parts.append(f"calls={calls}")
            causal_edges.append(
                CausalEdge(
                    source=u,
                    target=v,
                    weight=round(float(data.get("weight", 1.0)), 3),
                    lag_minutes=0.0,
                    shared_traces=0,
                    edge_source=edge_src if edge_src in {"trace", "topology", "temporal", "hybrid"} else "topology",
                    evidence=", ".join(ev_parts),
                )
            )

        summary_txt = (
            f"Benign burst suppressed on {', '.join(a.service for a in benign)}; all services healthy."
            if benign
            else f"All {len(nodes)} services nominal at window {w_idx}; heavy RCA skipped."
        )
        correlation = CorrelationResult(nodes=nodes, causal_edges=causal_edges, summary=summary_txt)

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
                    agent_id="correlation_agent",
                    role=AGENT_ROLES["correlation_agent"],
                    status="skipped",
                    latency_ms=0.0,
                    llm_used="deterministic:networkx_dag (fast-path)",
                    summary="Skipped heavy causal RCA on nominal/benign window.",
                    tools_invoked=["topology_metadata_enricher"],
                    evidence_produced=[f"{len(nodes)} healthy nodes, {len(causal_edges)} passive structural edge(s)"],
                    validation_checks=["Conditional fast-path preserved topology continuity"],
                ),
                AgentTraceStep(
                    agent_name="Agent 4: PredictorAgent",
                    agent_id="predictor_agent",
                    role=AGENT_ROLES["predictor_agent"],
                    status="skipped",
                    latency_ms=0.0,
                    llm_used="deterministic:fast_path_nominal",
                    summary="Skipped LightGBM TreeSHAP inference on nominal/benign window.",
                    tools_invoked=[],
                    evidence_produced=[f"risk_level=Low, pattern={prediction.risk_pattern}"],
                    validation_checks=["Fast-path bypass saves CPU on nominal windows"],
                ),
                AgentTraceStep(
                    agent_name="Agent 5: AdvisorAgent",
                    agent_id="advisor_agent",
                    role=AGENT_ROLES["advisor_agent"],
                    status="ok" if benign else "skipped",
                    latency_ms=elapsed_ms if benign else 0.0,
                    llm_used="deterministic:rrf_runbooks" if benign else "skipped",
                    summary=(
                        "Issued benign-burst inspect_only observation card (RB-BENIGN)."
                        if benign
                        else "Skipped remediation retrieval on nominal window."
                    ),
                    tools_invoked=["hybrid_bm25_tfidf_rrf_runbooks"] if benign else [],
                    evidence_produced=(
                        [f"runbook={remediations[0].runbook_id} (inspect_only)"]
                        if benign and remediations
                        else ["No remediation required on nominal window"]
                    ),
                    validation_checks=(
                        ["Benign surge mapped to non-intrusive inspect_only playbook"]
                        if benign
                        else ["Zero false-alarm remediation emitted"]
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
        if entry.findings_df is not None:
            start_w = max(0, w_idx - 30)
            win_slice = entry.windows_df[
                (entry.windows_df["window_index"] >= start_w) & (entry.windows_df["window_index"] <= w_idx)
            ]
            find_slice = entry.findings_in_range(start_w, w_idx)
        else:
            win_slice = entry.windows_df
            find_slice = entry.all_findings

        correlation = self.correlation_agent.correlate(
            windows_df=win_slice,
            findings=find_slice,
            current_window_index=w_idx,
            service_edges=entry.edges,
            recent_logs=state.get("recent_logs", []),
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        corr_evidence: list[str] = []
        if correlation.root_cause_service:
            corr_evidence.append(
                f"root_cause={correlation.root_cause_service} ({correlation.root_cause_confidence:.0%} conf)"
            )
        if correlation.propagation_path:
            corr_evidence.append(f"path={' -> '.join(correlation.propagation_path[:4])}")
        corr_evidence.append(
            f"{len(correlation.causal_edges)} causal edge(s), {len(correlation.timeline)} timeline event(s)"
        )
        trace = list(state.get("agent_trace", []))
        trace.append(
            AgentTraceStep(
                agent_name="Agent 3: CorrelationAgent",
                agent_id="correlation_agent",
                role=AGENT_ROLES["correlation_agent"],
                status="ok",
                latency_ms=elapsed_ms,
                llm_used="deterministic:networkx_dag",
                summary=correlation.summary,
                tools_invoked=[
                    "networkx_causal_dag_builder",
                    "topology_metadata_enricher",
                    "temporal_lead_lag_scorer",
                    "incident_timeline_builder",
                ],
                evidence_produced=corr_evidence,
                validation_checks=[
                    "YAML env/version/tier metadata enriched on all nodes",
                    "Chronological timeline scoped to active incident [w-12..w]",
                ],
                metadata={"root_cause": correlation.root_cause_service},
            )
        )
        return {"correlation": correlation, "agent_trace": trace}

    def _node_predict_failure(self, state: PipelineState) -> PipelineState:
        t0 = time.perf_counter()
        entry = state["case_entry"]
        w_idx = state["window_index"]
        if entry.findings_df is not None:
            start_w = max(0, w_idx - 30)
            win_slice = entry.windows_df[
                (entry.windows_df["window_index"] >= start_w) & (entry.windows_df["window_index"] <= w_idx)
            ]
            find_slice = entry.findings_in_range(start_w, w_idx)
        else:
            win_slice = entry.windows_df
            find_slice = entry.all_findings

        prediction = self.predictor_agent.predict_incident(
            case_id=state["case_id"],
            windows_df=win_slice,
            findings=find_slice,
            correlation=state["correlation"],
            current_window_index=w_idx,
            correlation_agent=self.correlation_agent,
            service_edges=entry.edges,
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        pred_evidence: list[str] = [
            f"risk={prediction.risk_level} ({prediction.failure_probability:.0%}) on {prediction.target_service}",
            f"pattern={prediction.risk_pattern}",
        ]
        if prediction.ttf_minutes is not None:
            pred_evidence.append(f"TTF~{prediction.ttf_minutes:.1f}m ({prediction.ttf_metric})")
        if prediction.shap_drivers:
            top_sh = ", ".join(f"{d.display_name}:{d.shap_impact:+.2f}" for d in prediction.shap_drivers[:2])
            pred_evidence.append(f"TreeSHAP: {top_sh}")
        trace = list(state.get("agent_trace", []))
        trace.append(
            AgentTraceStep(
                agent_name="Agent 4: PredictorAgent",
                agent_id="predictor_agent",
                role=AGENT_ROLES["predictor_agent"],
                status="ok" if prediction.model_variant == "lightgbm" else "fallback",
                latency_ms=elapsed_ms,
                llm_used=f"deterministic:{prediction.model_variant}+treeshaP+holt_ttf",
                summary=(
                    f"{prediction.risk_level} ({prediction.failure_probability:.0%}) on "
                    f"{prediction.target_service} [{prediction.model_variant}]."
                ),
                tools_invoked=[
                    "sha256_model_integrity_verifier",
                    "monotone_lightgbm_classifier",
                    "exact_native_treeshaP",
                    "damped_holt_ttf_forecaster",
                ],
                evidence_produced=pred_evidence,
                validation_checks=[
                    f"Model integrity verified ({prediction.model_variant})",
                    "Monotone constraints enforced (+1 on risk-increasing signals)",
                    f"Exact native TreeSHAP computed ({len(prediction.shap_drivers)} driver(s))",
                ],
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
        use_air_gap = bool(state.get("air_gap_mode", self.settings.air_gap_mode))
        adv_evidence = [
            f"{r.runbook_id or 'custom'}: {r.action_type} on {r.target_service} (conf={r.confidence:.0%})"
            for r in remediations[:2]
        ]
        trace = list(state.get("agent_trace", []))
        trace.append(
            AgentTraceStep(
                agent_name="Agent 5: AdvisorAgent",
                agent_id="advisor_agent",
                role=AGENT_ROLES["advisor_agent"],
                status="ok",
                latency_ms=elapsed_ms,
                llm_used=(
                    f"hybrid:rrf_runbooks + offline_fallback (AIR_GAP)"
                    if use_air_gap
                    else f"hybrid:rrf_runbooks + ollama/{self.settings.ollama_model} (NL Q&A)"
                ),
                summary=f"Retrieved {len(remediations)} grounded runbook remediation action(s).",
                tools_invoked=["hybrid_bm25_tfidf_rrf_runbooks"],
                evidence_produced=adv_evidence or ["No remediation actions matched"],
                validation_checks=[
                    "Active-value TreeSHAP enrichment applied to runbook query",
                    "Candidate cited_log_ids attached for SafetyValidator audit",
                ],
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
            record_execution=False,
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        verified_cite_count = sum(len(a.cited_log_ids) for a in validated)
        safety_evidence = [
            f"{a.action_type}({a.target_service}) -> {a.safety_status}"
            for a in validated[:3]
        ]
        trace = list(state.get("agent_trace", []))
        trace.append(
            AgentTraceStep(
                agent_name="Guardrail: SafetyValidator",
                agent_id="safety_validator_agent",
                role=AGENT_ROLES["safety_validator_agent"],
                status="ok",
                latency_ms=elapsed_ms,
                llm_used="deterministic:safety_policy_engine",
                summary=(
                    f"approved={stats['approved']}, clamped={stats['clamped']}, "
                    f"blocked={stats['blocked']}, stripped_citations={stats['stripped_citations']}."
                ),
                tools_invoked=[
                    "sqlite_citation_verifier",
                    "action_allowlist_and_destructive_blocker",
                    "tier0_blast_radius_and_confidence_clamper",
                    "restart_antiflapping_cooldown",
                ],
                evidence_produced=safety_evidence or ["0 actions to audit on nominal window"],
                validation_checks=[
                    f"SQLite citation audit: {verified_cite_count} verified, {stats['stripped_citations']} stripped",
                    "7-action allowlist & destructive token filter enforced",
                    f"Tier-0 & confidence>={state.get('safety_confidence_clamp', self.settings.safety_confidence_clamp):.2f} clamp checked",
                    "Stateless playback mode (record_execution=False)",
                ],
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
