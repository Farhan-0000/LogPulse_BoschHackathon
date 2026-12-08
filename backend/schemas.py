"""Shared Pydantic v2 data contracts across Phases 1–5 of LogPulse."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

SeverityLevel = Literal["DEBUG", "INFO", "WARN", "ERROR", "FATAL"]
AnomalyCategory = Literal[
    "NORMAL",
    "BENIGN_SPIKE_SUPPRESSED",
    "METRIC_DRIFT",
    "ERROR_SPIKE",
    "LATENCY_SPIKE",
    "HEARTBEAT_SILENCE",
    "SEQUENCE_ANOMALY",
]
RiskLevel = Literal["High", "Medium", "Low"]
SafetyStatus = Literal["APPROVED", "CLAMPED_HUMAN_APPROVAL", "BLOCKED"]
CaseKind = Literal["scenario", "real", "upload"]


class NormalizedLogEvent(BaseModel):
    """Canonical log record produced by Agent 1 (Drain3 parser)."""

    log_id: str
    case_id: str
    timestamp: datetime
    service: str
    component: str = "unknown"
    severity: SeverityLevel = "INFO"
    error_code: str | None = None
    template_id: str
    template_text: str
    raw_message: str
    trace_id: str | None = None
    entity_id: str | None = None
    latency_ms: float | None = None
    cpu_pct: float | None = None
    mem_pct: float | None = None


class TelemetryWindow(BaseModel):
    """Dense 1-minute per-service aggregated telemetry and log window."""

    window_index: int
    window_start: datetime
    window_end: datetime
    service: str
    log_volume: int = 0
    error_count: int = 0
    warn_count: int = 0
    timeout_or_restart_count: int = 0
    error_rate: float = 0.0
    warn_rate: float = 0.0
    p95_latency_ms: float | None = None
    cpu_mean_pct: float | None = None
    mem_mean_pct: float | None = None
    template_entropy: float = 0.0
    unseen_template_count: int = 0
    heartbeat_missing: bool = False
    consecutive_silent_mins: int = 0
    sample_log_ids: list[str] = Field(default_factory=list)


class AnomalyFinding(BaseModel):
    """Per-(window, service) output produced by Agent 2 (AnomalyAgent)."""

    window_index: int
    service: str
    anomaly_score: float = Field(ge=0.0, le=1.0)
    channel_scores: dict[str, float] = Field(default_factory=dict)
    baseline_triggered: bool = False
    is_anomalous: bool = False
    category: AnomalyCategory = "NORMAL"
    early_warning: bool = False
    summary: str = ""
    evidence_log_ids: list[str] = Field(default_factory=list)
    metric_evidence: dict[str, float | None] = Field(default_factory=dict)


class ServiceNodeHealth(BaseModel):
    """Service node metadata and health state in the Causal RCA DAG."""

    service: str
    status: Literal["HEALTHY", "DEGRADED", "CRITICAL", "SILENT"] = "HEALTHY"
    tier: int = 2
    environment: str = "prod"
    version: str = "unknown"
    anomaly_score: float = 0.0
    is_root_cause: bool = False
    error_rate: float = 0.0
    p95_latency_ms: float | None = None
    cpu_mean_pct: float | None = None
    mem_mean_pct: float | None = None
    heartbeat_missing: bool = False
    first_anomaly_window: int | None = None


class CausalEdge(BaseModel):
    """Directed edge in the cross-service causal dependency graph."""

    source: str
    target: str
    weight: float = 1.0
    lag_minutes: float = 0.0
    shared_traces: int = 0
    edge_source: Literal["trace", "topology", "temporal", "hybrid"] = "topology"
    evidence: str = ""


class TimelineEvent(BaseModel):
    """Chronological cross-service incident event for correlation swimlanes."""

    window_index: int
    timestamp: datetime
    service: str
    event_type: str
    severity: SeverityLevel = "INFO"
    summary: str
    log_ids: list[str] = Field(default_factory=list)


class CorrelationResult(BaseModel):
    """Cross-service RCA graph and timeline output from Agent 3 (CorrelationAgent)."""

    root_cause_service: str | None = None
    root_cause_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    affected_services: list[str] = Field(default_factory=list)
    propagation_path: list[str] = Field(default_factory=list)
    nodes: list[ServiceNodeHealth] = Field(default_factory=list)
    causal_edges: list[CausalEdge] = Field(default_factory=list)
    timeline: list[TimelineEvent] = Field(default_factory=list)
    summary: str = ""


class ShapDriver(BaseModel):
    """Exact TreeSHAP feature attribution for explainable failure prediction."""

    feature: str
    display_name: str
    value: float | None = None
    shap_impact: float
    group: str | None = None


class ShapGroupImpact(BaseModel):
    """Aggregated exact TreeSHAP attribution for a human-readable feature group."""

    group: str
    total_shap_impact: float
    feature_count: int = 0
    top_features: list[str] = Field(default_factory=list)


class FailurePrediction(BaseModel):
    """Failure probability, risk tier, TTF range, and SHAP attributions from Agent 4."""

    incident_id: str
    target_service: str
    affected_services: list[str] = Field(default_factory=list)
    failure_probability: float = Field(ge=0.0, le=1.0)
    raw_probability: float | None = Field(default=None, ge=0.0, le=1.0)
    risk_level: RiskLevel
    ttf_minutes: float | None = None
    ttf_low_minutes: float | None = None
    ttf_high_minutes: float | None = None
    ttf_metric: str | None = None
    ttf_status: str = "no trend"
    horizon_probabilities: dict[str, float] = Field(default_factory=dict)
    alert_active: bool = False
    risk_pattern: str = "nominal"
    model_variant: str = "lightgbm"
    shap_drivers: list[ShapDriver] = Field(default_factory=list)
    shap_groups: list[ShapGroupImpact] = Field(default_factory=list)
    explanation: str = ""


class RemediationAction(BaseModel):
    """Runbook/advisor remediation action vetted by the deterministic SafetyValidator."""

    action_id: str
    action_type: str
    target_service: str
    title: str
    command_hint: str
    explanation: str
    confidence: float = Field(ge=0.0, le=1.0)
    expected_impact: str
    estimated_recovery_min: int = Field(ge=0)
    cited_log_ids: list[str] = Field(default_factory=list)
    runbook_id: str | None = None
    advisor_source: str = "deterministic_runbook"
    safety_status: SafetyStatus = "APPROVED"
    safety_reason: str = ""


class AgentTraceStep(BaseModel):
    """Per-agent execution trace and latency record."""

    agent_name: str
    status: Literal["ok", "skipped", "fallback", "error"] = "ok"
    latency_ms: float = 0.0
    summary: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class CaseSummary(BaseModel):
    """Metadata describing an indexed scenario, real dataset case, or uploaded log."""

    case_id: str
    title: str
    kind: CaseKind
    dataset_source: str
    description: str
    total_windows: int = Field(ge=0)
    services: list[str] = Field(default_factory=list)
    failure_window_index: int | None = None


class IncidentSnapshot(BaseModel):
    """Full end-to-end 5-agent pipeline snapshot at a specific playback window."""

    case_id: str
    window_index: int
    total_windows: int
    window_start: datetime | None = None
    window_end: datetime | None = None
    windows: list[TelemetryWindow] = Field(default_factory=list)
    anomalies: list[AnomalyFinding] = Field(default_factory=list)
    correlation: CorrelationResult = Field(default_factory=CorrelationResult)
    prediction: FailurePrediction | None = None
    remediations: list[RemediationAction] = Field(default_factory=list)
    recent_logs: list[NormalizedLogEvent] = Field(default_factory=list)
    agent_trace: list[AgentTraceStep] = Field(default_factory=list)
    total_latency_ms: float = 0.0


class TimeSeriesPoint(BaseModel):
    """Single `(window_index, service)` point with strictly past-only rolling baseline."""

    window_index: int
    timestamp: datetime
    service: str
    observed: float | None = None
    baseline: float | None = None
    is_anomalous: bool = False
    heartbeat_missing: bool = False


class TimeSeriesResponse(BaseModel):
    """Case-level time-series telemetry with past-only rolling baseline for UI charts."""

    case_id: str
    metric: str = "error_rate"
    services: list[str] = Field(default_factory=list)
    available_metrics: list[str] = Field(default_factory=list)
    points: list[TimeSeriesPoint] = Field(default_factory=list)


class RiskTimelinePoint(BaseModel):
    """Single window point on the causal failure-risk trajectory."""

    window_index: int
    timestamp: datetime
    service: str
    failure_probability: float = Field(ge=0.0, le=1.0)
    risk_level: RiskLevel = "Low"
    alert_fired: bool = False
    is_anomalous: bool = False


class RiskTimelineResponse(BaseModel):
    """Case-level causal risk-over-time trajectory with fault and early-alert markers."""

    case_id: str
    target_service: str
    fault_window_index: int | None = None
    first_alert_window: int | None = None
    lead_time_minutes: float | None = None
    high_threshold: float = 0.70
    medium_threshold: float = 0.40
    points: list[RiskTimelinePoint] = Field(default_factory=list)


class TopTemplateCount(BaseModel):
    """Aggregated Drain3 template frequency matching a log query."""

    template_id: str
    template_text: str
    count: int


class LogSearchResponse(BaseModel):
    """Filtered normalized log search results with top Drain3 templates."""

    case_id: str
    total: int
    items: list[NormalizedLogEvent] = Field(default_factory=list)
    top_templates: list[TopTemplateCount] = Field(default_factory=list)


class AdvisorQueryRequest(BaseModel):
    """Natural-language operator query to the AI Advisor."""

    case_id: str = ""
    window_index: int | None = Field(default=None, ge=0)
    question: str = Field(min_length=1)
    service: str | None = None


class AdvisorQueryResponse(BaseModel):
    """Grounded response returned by the AI Advisor."""

    case_id: str
    window_index: int
    question: str = ""
    answer: str
    advisor_source: str
    source_tier: Literal["local_ollama", "deterministic_offline"] = "deterministic_offline"
    cited_log_ids: list[str] = Field(default_factory=list)
    matched_runbooks: list[str] = Field(default_factory=list)
    tools_used: list[str] = Field(default_factory=list)
    latency_ms: float = 0.0


class HealthResponse(BaseModel):
    """FastAPI liveness and runtime readiness payload."""

    status: Literal["ok"] = "ok"
    orchestrator: str
    air_gap_mode: bool
    ollama_reachable: bool
    ollama_model: str
    sha256_verified: bool
    cases_loaded: int


class UnifiedEvalReport(BaseModel):
    """Unified benchmark and ablation evaluation report across datasets and models."""

    generated_at: datetime
    datasets: list[str] = Field(default_factory=list)
    models: list[dict[str, Any]] = Field(default_factory=list)
    ablation_summary: dict[str, Any] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)


class SystemTelemetry(BaseModel):
    """Live backend performance, edge footprint, and safety telemetry."""

    p50_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0
    process_rss_mb: float = 0.0
    air_gap_mode: bool = False
    ollama_available: bool = False
    ollama_model: str = ""
    safety_clamps_total: int = 0
    safety_blocks_total: int = 0
    cases_loaded: int = 0
    agent_latencies_ms: dict[str, float] = Field(default_factory=dict)


class RuntimeConfigPatch(BaseModel):
    """Mutable runtime configuration overrides (e.g., Air-Gap mode toggle)."""

    air_gap_mode: bool | None = None
    anomaly_alpha: float | None = Field(default=None, gt=0.0, lt=1.0)
    safety_confidence_clamp: float | None = Field(default=None, ge=0.0, le=1.0)
    restart_cooldown_minutes: int | None = Field(default=None, ge=0)
    ollama_model: str | None = None
    ollama_timeout_seconds: float | None = Field(default=None, gt=0.0)
