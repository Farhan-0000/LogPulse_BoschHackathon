"""Shared Pydantic v2 contracts across all 5 LogPulse agents, SafetyGate, API, and UI."""

from __future__ import annotations

from datetime import datetime
from typing import Literal
from pydantic import BaseModel, Field


SeverityLevel = Literal["DEBUG", "INFO", "WARN", "ERROR", "FATAL"]
AnomalyCategory = Literal[
    "NORMAL",
    "BENIGN_SPIKE_SUPPRESSED",
    "ERROR_SPIKE",
    "RESOURCE_SATURATION",
    "LATENCY_DRIFT",
    "RARE_TEMPLATE_BURST",
]
RiskLevel = Literal["High", "Medium", "Low"]
ActionType = Literal[
    "graceful_restart",
    "scale_replicas",
    "flush_queue_or_pool",
    "trip_circuit_breaker",
    "rollback_version",
    "inspect_only",
]
SafetyStatus = Literal["APPROVED", "CLAMPED_HUMAN_APPROVAL", "BLOCKED"]


class NormalizedLogEvent(BaseModel):
    """Structured single log line produced by Agent 1 (ParserAgent)."""

    log_id: str
    timestamp: datetime
    service: str
    component: str
    severity: SeverityLevel
    error_code: str | None = None
    template_id: str
    template_text: str
    raw_message: str
    trace_id: str | None = None
    latency_ms: float | None = None
    cpu_pct: float | None = None
    mem_pct: float | None = None


class TelemetryWindow(BaseModel):
    """Aggregated per-service sliding window metrics produced by Agent 1."""

    window_index: int
    window_id: str
    start_time: datetime
    end_time: datetime
    service: str
    log_volume: int
    error_count: int
    warn_count: int
    restart_or_timeout_count: int
    error_rate: float = Field(ge=0.0, le=1.0)
    warn_rate: float = Field(ge=0.0, le=1.0)
    p95_latency_ms: float
    cpu_mean_pct: float
    mem_mean_pct: float
    template_entropy: float
    rare_template_burst: int
    error_slope: float = 0.0
    mem_slope: float = 0.0
    latency_slope: float = 0.0
    sample_log_ids: list[str] = Field(default_factory=list)


class AnomalyFinding(BaseModel):
    """Per-service anomaly evaluation produced by Agent 2 (AnomalyAgent)."""

    window_id: str
    window_index: int
    service: str
    anomaly_score: float = Field(ge=0.0, le=1.0)
    baseline_triggered: bool
    is_anomalous: bool
    category: AnomalyCategory
    early_warning: bool
    summary: str
    evidence_log_ids: list[str] = Field(default_factory=list)
    metric_evidence: dict[str, float] = Field(default_factory=dict)


class ServiceNodeHealth(BaseModel):
    """Enriched service topology & live risk node for ReactFlow rendering."""

    service: str
    environment: str
    version: str
    tier: int
    status: Literal["healthy", "degraded", "critical", "benign_spike"]
    anomaly_score: float
    error_rate: float
    p95_latency_ms: float
    cpu_pct: float
    mem_pct: float
    is_root_cause: bool = False
    upstream: list[str] = Field(default_factory=list)
    downstream: list[str] = Field(default_factory=list)


class CausalEdge(BaseModel):
    """Directed propagation link produced by Agent 3 (CorrelationAgent)."""

    source_service: str
    target_service: str
    lag_seconds: float
    correlation_weight: float = Field(ge=0.0, le=1.0)
    shared_key: str | None = None
    rationale: str


class TimelineEvent(BaseModel):
    """Chronological cross-service event entry for incident timeline view."""

    timestamp: datetime
    window_index: int
    service: str
    severity: str
    category: AnomalyCategory
    headline: str
    evidence_log_id: str | None = None


class CorrelationResult(BaseModel):
    """Output of Agent 3 (CorrelationAgent)."""

    active_incident: bool
    root_cause_service: str | None = None
    root_cause_score: float = 0.0
    affected_services: list[str] = Field(default_factory=list)
    causal_edges: list[CausalEdge] = Field(default_factory=list)
    timeline: list[TimelineEvent] = Field(default_factory=list)
    service_nodes: list[ServiceNodeHealth] = Field(default_factory=list)


class ShapDriver(BaseModel):
    """Exact feature attribution entry produced by Agent 4 (PredictorAgent)."""

    feature: str
    display_name: str
    value: float
    shap_impact: float


class FailurePrediction(BaseModel):
    """Output of Agent 4 (PredictorAgent)."""

    incident_id: str
    target_service: str
    affected_services: list[str]
    failure_probability: float = Field(ge=0.0, le=1.0)
    risk_level: RiskLevel
    ttf_minutes: float | None = None
    risk_pattern: str
    model_variant: str
    shap_drivers: list[ShapDriver] = Field(default_factory=list)
    explanation: str


class RemediationAction(BaseModel):
    """Recommended action synthesized by Agent 5 & verified by SafetyValidator."""

    action_id: str
    action_type: ActionType
    target_service: str
    title: str
    command_hint: str
    explanation: str
    confidence: float = Field(ge=0.0, le=1.0)
    expected_impact: str
    estimated_recovery_min: int = Field(ge=1)
    cited_log_ids: list[str] = Field(default_factory=list)
    runbook_id: str
    advisor_source: Literal["cloud_llm", "local_ollama", "deterministic_runbook"]
    safety_status: SafetyStatus
    safety_reason: str


class AgentTraceStep(BaseModel):
    """Execution telemetry for one node in the 5-Agent + SafetyGate pipeline."""

    agent_id: str
    agent_name: str
    status: Literal["ok", "skipped", "clamped", "fallback"]
    latency_ms: float
    summary: str


class ScenarioMeta(BaseModel):
    """Metadata describing an interactive historical/fault scenario."""

    scenario_id: str
    title: str
    dataset_source: str
    description: str
    expected_behavior: str
    total_windows: int
    failure_window_index: int | None = None


class TelemetrySnapshot(BaseModel):
    """System-level edge & runtime instrumentation for Tab 2."""

    orchestrator_backend: str
    air_gap_mode: bool
    active_onnx_variant: Literal["INT8", "FP32"]
    onnx_threads: int
    sha256_verified: bool
    fp32_size_kb: float
    int8_size_kb: float
    compression_ratio: float
    process_ram_mb: float
    ram_budget_mb: float = 512.0
    p50_pipeline_ms: float
    p95_pipeline_ms: float
    throughput_logs_per_sec: float
    safety_clamps_total: int
    safety_blocks_total: int
    recent_agent_trace: list[AgentTraceStep] = Field(default_factory=list)


class DashboardSnapshot(BaseModel):
    """Complete stateless snapshot returned to the React frontend on scrub/step."""

    scenario: ScenarioMeta
    scenarios_available: list[ScenarioMeta]
    current_window_index: int
    total_windows: int
    window_timestamp: datetime
    minutes_to_Event: float | None = None
    recent_logs: list[NormalizedLogEvent]
    window_metrics: list[TelemetryWindow]
    anomalies: list[AnomalyFinding]
    correlation: CorrelationResult
    prediction: FailurePrediction
    recommendations: list[RemediationAction]
    telemetry: TelemetrySnapshot


class AdvisorQueryRequest(BaseModel):
    """Natural-language operator question for Agent 5 (AdvisorAgent)."""

    question: str = Field(min_length=2, max_length=600)


class AdvisorQueryResponse(BaseModel):
    """Grounded natural-language response from Agent 5."""

    question: str
    answer: str
    source_tier: Literal["cloud_llm", "local_ollama", "deterministic_runbook"]
    cited_log_ids: list[str]
    matched_runbooks: list[str]
    latency_ms: float


class ModelEvalRow(BaseModel):
    """Quantitative metrics for one model/pipeline in comparative evaluation."""

    model_name: str
    precision: float
    recall: float
    f1_score: float
    benign_spike_fpr: float
    avg_lead_time_min: float
    p50_latency_ms: float
    p95_latency_ms: float
    model_size_kb: float


class EvaluationReport(BaseModel):
    """Output of scripts/run_eval.py served in Tab 3."""

    generated_at: datetime
    datasets_evaluated: list[str]
    total_windows_evaluated: int
    total_log_lines_parsed: int
    ablation_rows: list[ModelEvalRow]
    onnx_speedup_pct: float
    onnx_size_reduction_pct: float
    key_findings: list[str]
