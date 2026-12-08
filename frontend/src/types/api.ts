export type SeverityLevel = "DEBUG" | "INFO" | "WARN" | "ERROR" | "FATAL";

export type AnomalyCategory =
  | "NORMAL"
  | "BENIGN_SPIKE_SUPPRESSED"
  | "METRIC_DRIFT"
  | "ERROR_SPIKE"
  | "LATENCY_SPIKE"
  | "HEARTBEAT_SILENCE"
  | "SEQUENCE_ANOMALY";

export type RiskLevel = "High" | "Medium" | "Low";
export type SafetyStatus = "APPROVED" | "CLAMPED_HUMAN_APPROVAL" | "BLOCKED";
export type CaseKind = "scenario" | "real" | "upload";

export interface HealthResponse {
  status: "ok";
  orchestrator: string;
  air_gap_mode: boolean;
  ollama_reachable: boolean;
  ollama_model: string;
  sha256_verified: boolean;
  cases_loaded: number;
}

export interface CaseSummary {
  case_id: string;
  title: string;
  kind: CaseKind;
  dataset_source: string;
  description: string;
  total_windows: number;
  services: string[];
  failure_window_index: number | null;
}

export interface NormalizedLogEvent {
  log_id: string;
  case_id: string;
  timestamp: string;
  service: string;
  component: string;
  severity: SeverityLevel;
  error_code: string | null;
  template_id: string;
  template_text: string;
  raw_message: string;
  trace_id: string | null;
  entity_id: string | null;
  latency_ms: number | null;
  cpu_pct: number | null;
  mem_pct: number | null;
}

export interface TelemetryWindow {
  window_index: number;
  window_start: string;
  window_end: string;
  service: string;
  log_volume: number;
  error_count: number;
  warn_count: number;
  timeout_or_restart_count: number;
  error_rate: number;
  warn_rate: number;
  p95_latency_ms: number | null;
  cpu_mean_pct: number | null;
  mem_mean_pct: number | null;
  template_entropy: number;
  unseen_template_count: number;
  heartbeat_missing: boolean;
  consecutive_silent_mins: number;
  sample_log_ids: string[];
}

export interface AnomalyFinding {
  window_index: number;
  service: string;
  anomaly_score: number;
  channel_scores: Record<string, number>;
  baseline_triggered: boolean;
  is_anomalous: boolean;
  category: AnomalyCategory;
  early_warning: boolean;
  summary: string;
  evidence_log_ids: string[];
  metric_evidence: Record<string, number | null>;
}

export interface ServiceNodeHealth {
  service: string;
  status: "HEALTHY" | "DEGRADED" | "CRITICAL" | "SILENT";
  tier: number;
  environment: string;
  version: string;
  anomaly_score: number;
  is_root_cause: boolean;
  error_rate: number;
  p95_latency_ms: number | null;
  cpu_mean_pct: number | null;
  mem_mean_pct: number | null;
  heartbeat_missing: boolean;
  first_anomaly_window: number | null;
}

export interface CausalEdge {
  source: string;
  target: string;
  weight: number;
  lag_minutes: number;
  shared_traces: number;
  edge_source: "trace" | "topology" | "temporal" | "hybrid";
  evidence: string;
}

export interface TimelineEvent {
  window_index: number;
  timestamp: string;
  service: string;
  event_type: string;
  severity: SeverityLevel;
  summary: string;
  log_ids: string[];
}

export interface CorrelationResult {
  root_cause_service: string | null;
  root_cause_confidence: number;
  affected_services: string[];
  propagation_path: string[];
  nodes: ServiceNodeHealth[];
  causal_edges: CausalEdge[];
  timeline: TimelineEvent[];
  summary: string;
}

export interface ShapDriver {
  feature: string;
  display_name: string;
  value: number | null;
  shap_impact: number;
}

export interface FailurePrediction {
  incident_id: string;
  target_service: string;
  affected_services: string[];
  failure_probability: number;
  risk_level: RiskLevel;
  ttf_minutes: number | null;
  ttf_metric: string | null;
  risk_pattern: string;
  model_variant: string;
  shap_drivers: ShapDriver[];
  explanation: string;
}

export interface RemediationAction {
  action_id: string;
  action_type: string;
  target_service: string;
  title: string;
  command_hint: string;
  explanation: string;
  confidence: number;
  expected_impact: string;
  estimated_recovery_min: number;
  cited_log_ids: string[];
  runbook_id: string | null;
  advisor_source: string;
  safety_status: SafetyStatus;
  safety_reason: string;
}

export interface AgentTraceStep {
  agent_name: string;
  agent_id?: string;
  role?: string;
  status: "ok" | "skipped" | "fallback" | "error";
  latency_ms: number;
  llm_used?: string;
  summary: string;
  tools_invoked?: string[];
  evidence_produced?: string[];
  validation_checks?: string[];
  metadata: Record<string, unknown>;
}

export interface AgentToolSpec {
  name: string;
  kind:
    | "parser_engine"
    | "ml_model"
    | "graph_engine"
    | "storage_query"
    | "retrieval_index"
    | "llm_synthesizer"
    | "guardrail_rule";
  description: string;
  deterministic: boolean;
}

export interface AgentLLMConfig {
  execution_mode: "deterministic_tool_agent" | "hybrid_ml_and_llm" | "deterministic_guardrail";
  llm_model: string;
  provider: string;
  temperature: number | null;
  timeout_seconds: number | null;
  air_gap_fallback: string;
  why_this_engine: string;
}

export interface AgentManifest {
  agent_id: string;
  agent_name: string;
  step_order: number;
  role: string;
  goal: string;
  backstory: string;
  system_prompt: string;
  llm_config: AgentLLMConfig;
  tools: AgentToolSpec[];
  input_contract: string;
  output_contract: string;
  evidence_contract: string[];
  validation_protocol: string[];
  delegation_targets: string[];
}

export interface ValidationLayerSpec {
  layer: string;
  scope: string;
  method: string;
  acceptance_gate: string;
  evidence_artifact: string;
}

export interface AgentCrewSpecResponse {
  crew_name: string;
  orchestration_framework: string;
  agent_style: string;
  routing_policy: string;
  llm_runtime: Record<string, unknown>;
  agents: AgentManifest[];
  validation_layers: ValidationLayerSpec[];
}

export interface IncidentSnapshot {
  case_id: string;
  window_index: number;
  total_windows: number;
  window_start: string | null;
  window_end: string | null;
  windows: TelemetryWindow[];
  anomalies: AnomalyFinding[];
  correlation: CorrelationResult;
  prediction: FailurePrediction | null;
  remediations: RemediationAction[];
  recent_logs: NormalizedLogEvent[];
  agent_trace: AgentTraceStep[];
  total_latency_ms: number;
}

export interface TimeSeriesPoint {
  window_index: number;
  timestamp: string;
  service: string;
  observed: number | null;
  baseline: number | null;
  is_anomalous: boolean;
  heartbeat_missing: boolean;
}

export interface TimeSeriesResponse {
  case_id: string;
  metric: string;
  services: string[];
  available_metrics: string[];
  points: TimeSeriesPoint[];
}

export interface TopTemplateCount {
  template_id: string;
  template_text: string;
  count: number;
}

export interface LogSearchResponse {
  case_id: string;
  total: number;
  items: NormalizedLogEvent[];
  top_templates: TopTemplateCount[];
}

export interface AdvisorQueryResponse {
  case_id: string;
  window_index: number;
  question: string;
  answer: string;
  advisor_source: string;
  source_tier: "local_ollama" | "deterministic_offline";
  agent_role?: string;
  system_prompt_id?: string;
  llm_model?: string;
  validation_summary?: string;
  cited_log_ids: string[];
  matched_runbooks: string[];
  tools_used: string[];
  latency_ms: number;
}

export interface BinaryMetricsRow {
  precision: number;
  recall: number;
  f1: number;
  fpr: number;
  tp: number;
  fp: number;
  fn: number;
  tn: number;
  auroc?: number;
  pr_auc?: number;
}

export interface ScenarioAblationMethod extends BinaryMetricsRow {
  method: string;
  benign_spike_fpr: number;
  avg_lead_time_min: number | null;
  rca_top1_accuracy: number | null;
  p50_window_latency_ms?: number;
  p95_window_latency_ms?: number;
}

export interface RealAIOpsBench {
  case_id: string;
  split?: string;
  test_windows?: number;
  test_service_rows?: number;
  fault_windows_in_test?: number;
  baseline_3sigma_window?: BinaryMetricsRow;
  logpulse_anomaly_window?: BinaryMetricsRow;
  logpulse_anomaly_service_horizon?: BinaryMetricsRow;
  logpulse_predictor_lgbm_h15m?: BinaryMetricsRow;
  logpulse_predictor_lgbm_window_h15m?: BinaryMetricsRow;
  rca?: {
    true_root_service: string | null;
    predicted_root_service: string | null;
    top1_hit: boolean | null;
    in_affected?: boolean | null;
    episodes_evaluated?: number;
    episodes_top1_hits?: number;
    episodes_in_affected?: number;
  };
}

export interface RealEntityBench {
  case_id: string;
  evaluation_unit?: string;
  split?: string;
  total_entities?: number;
  total_test_entities?: number;
  true_anomalous_entities?: number;
  detected_anomalous_entities?: number;
  baseline_3sigma_entity?: BinaryMetricsRow;
  logpulse_ch3_markov_entity?: BinaryMetricsRow;
  logpulse_predictor_lgbm_h15m?: BinaryMetricsRow;
  caveat?: string;
}

export type RealHoldoutBench = RealAIOpsBench & RealEntityBench;

export interface UnifiedEvalReport {
  generated_at: string;
  datasets: string[];
  models: ScenarioAblationMethod[];
  ablation_summary: {
    mode?: string;
    sha256_verification?: Record<string, boolean>;
    real_held_out_benchmarks?: Record<string, RealHoldoutBench>;
    scenario_controlled_ablation?: {
      evaluation_protocol?: string;
      methods?: ScenarioAblationMethod[];
      per_scenario?: Array<{
        case_id: string;
        failure_window: number | null;
        true_root_service: string | null;
        predicted_root_service: string | null;
        rca_top1_hit: boolean | null;
      }>;
    };
  };
  notes: string[];
}

export interface SystemTelemetry {
  p50_latency_ms: number;
  p95_latency_ms: number;
  process_rss_mb: number;
  air_gap_mode: boolean;
  ollama_available: boolean;
  ollama_model: string;
  safety_clamps_total: number;
  safety_blocks_total: number;
  cases_loaded: number;
  agent_latencies_ms: Record<string, number>;
}

export interface RuntimeConfigPatch {
  air_gap_mode?: boolean;
  ollama_model?: string;
  safety_confidence_clamp?: number;
  restart_cooldown_minutes?: number;
}

export interface ToolCallRecord {
  tool_name: string;
  arguments: Record<string, unknown>;
  source: "llm_requested" | "baseline_safety_net";
  status: "ok" | "error";
  latency_ms: number;
  result_summary: string;
  result_payload: Record<string, unknown>;
  emitted_evidence_ids: string[];
}

export interface AgentInvestigationStep {
  agent_id: string;
  agent_name: string;
  step_order: number;
  role: string;
  backstory: string;
  system_prompt: string;
  llm_model: string;
  execution_tier: "local_ollama" | "deterministic_offline" | "deterministic_guardrail";
  status: "ok" | "fallback" | "degraded" | "error";
  latency_ms: number;
  tools_allowed: string[];
  tool_calls: ToolCallRecord[];
  summary: string;
  observed_facts: string[];
  hypotheses: string[];
  verified_evidence_ids: string[];
  stripped_evidence_ids: string[];
  limitations: string[];
  confidence: number;
  handoff_note: string;
  validation_notes: string[];
}

export interface CrewValidationSummary {
  total_evidence_verified: number;
  hallucinated_evidence_stripped: number;
  tools_invoked_by_llm: number;
  tools_filled_by_safety_net: number;
  agents_executed_with_llm: number;
  agents_in_fallback_or_degraded: number;
  safety_approved: number;
  safety_clamped: number;
  safety_blocked: number;
  validation_checks: string[];
}

export interface CrewInvestigationResponse {
  case_id: string;
  window_index: number;
  question: string;
  orchestrator: string;
  llm_model: string;
  execution_mode: "local_ollama" | "mixed_fallback" | "deterministic_offline";
  total_latency_ms: number;
  executive_summary: string;
  agents: AgentInvestigationStep[];
  remediations: RemediationAction[];
  validation_summary: CrewValidationSummary;
}
