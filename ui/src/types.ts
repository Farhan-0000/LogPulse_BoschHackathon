export type SeverityLevel = "DEBUG" | "INFO" | "WARN" | "ERROR" | "FATAL";
export type AnomalyCategory =
  | "NORMAL"
  | "BENIGN_SPIKE_SUPPRESSED"
  | "ERROR_SPIKE"
  | "RESOURCE_SATURATION"
  | "LATENCY_DRIFT"
  | "RARE_TEMPLATE_BURST";
export type RiskLevel = "High" | "Medium" | "Low";
export type SafetyStatus = "APPROVED" | "CLAMPED_HUMAN_APPROVAL" | "BLOCKED";

export interface NormalizedLogEvent {
  log_id: string;
  timestamp: string;
  service: string;
  component: string;
  severity: SeverityLevel;
  error_code: string | null;
  template_id: string;
  template_text: string;
  raw_message: string;
  trace_id: string | null;
  latency_ms: number | null;
  cpu_pct: number | null;
  mem_pct: number | null;
}

export interface TelemetryWindow {
  window_index: number;
  window_id: string;
  start_time: string;
  end_time: string;
  service: string;
  log_volume: number;
  error_count: number;
  warn_count: number;
  restart_or_timeout_count: number;
  error_rate: number;
  warn_rate: number;
  p95_latency_ms: number;
  cpu_mean_pct: number;
  mem_mean_pct: number;
  template_entropy: number;
  rare_template_burst: number;
  error_slope: number;
  mem_slope: number;
  latency_slope: number;
  sample_log_ids: string[];
}

export interface AnomalyFinding {
  window_id: string;
  window_index: number;
  service: string;
  anomaly_score: number;
  baseline_triggered: boolean;
  is_anomalous: boolean;
  category: AnomalyCategory;
  early_warning: boolean;
  summary: string;
  evidence_log_ids: string[];
  metric_evidence: Record<string, number>;
}

export interface ServiceNodeHealth {
  service: string;
  environment: string;
  version: string;
  tier: number;
  status: "healthy" | "degraded" | "critical" | "benign_spike";
  anomaly_score: number;
  error_rate: number;
  p95_latency_ms: number;
  cpu_pct: number;
  mem_pct: number;
  is_root_cause: boolean;
  upstream: string[];
  downstream: string[];
}

export interface CausalEdge {
  source_service: string;
  target_service: string;
  lag_seconds: number;
  correlation_weight: number;
  shared_key: string | null;
  rationale: string;
}

export interface TimelineEvent {
  timestamp: string;
  window_index: number;
  service: string;
  severity: string;
  category: AnomalyCategory;
  headline: string;
  evidence_log_id: string | null;
}

export interface CorrelationResult {
  active_incident: boolean;
  root_cause_service: string | null;
  root_cause_score: number;
  affected_services: string[];
  causal_edges: CausalEdge[];
  timeline: TimelineEvent[];
  service_nodes: ServiceNodeHealth[];
}

export interface ShapDriver {
  feature: string;
  display_name: string;
  value: number;
  shap_impact: number;
}

export interface FailurePrediction {
  incident_id: string;
  target_service: string;
  affected_services: string[];
  failure_probability: number;
  risk_level: RiskLevel;
  ttf_minutes: number | null;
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
  runbook_id: string;
  advisor_source: "cloud_llm" | "local_ollama" | "deterministic_runbook";
  safety_status: SafetyStatus;
  safety_reason: string;
}

export interface AgentTraceStep {
  agent_id: string;
  agent_name: string;
  status: "ok" | "skipped" | "clamped" | "fallback";
  latency_ms: number;
  summary: string;
}

export interface ScenarioMeta {
  scenario_id: string;
  title: string;
  dataset_source: string;
  description: string;
  expected_behavior: string;
  total_windows: number;
  failure_window_index: number | null;
}

export interface TelemetrySnapshot {
  orchestrator_backend: string;
  air_gap_mode: boolean;
  active_onnx_variant: "INT8" | "FP32";
  onnx_threads: number;
  sha256_verified: boolean;
  fp32_size_kb: number;
  int8_size_kb: number;
  compression_ratio: number;
  process_ram_mb: number;
  ram_budget_mb: number;
  p50_pipeline_ms: number;
  p95_pipeline_ms: number;
  throughput_logs_per_sec: number;
  safety_clamps_total: number;
  safety_blocks_total: number;
  recent_agent_trace: AgentTraceStep[];
}

export interface DashboardSnapshot {
  scenario: ScenarioMeta;
  scenarios_available: ScenarioMeta[];
  current_window_index: number;
  total_windows: number;
  window_timestamp: string;
  minutes_to_Event: number | null;
  recent_logs: NormalizedLogEvent[];
  window_metrics: TelemetryWindow[];
  anomalies: AnomalyFinding[];
  correlation: CorrelationResult;
  prediction: FailurePrediction;
  recommendations: RemediationAction[];
  telemetry: TelemetrySnapshot;
}

export interface AdvisorQueryResponse {
  question: string;
  answer: string;
  source_tier: "cloud_llm" | "local_ollama" | "deterministic_runbook";
  cited_log_ids: string[];
  matched_runbooks: string[];
  latency_ms: number;
}

export interface ModelEvalRow {
  model_name: string;
  precision: number;
  recall: number;
  f1_score: number;
  benign_spike_fpr: number;
  avg_lead_time_min: number;
  p50_latency_ms: number;
  p95_latency_ms: number;
  model_size_kb: number;
}

export interface EvaluationReport {
  generated_at: string;
  datasets_evaluated: string[];
  total_windows_evaluated: number;
  total_log_lines_parsed: number;
  ablation_rows: ModelEvalRow[];
  onnx_speedup_pct: number;
  onnx_size_reduction_pct: number;
  key_findings: string[];
}

export interface AnomalyFindingRecord {
  anomaly_id: string;
  dataset: string;
  scenario: string;
  service: string;
  component?: string | null;
  window_start: string;
  category: string;
  severity: "HIGH" | "MEDIUM" | "LOW";
  anomaly_score: number;
  contributing_features: string[];
  explanation: string;
  detectors: Record<string, unknown>;
  window_end?: string;
  window_count?: number;
  time_window?: { start: string; end: string };
  entity_ids?: string[];
  baseline_vs_observed?: Record<string, unknown>;
  supporting_logs?: Array<{ log_id?: string; message?: string }>;
  source_record_ids?: string[];
  trace_ids?: string[];
  detector_results?: Array<Record<string, unknown>>;
  supporting_log_ids?: string | null;
}

export interface AnomalyFindingReport {
  generated_at: string | null;
  findings: AnomalyFindingRecord[];
  counts: { total: number; high: number; medium: number; low: number };
  message?: string;
}

export interface PipelineDataset {
  dataset: string; scenario: string; records: number; services: number; entities: number;
  start: string | null; end: string | null; features: string[]; columns: string[];
  missingness: Record<string, number>;
}
export interface PipelineModel {
  dataset: string; scenario: string; run_id: string; trained_at: string; status: string;
  rows: number; features: number; feature_columns: string[]; configuration: Record<string, unknown>;
  threshold: number | null; threshold_source: string | null; training_seconds: number | null; artifact_path: string;
}
export interface PipelineOverview {
  datasets: PipelineDataset[];
  findings: { total: number; high: number; medium: number; low: number; affected_services: number; affected_entities: number; generated_at: string | null };
  models: PipelineModel[];
  training: { trained: boolean; active: boolean; last_completed: string | null };
  evaluation: { detector_comparison_macro_average?: Record<string, Record<string, number>>; datasets?: PipelineScenarioEvaluation[]; training_performed?: boolean } | null;
  feature_dictionary: string | null;
}
export interface PipelineScenarioEvaluation {
  dataset: string; scenario: string; test_rows: number; positive_labels: number; evaluation_unit: string;
  metrics: Record<string, { precision: number; recall: number; f1: number; accuracy: number; false_positive_rate: number; true_positives: number; false_positives: number; true_negatives: number; false_negatives: number; confusion_matrix: { tn: number; fp: number; fn: number; tp: number } }>;
  split_limitations?: Record<string, unknown>;
}
export interface PipelineMetric { key: string; label: string; unit: string }
export interface PipelineSeries {
  dataset: string; scenario: string; service: string | null; services: string[]; metrics: PipelineMetric[];
  records: Array<Record<string, string | number | boolean | null> & { anomalous: boolean }>;
}
