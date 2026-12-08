"""CrewAI-style Multi-Agent Specifications for LogPulse: Predictive Incident Intelligence.

Defines each of the 6 specialized agents (5 core agents + mandatory deterministic SafetyValidator)
with explicit:
- `role`, `goal`, `backstory` (CrewAI-style persona definition)
- `system_prompt` (canonical prompt charter; actively sent to Local Ollama by AdvisorAgent)
- `llm_config` (Hybrid Edge-ML + Local Ollama `qwen3.5:4b` two-step tool-calling & structured JSON with instant air-gap fallback)
- `tools` (typed deterministic ML/graph/storage/runbook tools)
- `evidence_contract` (mandatory verifiable evidence emitted at every stage)
- `validation_protocol` (offline benchmark + live runtime verification gates)
"""

from __future__ import annotations

from backend.schemas import (
    AgentCrewSpecResponse,
    AgentLLMConfig,
    AgentManifest,
    AgentToolSpec,
    ValidationLayerSpec,
)

AGENT_ROLES: dict[str, str] = {
    "parser_agent": "Log Ingestion & Structural Normalization Specialist",
    "anomaly_agent": "Unsupervised Multi-Channel Anomaly & Benign-Burst Analyst",
    "correlation_agent": "Cross-Service Root-Cause Graph Investigator",
    "predictor_agent": "Predictive Failure & Explainable Risk Forecaster",
    "advisor_agent": "Principal Incident Remediation & Natural-Language SRE Advisor",
    "safety_validator_agent": "Deterministic Remediation Safety & Grounding Auditor",
}

ADVISOR_SYSTEM_PROMPT = (
    "ROLE: Principal Incident Remediation & Natural-Language SRE Advisor (Agent 5 in the LogPulse multi-agent crew).\n"
    "GOAL: Synthesize accurate, actionable incident explanations and remediation guidance grounded 100% in verified tool outputs.\n"
    "OPERATING RULES:\n"
    "1. Answer in 3-5 crisp, executive Markdown bullet points directly addressing the operator's question.\n"
    "2. Ground EVERY claim in the JSON evidence provided from Agents 1-4 (SQLite logs, NetworkX Causal RCA Graph, "
    "LightGBM exact TreeSHAP drivers, Damped Holt TTF, and Hybrid BM25+TF-IDF Runbooks).\n"
    "3. STRICT EVIDENCE RULE: NEVER invent or extrapolate log IDs, timestamps, services, metrics, error codes, or commands. "
    "Only cite `log_id` values present verbatim in `verified_log_ids` (all pre-verified <= `window_end` in SQLite).\n"
    "4. SAFETY AWARENESS: Explicitly note when `SafetyValidator` clamped an action to `CLAMPED_HUMAN_APPROVAL` "
    "(e.g., Tier-0 stateful DB/cache, rollback, confidence < threshold, or restart cooldown) or `BLOCKED` a command.\n"
    "5. If evidence indicates `BENIGN_SPIKE_SUPPRESSED` or nominal health, state clearly that no intrusive remediation is needed."
)


def build_agent_manifests(
    ollama_model: str = "qwen3.5:4b",
    ollama_base_url: str = "http://127.0.0.1:11434",
    ollama_timeout_seconds: float = 10.0,
    air_gap_mode: bool = False,
) -> list[AgentManifest]:
    """Return the complete 6-agent CrewAI-style manifest roster parameterized by live runtime config."""
    hybrid_llm_label = (
        f"ollama/{ollama_model} (two-step tool-calling + structured JSON, think=false) -> deterministic_offline_fallback"
    )
    hybrid_provider = f"Local Ollama ({ollama_base_url}/api/chat) + Deterministic Edge-ML/Offline Fallback"

    return [
        AgentManifest(
            agent_id="parser_agent",
            agent_name="Agent 1: ParserAgent",
            step_order=1,
            role=AGENT_ROLES["parser_agent"],
            goal=(
                "Transform raw heterogeneous application and infrastructure logs (OpenStack, HDFS, BGL, Hadoop, "
                "AIOpsArena, JSONL, Syslog, custom uploads) into canonical structured events, Drain3 templates, "
                "and leak-free 1-minute dense telemetry windows indexed in SQLite WAL."
            ),
            backstory=(
                "A battle-tested observability data engineer who refuses to let unstructured log noise or missing "
                "metrics blind downstream detectors. Trained across cloud microservices, HPC supercomputers, and "
                "distributed storage clusters, you normalize every line into auditable schemas while preserving exact "
                "raw `log_id` provenance and strictly excluding ground-truth label columns."
            ),
            system_prompt=(
                "ROLE: Log Ingestion & Structural Normalization Specialist (Agent 1).\n"
                "MISSION: Parse raw log streams into `NormalizedLogEvent` records and dense 1-minute `TelemetryWindow` grids.\n"
                "CONSTRAINTS:\n"
                "- Mask dynamic tokens (`<BLK>`, `<TRACE>`, `<UUID>`, `<IP>`, `<HEX>`, `<NUM>`) via Drain3 to mine canonical `template_id`s.\n"
                "- Extract `timestamp`, `service`, `severity`, `error_code`, `trace_id`, `entity_id`, `latency_ms`, `cpu_pct`, `mem_pct`.\n"
                "- Never read ground-truth label files or alert tag columns into features (zero label leakage).\n"
                "- Preserve `sample_log_ids` in every `TelemetryWindow` so 100% of downstream findings trace back to exact SQLite rows."
            ),
            llm_config=AgentLLMConfig(
                execution_mode="hybrid_ml_and_llm",
                llm_model=hybrid_llm_label,
                provider=hybrid_provider,
                temperature=0.1,
                timeout_seconds=25.0,
                air_gap_fallback="100% local deterministic Drain3 + regex + SQLite WAL engine (zero external calls)",
                why_this_engine=(
                    "Two-layer architecture: Drain3 + compiled regex parse 16M+ log lines deterministically at >40k lines/sec "
                    f"with exact log_id integrity, while local Ollama (`{ollama_model}`, think=false) invokes allowlisted "
                    "telemetry/log tools to synthesize grounded observed facts vs. hypotheses for downstream agents."
                ),
            ),
            tools=[
                AgentToolSpec(
                    name="drain3_template_miner",
                    kind="parser_engine",
                    description="Streaming Drain3 tree miner with custom masking (<BLK>, <TRACE>, <UUID>, <IP>, <HEX>, <NUM>).",
                ),
                AgentToolSpec(
                    name="multi_format_log_parsers",
                    kind="parser_engine",
                    description="Format-specific parsers for AIOpsArena CSV/JSON, OpenStack Nova, HDFS, BGL, Hadoop Log4j, and generic uploads.",
                ),
                AgentToolSpec(
                    name="dense_window_aggregator",
                    kind="parser_engine",
                    description="Builds dense 1-minute (service, window_index) telemetry grids with heartbeat_missing & silence counters.",
                ),
                AgentToolSpec(
                    name="sqlite_wal_log_store",
                    kind="storage_query",
                    description="Indexed SQLite WAL store supporting sub-millisecond log_id lookup, temporal range filtering, and template search.",
                ),
            ],
            input_contract="Raw log/metric/trace files or uploaded log text + playback `(case_id, window_index)`",
            output_contract="list[TelemetryWindow] + list[NormalizedLogEvent] + EntitySession Parquet",
            evidence_contract=[
                "Canonical `log_id` for every persisted log record in SQLite WAL",
                "Drain3 `template_id` and `template_text` for structural pattern evidence",
                "Per-window `sample_log_ids`, `error_rate`, `p95_latency_ms`, `cpu_mean_pct`, `mem_mean_pct`, `consecutive_silent_mins`",
            ],
            validation_protocol=[
                "100% `sample_log_ids` SQLite referential integrity verified (`199,513 / 199,513` IDs verified across 15 cases)",
                "Zero label leakage check: BGL leading alert tag & ground-truth files are never read in parsers or feature builders",
                "Identifier-safe `TIMEOUT_OR_RESTART_RE` + `trace_id=` stripping + gRPC `code=` extraction regression tests (`tests/test_ingest.py`)",
            ],
            delegation_targets=["Agent 2: AnomalyAgent"],
        ),
        AgentManifest(
            agent_id="anomaly_agent",
            agent_name="Agent 2: AnomalyAgent",
            step_order=2,
            role=AGENT_ROLES["anomaly_agent"],
            goal=(
                "Detect early-warning degradation, error spikes, latency/resource drift, silence outages, and abnormal "
                "template sequences across 3 orthogonal channels while suppressing benign traffic bursts (`0.0%` benign FPR)."
            ),
            backstory=(
                "A skeptical statistical SRE analyst who hates alert fatigue. You never rely on a single fragile static "
                "3-sigma threshold that fires on every scheduled traffic burst; instead you cross-check past-only robust "
                "MAD/silence, excess IsolationForest multivariate shifts gated by a Benign-Burst Filter, and Order-1 "
                "Markov template-sequence likelihoods before escalating to heavy RCA."
            ),
            system_prompt=(
                "ROLE: Unsupervised Multi-Channel Anomaly & Benign-Burst Analyst (Agent 2).\n"
                "MISSION: Score each `(window_index, service)` using strictly past-only calibrated detectors and route the LangGraph pipeline.\n"
                "CONSTRAINTS:\n"
                "- Channel 1: Past-only rolling Median/MAD drift + `heartbeat_missing` / `consecutive_silent_mins` outage detection.\n"
                "- Channel 2: Excess `IsolationForest` score calibrated on clean domain baseline + explicit Benign-Burst Gate "
                "(suppress pure volume spikes when error_rate, latency, and unseen templates stay nominal -> `BENIGN_SPIKE_SUPPRESSED`).\n"
                "- Channel 3: Order-1 Markov template-sequence transition scorer + lifecycle duration checks for entity sessions.\n"
                "- Emit `channel_scores`, `metric_evidence`, and `evidence_log_ids` for every finding. Route nominal/benign windows to the fast path."
            ),
            llm_config=AgentLLMConfig(
                execution_mode="hybrid_ml_and_llm",
                llm_model=hybrid_llm_label,
                provider=hybrid_provider,
                temperature=0.1,
                timeout_seconds=25.0,
                air_gap_fallback="6 local domain-calibrated joblib models (`anomaly_{aiops,openstack,bgl,hdfs,hadoop,scenarios}.joblib`)",
                why_this_engine=(
                    "Two-layer architecture: domain-calibrated MAD + IsolationForest + Order-1 Markov score windows in <5 ms "
                    f"with 0.0% benign-burst FPR, while local Ollama (`{ollama_model}`, think=false) calls allowlisted anomaly "
                    "and benign-burst tools to verify findings and separate observed signals from hypotheses."
                ),
            ),
            tools=[
                AgentToolSpec(
                    name="ch1_past_only_mad_and_silence",
                    kind="ml_model",
                    description="Strictly causal past-only rolling Median/MAD scorer plus heartbeat silence detector.",
                ),
                AgentToolSpec(
                    name="ch2_excess_iforest_benign_gate",
                    kind="ml_model",
                    description="Domain-calibrated IsolationForest with Benign-Burst Gate suppressing healthy traffic surges.",
                ),
                AgentToolSpec(
                    name="ch3_order1_markov_sequence",
                    kind="ml_model",
                    description="Order-1 Markov template transition & entity lifecycle scorer (HDFS 0.984 AUROC, OpenStack 0.996 AUROC).",
                ),
                AgentToolSpec(
                    name="langgraph_conditional_router",
                    kind="graph_engine",
                    description="Routes nominal/benign windows to fast-path nominal_summary and elevated windows to full RCA + ML.",
                ),
            ],
            input_contract="list[TelemetryWindow] + domain-calibrated AnomalyAgent model",
            output_contract="list[AnomalyFinding] + routing decision (`incident` | `nominal`)",
            evidence_contract=[
                "Per-channel decomposition (`ch1_metric_silence`, `ch2_iforest`, `ch3_markov_sequence`) + composite `anomaly_score`",
                "Structured `metric_evidence` (`error_rate`, `p95_latency_ms`, `cpu_mean_pct`, `mem_mean_pct`, `log_volume`, `consecutive_silent_mins`)",
                "Grounded `evidence_log_ids` + explicit `BENIGN_SPIKE_SUPPRESSED` classification when false alarm is prevented",
            ],
            validation_protocol=[
                "Strictly past-only rolling baseline (zero future leakage)",
                "Per-domain clean-baseline calibration preventing cross-domain distribution dilution",
                "Validated against Static 3-Sigma Baseline on 8 real holdouts + 5-scenario LOSO (`Benign-Spike FPR = 0.0%`)",
            ],
            delegation_targets=["Agent 3: CorrelationAgent (on incident)", "Fast Nominal Path -> SafetyValidator (on nominal/benign)"],
        ),
        AgentManifest(
            agent_id="correlation_agent",
            agent_name="Agent 3: CorrelationAgent",
            step_order=3,
            role=AGENT_ROLES["correlation_agent"],
            goal=(
                "Correlate anomalous services across time, distributed traces, and service topology to isolate the single "
                "upstream root-cause service, quantify propagation lag, and construct an auditable incident timeline."
            ),
            backstory=(
                "A distributed systems architect skilled at untangling cascading microservice outages. When five services "
                "light up simultaneously, you separate origin faults from downstream victims by combining OpenTelemetry "
                "trace call graphs, YAML service metadata (environment, version, tier), shared trace IDs, and temporal lead-lag."
            ),
            system_prompt=(
                "ROLE: Cross-Service Root-Cause Graph Investigator (Agent 3).\n"
                "MISSION: Build a directed NetworkX Causal Evidence DAG and rank candidate root-cause services.\n"
                "CONSTRAINTS:\n"
                "- Enrich every service node with `environment`, `version`, `tier`, `status`, and `first_anomaly_window`.\n"
                "- Combine trace-inferred edges (`edge_source='trace'`) with `service_dependencies.yaml` topology (`edge_source='topology'`).\n"
                "- Score root causes using temporal precedence (`lag_minutes >= 0`), anomaly intensity, upstream centrality, and shared trace count.\n"
                "- Produce a focused chronological `timeline` over active incident windows `[w-12..w]` with clickable `log_ids`."
            ),
            llm_config=AgentLLMConfig(
                execution_mode="hybrid_ml_and_llm",
                llm_model=hybrid_llm_label,
                provider=hybrid_provider,
                temperature=0.1,
                timeout_seconds=25.0,
                air_gap_fallback="100% deterministic local NetworkX graph + YAML topology",
                why_this_engine=(
                    "Two-layer architecture: NetworkX causal DAG traversal and lead-lag math deliver 100% Top-1 RCA in <2 ms, "
                    f"while local Ollama (`{ollama_model}`, think=false) inspects causal graph and incident timeline tools to "
                    "produce structured root-cause reasoning with verifiable edge and log_id citations."
                ),
            ),
            tools=[
                AgentToolSpec(
                    name="networkx_causal_dag_builder",
                    kind="graph_engine",
                    description="Constructs weighted directed propagation graphs merging trace call edges and YAML service dependencies.",
                ),
                AgentToolSpec(
                    name="topology_metadata_enricher",
                    kind="storage_query",
                    description="Enriches services with environment, version, and Tier-0/1/2 blast-radius metadata from YAML.",
                ),
                AgentToolSpec(
                    name="temporal_lead_lag_scorer",
                    kind="graph_engine",
                    description="Computes propagation lag (minutes), shared trace overlap, and root-cause confidence score.",
                ),
                AgentToolSpec(
                    name="incident_timeline_builder",
                    kind="graph_engine",
                    description="Compiles focused `[w-12..w]` cross-service chronological timeline events linked to verified log_ids.",
                ),
            ],
            input_contract="Telemetry windows `[w-30..w]` + AnomalyFindings + trace edges + `service_dependencies.yaml`",
            output_contract="CorrelationResult (`root_cause_service`, `propagation_path`, `nodes`, `causal_edges`, `timeline`)",
            evidence_contract=[
                "Directed `causal_edges` with `lag_minutes`, `shared_traces`, `edge_source`, and human-readable `evidence` string",
                "Ordered `propagation_path` from root cause to impacted downstream services",
                "Enriched `ServiceNodeHealth` (`environment`, `version`, `tier`, `first_anomaly_window`) and chronological `timeline` with `log_ids`",
            ],
            validation_protocol=[
                "100% Top-1 RCA accuracy across all 7 real AIOpsArena fault episodes (`Single C1/C2` + `Complex C1/C2`)",
                "100% Top-1 RCA accuracy (`4/4` fault scenarios) in controlled 5-scenario benchmark",
                "Passive structural edges preserved on nominal windows so topology continuity never breaks",
            ],
            delegation_targets=["Agent 4: PredictorAgent"],
        ),
        AgentManifest(
            agent_id="predictor_agent",
            agent_name="Agent 4: PredictorAgent",
            step_order=4,
            role=AGENT_ROLES["predictor_agent"],
            goal=(
                "Forecast impending failures within a 15-minute horizon (`High`/`Medium`/`Low` risk), estimate "
                "Time-to-Failure (TTF) on saturating metrics, and explain every prediction with exact TreeSHAP feature drivers."
            ),
            backstory=(
                "A quantitative ML reliability engineer who refuses black-box risk scores. You pair monotone-constrained "
                "LightGBM classifiers (handling heterogeneous missing metrics natively as NaN) with exact native TreeSHAP "
                "log-odds attributions and damped Holt linear-trend TTF forecasting — and verify SHA-256 weight integrity "
                "before trusting any artifact."
            ),
            system_prompt=(
                "ROLE: Predictive Failure & Explainable Risk Forecaster (Agent 4).\n"
                "MISSION: Predict incident failure probability, assign `High`/`Medium`/`Low` risk, forecast TTF, and compute exact TreeSHAP.\n"
                "CONSTRAINTS:\n"
                "- Verify model artifact integrity via `models/v2/sha256sums.txt`; degrade safely to calibrated analytical fallback on mismatch.\n"
                "- Enforce LightGBM `monotone_constraints` (+1 on risk-increasing features) so zero/inactive signals never produce false positive SHAP.\n"
                "- Compute exact TreeSHAP via native `pred_contrib=True` (<1 ms, zero approximation noise).\n"
                "- Estimate `ttf_minutes` using damped Holt linear trend (`phi=0.85`) only when a saturation metric exhibits sustained upward slope."
            ),
            llm_config=AgentLLMConfig(
                execution_mode="hybrid_ml_and_llm",
                llm_model=hybrid_llm_label,
                provider=hybrid_provider,
                temperature=0.1,
                timeout_seconds=25.0,
                air_gap_fallback="SHA-256 verified local LightGBM weights (`predictor_lgbm.joblib` / `predictor_real_lgbm.joblib`) -> analytical fallback",
                why_this_engine=(
                    "Two-layer architecture: SHA-256 verified monotone LightGBM + exact native TreeSHAP + damped Holt TTF "
                    f"provide calibrated probabilities in <1 ms, while local Ollama (`{ollama_model}`, think=false) queries "
                    "SHAP and data-limitation tools to explain risk drivers and explicitly report missing-metric caveats."
                ),
            ),
            tools=[
                AgentToolSpec(
                    name="sha256_model_integrity_verifier",
                    kind="guardrail_rule",
                    description="Verifies SHA-256 checksums of all serialized ML weights against `models/v2/sha256sums.txt`.",
                ),
                AgentToolSpec(
                    name="monotone_lightgbm_classifier",
                    kind="ml_model",
                    description="Monotone-constrained LGBMClassifier with native NaN handling and domain-balanced training weights.",
                ),
                AgentToolSpec(
                    name="exact_native_treeshaP",
                    kind="ml_model",
                    description="Computes exact TreeSHAP log-odds contributions (`pred_contrib=True`) for top risk drivers.",
                ),
                AgentToolSpec(
                    name="damped_holt_ttf_forecaster",
                    kind="ml_model",
                    description="Estimates Time-to-Failure (`ttf_minutes`) on saturating memory/CPU/latency/error slopes (`phi=0.85`).",
                ),
            ],
            input_contract="Telemetry windows + AnomalyFindings + CorrelationResult (including upstream neighbor anomaly features)",
            output_contract="FailurePrediction (`failure_probability`, `risk_level`, `ttf_minutes`, `risk_pattern`, `shap_drivers`)",
            evidence_contract=[
                "Calibrated `failure_probability` + `risk_level` (`High` / `Medium` / `Low`) + `model_variant`",
                "Top-5 exact `shap_drivers` (`feature`, `display_name`, observed `value`, signed `shap_impact`)",
                "Optional `ttf_minutes` + `ttf_metric` when saturation slope is rising, plus category-aware `risk_pattern`",
            ],
            validation_protocol=[
                "SHA-256 checksum verification (`8/8` model artifacts verified on startup)",
                "Monotone constraint audit: zero-valued inactive risk features never receive positive failure SHAP impact",
                "Evaluated with strict purged temporal holdouts across 5 real domains (`AIOps C2 AUROC=0.997`, `HDFS AUROC=1.000`) + 5-Scenario LOSO (`F1=0.916`, `14.0m` avg lead time)",
            ],
            delegation_targets=["Agent 5: AdvisorAgent"],
        ),
        AgentManifest(
            agent_id="advisor_agent",
            agent_name="Agent 5: AdvisorAgent",
            step_order=5,
            role=AGENT_ROLES["advisor_agent"],
            goal=(
                "Retrieve grounded SRE remediation playbooks (confidence, expected impact, recovery time) and answer "
                "natural-language operator questions using 4 read-only investigation tools and Local Ollama with instant offline fallback."
            ),
            backstory=(
                "A Principal Site Reliability Engineer who never guesses or hallucinates a fix. Before recommending any "
                "remediation or answering an operator query, you invoke 4 read-only evidence tools (SQLite log search, "
                "Causal RCA Graph, TreeSHAP Drivers, and Hybrid BM25+TF-IDF Runbooks), then synthesize concise, "
                "citation-backed guidance via Local Ollama — or an instant deterministic offline synthesizer if air-gapped."
            ),
            system_prompt=ADVISOR_SYSTEM_PROMPT,
            llm_config=AgentLLMConfig(
                execution_mode="hybrid_ml_and_llm",
                llm_model=hybrid_llm_label,
                provider=hybrid_provider,
                temperature=0.1,
                timeout_seconds=ollama_timeout_seconds,
                air_gap_fallback="Instant (<5 ms) intent-aware deterministic grounded Markdown synthesizer",
                why_this_engine=(
                    f"Two-layer architecture: Hybrid BM25+TF-IDF RRF runbooks and SQLite verification supply grounded candidates, "
                    f"while local Ollama (`{ollama_model}`, think=false) synthesizes operator guidance with zero cloud API keys "
                    "and instant air-gap fallback."
                ),
            ),
            tools=[
                AgentToolSpec(
                    name="hybrid_bm25_tfidf_rrf_runbooks",
                    kind="retrieval_index",
                    description="Hybrid BM25 (k1=1.5, b=0.75) + TF-IDF Cosine fused via RRF (k=20) over curated YAML playbooks.",
                ),
                AgentToolSpec(
                    name="tool_query_logs",
                    kind="storage_query",
                    description="Read-only SQLite log search strictly capped at `timestamp <= snapshot.window_end` (0 future leakage).",
                ),
                AgentToolSpec(
                    name="tool_get_rca_summary",
                    kind="graph_engine",
                    description="Extracts root-cause service, confidence, propagation path, and top causal edges from Agent 3.",
                ),
                AgentToolSpec(
                    name="tool_get_shap_drivers",
                    kind="ml_model",
                    description="Extracts risk level, failure probability, TTF, and top-5 exact TreeSHAP drivers from Agent 4.",
                ),
                AgentToolSpec(
                    name="local_ollama_chat_synthesizer",
                    kind="llm_synthesizer",
                    description=f"Local Ollama `/api/chat` (`{ollama_model}`, `{ollama_timeout_seconds:.1f}s` timeout) with deterministic offline fallback.",
                    deterministic=False,
                ),
            ],
            input_contract="CorrelationResult + FailurePrediction + AnomalyFindings + SQLite Store (+ optional AdvisorQueryRequest)",
            output_contract="list[RemediationAction] (to SafetyValidator) + AdvisorQueryResponse (NL Q&A)",
            evidence_contract=[
                "Matched `runbook_id` with RRF score, active-value TreeSHAP rationale, `confidence`, `expected_impact`, and `estimated_recovery_min`",
                "Explicit `tools_used` transparency chips on every NL Advisor answer",
                "100% SQLite-verified `cited_log_ids` strictly capped at `<= snapshot.window_end` + active `source_tier` (`local_ollama` | `deterministic_offline`)",
            ],
            validation_protocol=[
                "Strict temporal cutoff (`timestamp <= snapshot.window_end`) preventing future-window log leakage",
                "Active-only TreeSHAP query enrichment ensuring only non-zero positive drivers influence runbook ranking",
                "Graceful degradation tested under unreachable Ollama & `AIR_GAP_MODE=true` (`tests/test_advisor_safety.py`)",
            ],
            delegation_targets=["Guardrail: SafetyValidator"],
        ),
        AgentManifest(
            agent_id="safety_validator_agent",
            agent_name="Guardrail: SafetyValidator",
            step_order=6,
            role=AGENT_ROLES["safety_validator_agent"],
            goal=(
                "Enforce deterministic, unbypassable operational safety and citation-grounding policies on every "
                "recommended remediation before it reaches the operator UI or API."
            ),
            backstory=(
                "An uncompromising industrial safety compliance officer modeled after Bosch mission-critical safety gates. "
                "Probabilistic ML models and LLMs are never permitted to issue unchecked destructive commands or fabricate "
                "log evidence; every action must pass your 4 deterministic checks or be clamped/blocked with an explicit audit reason."
            ),
            system_prompt=(
                "ROLE: Deterministic Remediation Safety & Grounding Auditor (Mandatory Post-Advisor Guardrail).\n"
                "MISSION: Audit every `RemediationAction` deterministically in Python (never delegated to an LLM).\n"
                "NON-NEGOTIABLE POLICY RULES:\n"
                "1. CITATION GROUNDING: Verify 100% of `cited_log_ids` against SQLite WAL; strip any hallucinated/missing IDs and attach verified fallbacks.\n"
                "2. ALLOWLIST & DESTRUCTIVE BLOCK: `BLOCKED` if `action_type` is outside the 7-action allowlist or command contains forbidden destructive tokens (`rm -rf`, `drop database`, `mkfs`, `shutdown`, etc.).\n"
                "3. BLAST-RADIUS & CONFIDENCE CLAMP: `CLAMPED_HUMAN_APPROVAL` for any mutating action on Tier-0 stateful services (`postgres-state-db`, `redis-session-cache`, `redis`), any `rollback_version`, or confidence < `safety_confidence_clamp` (0.75).\n"
                "4. ANTI-FLAPPING COOLDOWN: `CLAMPED_HUMAN_APPROVAL` if a `graceful_restart` repeats within `restart_cooldown_minutes` (10m) — separated from read-only playback (`record_execution=False`)."
            ),
            llm_config=AgentLLMConfig(
                execution_mode="deterministic_guardrail",
                llm_model="none (100% deterministic Python policy engine — immune to prompt injection)",
                provider="local_cpu_deterministic",
                temperature=None,
                timeout_seconds=None,
                air_gap_fallback="100% deterministic policy execution (always enforced, online or air-gapped)",
                why_this_engine=(
                    "Using an LLM to judge its own safety is vulnerable to prompt injection and nondeterminism; "
                    "industrial/SRE guardrails must be formally verifiable, deterministic code."
                ),
            ),
            tools=[
                AgentToolSpec(
                    name="sqlite_citation_verifier",
                    kind="guardrail_rule",
                    description="Batch-verifies 100% of `cited_log_ids` against `LogPulseStore.verify_log_ids()` and strips unverified IDs.",
                ),
                AgentToolSpec(
                    name="action_allowlist_and_destructive_blocker",
                    kind="guardrail_rule",
                    description="Enforces 7-action allowlist and blocks forbidden destructive shell/SQL tokens.",
                ),
                AgentToolSpec(
                    name="tier0_blast_radius_and_confidence_clamper",
                    kind="guardrail_rule",
                    description="Clamps Tier-0 stateful mutations, rollbacks, and sub-threshold confidence (<0.75) to human approval.",
                ),
                AgentToolSpec(
                    name="restart_antiflapping_cooldown",
                    kind="guardrail_rule",
                    description="Tracks per-(case_id, service) restart cooldowns with stateless read-only scrubbing protection.",
                ),
            ],
            input_contract="list[RemediationAction] + verified window fallback_log_ids + runtime safety thresholds",
            output_contract="Validated list[RemediationAction] (`safety_status`, `safety_reason`, verified `cited_log_ids`) + audit stats",
            evidence_contract=[
                "Explicit `safety_status` (`APPROVED`, `CLAMPED_HUMAN_APPROVAL`, or `BLOCKED`) on every remediation card",
                "Human-readable `safety_reason` detailing every triggered policy rule or stripped hallucinated citation",
                "Live cumulative guardrail telemetry (`safety_clamps_total`, `safety_blocks_total`, `stripped_citations`)",
            ],
            validation_protocol=[
                "Unit-tested against hallucinated log_id injection, destructive `rm -rf`/`drop database` commands, Tier-0 DB restarts, low confidence, and restart flapping (`tests/test_advisor_safety.py`)",
                "Read-only `GET /snapshot` playback passes `record_execution=False` so timeline scrubbing never mutates cooldown state",
            ],
            delegation_targets=["FastAPI REST Snapshot -> Material UI v6 Dashboard"],
        ),
    ]


VALIDATION_LAYERS: list[ValidationLayerSpec] = [
    ValidationLayerSpec(
        layer="Layer 1 — Data Integrity & Zero-Leakage Validation",
        scope="Ingestion, Parsing & Label Splitting (`backend/ingest/`, `backend/ml/splits.py`)",
        method=(
            "Enforces strict separation between feature extraction and ground-truth labels; verifies every "
            "`TelemetryWindow.sample_log_ids` entry exists in SQLite WAL and audits missingness/schema quality."
        ),
        acceptance_gate="0 label columns in parsers/features; 100% SQLite referential integrity (199,513 / 199,513 IDs).",
        evidence_artifact="data/processed/v2/data_quality_report.json + tests/test_ingest.py (11 tests)",
    ),
    ValidationLayerSpec(
        layer="Layer 2 — Offline Multi-Domain Holdout & LOSO ML Validation",
        scope="AnomalyAgent, CorrelationAgent & PredictorAgent (`backend/ml/evaluate.py`)",
        method=(
            "Strict chronological purged splits (gap=15m) across 5 real domains / 8 holdouts (AIOpsArena Single & Complex, "
            "BGL, HDFS_v1, Hadoop, OpenStack) PLUS Leave-One-Scenario-Out (LOSO) ablation against Static 3-Sigma and "
            "Uncorrelated IsolationForest baselines."
        ),
        acceptance_gate="Real holdouts & scenarios strictly separated; Benign-Spike FPR = 0.0%; RCA Top-1 = 100%; 8/8 SHA-256 weights verified.",
        evidence_artifact="data/processed/v2/eval_unified.json + models/v2/sha256sums.txt + tests/test_agents_ml.py (9 tests)",
    ),
    ValidationLayerSpec(
        layer="Layer 3 — Runtime Evidence & Temporal Grounding Validation",
        scope="Live Pipeline Execution & NL AI Advisor (`backend/agents/advisor.py`, `graph.py`)",
        method=(
            "Every NL Advisor query runs 4 deterministic read-only tools strictly capped at `timestamp <= snapshot.window_end` "
            "(preventing future-window leakage), enforces monotone LightGBM constraints so zero-valued features cannot yield "
            "positive failure SHAP, and verifies all cited `log_id`s against SQLite."
        ),
        acceptance_gate="0 future-window log leakage; 100% verified `cited_log_ids`; instant (<5 ms) offline fallback on Ollama timeout or Air-Gap.",
        evidence_artifact="AgentTraceStep.evidence_produced & validation_checks + tests/test_advisor_safety.py",
    ),
    ValidationLayerSpec(
        layer="Layer 4 — Deterministic Post-Advisor Safety Gate & Edge Runtime Validation",
        scope="SafetyValidator Guardrail, FastAPI API & 1-CPU/512MB Docker (`backend/agents/safety.py`, `docker/`)",
        method=(
            "Runs 4 deterministic safety rules (citation verification, action allowlist + destructive token blocker, "
            "Tier-0/rollback/confidence clamp, anti-flapping cooldown) on every action and validates end-to-end RAM/latency "
            "inside a resource-capped Docker container."
        ),
        acceptance_gate="0 unverified citations or destructive commands pass; stateless playback cooldown; RAM < 512 MiB cap; p95 latency ~11 ms.",
        evidence_artifact="tests/test_api.py + tests/test_e2e_demo.py + docker/docker-compose.v2.yml",
    ),
]


def get_agent_manifest(
    agent_id: str,
    ollama_model: str = "qwen3.5:4b",
    ollama_base_url: str = "http://127.0.0.1:11434",
    ollama_timeout_seconds: float = 10.0,
    air_gap_mode: bool = False,
) -> AgentManifest:
    """Lookup a single CrewAI-style `AgentManifest` by `agent_id`."""
    for manifest in build_agent_manifests(
        ollama_model=ollama_model,
        ollama_base_url=ollama_base_url,
        ollama_timeout_seconds=ollama_timeout_seconds,
        air_gap_mode=air_gap_mode,
    ):
        if manifest.agent_id == agent_id:
            return manifest
    raise KeyError(f"Unknown agent_id: {agent_id}")


def build_crew_spec_response(
    orchestrator_mode: str,
    ollama_model: str,
    ollama_base_url: str,
    ollama_reachable: bool,
    ollama_timeout_seconds: float,
    air_gap_mode: bool,
    sha256_verified: bool,
) -> AgentCrewSpecResponse:
    """Build the full `GET /api/agents` multi-agent crew specification payload."""
    manifests = build_agent_manifests(
        ollama_model=ollama_model,
        ollama_base_url=ollama_base_url,
        ollama_timeout_seconds=ollama_timeout_seconds,
        air_gap_mode=air_gap_mode,
    )
    active_advisor_tier = (
        "deterministic_offline (AIR_GAP_MODE=true)"
        if air_gap_mode
        else (f"local_ollama ({ollama_model})" if ollama_reachable else "deterministic_offline (Ollama standby)")
    )
    return AgentCrewSpecResponse(
        crew_name="LogPulse Predictive Incident Intelligence Crew",
        orchestration_framework=f"{orchestrator_mode} (Conditional StateGraph)",
        agent_style="CrewAI-style Role / Goal / Backstory / System-Prompt + Typed Pydantic Tool Contracts",
        routing_policy=(
            "Agent 1 (ParserAgent) -> Agent 2 (AnomalyAgent) -> Conditional Gate: "
            "[elevated/anomalous] => Agent 3 (CorrelationAgent) -> Agent 4 (PredictorAgent) -> Agent 5 (AdvisorAgent) -> SafetyValidator; "
            "[nominal/benign] => Fast Nominal Path (skips heavy RCA/ML, issues RB-BENIGN inspect_only) -> SafetyValidator."
        ),
        llm_runtime={
            "strategy": "Hybrid Edge-ML Tools + Local Ollama LLM Synthesis + Instant Deterministic Offline Fallback",
            "active_advisor_tier": active_advisor_tier,
            "ollama_model": ollama_model,
            "ollama_base_url": ollama_base_url,
            "ollama_reachable": ollama_reachable,
            "ollama_timeout_seconds": ollama_timeout_seconds,
            "air_gap_mode": air_gap_mode,
            "cloud_llm_dependency": "None (0 external API keys; 100% localhost & air-gap resilient)",
            "ml_weights_sha256_verified": sha256_verified,
        },
        agents=manifests,
        validation_layers=VALIDATION_LAYERS,
    )
