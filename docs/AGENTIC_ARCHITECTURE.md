# LogPulse — Multi-Agentic AI Architecture (CrewAI-Style Specification)

> **System:** LogPulse: Predictive Incident Intelligence (BGSW AI Innovation Hackathon)  
> **Orchestration Runtime:** Conditional `langgraph.graph.StateGraph` (`backend/agents/graph.py` for `<10 ms` playback + `backend/agents/crew_runner.py` for live 6-node LLM crew investigations at `POST /api/cases/{case_id}/investigate`)  
> **Agent Persona Style:** CrewAI-style `Role` / `Goal` / `Backstory` / `System Prompt` + Typed Pydantic v2 Tool Contracts (`backend/agents/specs.py`, exposed live at `GET /api/agents`)  
> **LLM Strategy:** Two-Layer Hybrid Edge-ML Tools (`<10 ms/window`) + **Local Ollama (`qwen3.5:4b`, `think=false`, two-step mutually exclusive tool-calling + structured JSON)** + Instant (`<100 ms`) Deterministic Offline Fallback (`AIR_GAP_MODE=true` / `force_offline=true`, zero cloud API keys)

---

## 1. Why a Hybrid Multi-Agentic Crew (CrewAI-Style Personas + LangGraph StateGraph)?

Pure LLM-over-raw-logs architectures fail in industrial and microservice SRE environments for four reasons:
1. **Throughput & Edge Footprint:** Streaming 11.1M HDFS lines or 4.75M BGL lines through an LLM takes hours and blows past a `1 CPU / 512 MB` edge container cap.
2. **Hallucination Risk:** Unconstrained LLMs fabricate `log_id`s, invent timestamps, or propose destructive shell commands (`rm -rf`, `drop database`).
3. **Statistical Calibration:** LLMs cannot compute exact past-only Median/MAD thresholds, Order-1 Markov transition likelihoods, or mathematically exact TreeSHAP log-odds attributions.
4. **Determinism & Offline Resilience:** Campus Wi-Fi or factory floor air-gaps break cloud-only API chains.

**LogPulse's Solution:** A **6-member specialist Multi-Agent Crew** (5 core intelligence agents + 1 mandatory deterministic safety auditor), formally defined with CrewAI-style **Roles, Goals, Backstories, System Prompts, Tools, Evidence Contracts, and Validation Protocols**, orchestrated by a conditional **LangGraph `StateGraph`**:

```mermaid
flowchart LR
    RAW["Raw Logs / Metrics / Traces\n(AIOpsArena, BGL, HDFS_v1,\nHadoop, OpenStack, Uploads)"] --> A1
    A1["#1 ParserAgent\nRole: Log Ingestion & Normalization Specialist\nEngine: Drain3 + Regex + SQLite WAL"] --> A2
    A2["#2 AnomalyAgent\nRole: Multi-Channel Anomaly & Benign-Burst Analyst\nEngine: Past-Only MAD + Excess IF + Order-1 Markov"]
    A2 -- "Nominal / Benign Burst\n(Fast Path)" --> FAST["Fast Nominal Path\n(Skips RCA/ML; preserves topology;\nissues RB-BENIGN inspect_only)"]
    A2 -- "Anomalous / Early Warning\n(Incident Path)" --> A3
    A3["#3 CorrelationAgent\nRole: Cross-Service Root-Cause Graph Investigator\nEngine: NetworkX DAG + Trace Edges + YAML"] --> A4
    A4["#4 PredictorAgent\nRole: Predictive Failure & Explainable Risk Forecaster\nEngine: Monotone LightGBM + Exact TreeSHAP + Holt TTF"] --> A5
    A5["#5 AdvisorAgent\nRole: Principal Remediation & NL SRE Advisor\nEngine: Hybrid BM25+TF-IDF RRF + 4 Tools +\nLocal Ollama (qwen3.5:4b, think=false) -> Offline Synthesizer"] --> SG
    FAST --> SG
    SG["#6 Guardrail: SafetyValidator\nRole: Deterministic Safety & Grounding Auditor\nEngine: 4 Deterministic Policy Rules (Prompt-Injection Immune)"] --> UI["FastAPI REST (/api/*)\n+ Material UI v6 Dashboard"]
```

---

## 2. Which LLMs Are Used (and Why)?

LogPulse runs a **two-layer hybrid multi-agent architecture**:
1. **Deterministic Edge-ML Layer (`GET /api/cases/{id}/snapshot`, `<10 ms`):** Runs Drain3, per-domain calibrated MAD/IsolationForest/Markov, NetworkX causal DAG, SHA-256 verified Monotone LightGBM + exact native TreeSHAP + damped Holt TTF, Hybrid BM25+TF-IDF RRF runbooks, and `SafetyValidator` at sub-10 ms edge latency for live timeline scrubbing.
2. **True 5-Agent Two-Step LLM Crew Layer (`POST /api/cases/{id}/investigate`, `backend/agents/crew_runner.py`):** Runs all 5 specialist agents through a 6-node `langgraph.graph.StateGraph` using **Local Ollama (`qwen3.5:4b`, `think=false`)** with strict mutual exclusion between **Step 1 (allowlisted tool calling + baseline safety-net)** and **Step 2 (structured `AgentSynthesisPayload` JSON separating `observed_facts` vs. `hypotheses`)**, followed by deterministic Python anti-hallucination evidence stripping and Node 6 `SafetyValidator`.

| Agent | Execution Mode | Model / Engine Used | Allowlisted Crew Tools (`backend/agents/tools.py`) | Air-Gap / Offline Fallback |
| :--- | :--- | :--- | :--- | :--- |
| **#1 `ParserAgent`** | **`hybrid_ml_and_llm`** | Drain3 + regex + SQLite WAL **+** Local Ollama `qwen3.5:4b` (two-step, `think=false`) | `get_window_telemetry`, `query_window_logs` (`<= window_end`) | Instant deterministic grounded synthesis over SQLite/window tools |
| **#2 `AnomalyAgent`** | **`hybrid_ml_and_llm`** | Past-Only MAD + `IsolationForest` + Order-1 Markov **+** Local Ollama `qwen3.5:4b` (`think=false`) | `get_anomaly_findings`, `check_benign_burst_status` | 6 local joblib domain models + deterministic synthesis |
| **#3 `CorrelationAgent`** | **`hybrid_ml_and_llm`** | `NetworkX` weighted causal DAG + lead-lag scorer **+** Local Ollama `qwen3.5:4b` (`think=false`) | `get_causal_graph_rca`, `get_incident_timeline` | 100% local NetworkX + YAML + deterministic synthesis |
| **#4 `PredictorAgent`** | **`hybrid_ml_and_llm`** | Monotone `LightGBM` + exact `TreeSHAP` + Damped Holt TTF **+** Local Ollama `qwen3.5:4b` (`think=false`) | `get_failure_prediction_shap`, `get_ttf_and_data_limitations` | SHA-256 verified weights → analytical fallback + deterministic synthesis |
| **#5 `AdvisorAgent`** | **`hybrid_ml_and_llm`** | Hybrid BM25/TF-IDF RRF + SQLite verifier **+** Local Ollama `qwen3.5:4b` (`think=false`) | `search_sre_runbooks`, `verify_cited_log_ids` (`<= window_end`) | Instant (`<5 ms`) intent-aware deterministic Offline Synthesizer |
| **#6 `SafetyValidator`** | **`deterministic_guardrail`** | **None (100% LLM-free)** — 4 deterministic Python policy rules + cross-crew hallucination audit | `sqlite_citation_verifier`, `action_allowlist_and_destructive_blocker`, `tier0_blast_radius_and_confidence_clamper`, `restart_antiflapping_cooldown` | 100% deterministic local policy engine (immune to prompt injection) |

> **Configurable Local LLM:** `OLLAMA_MODEL` (default `qwen3.5:4b`), `OLLAMA_BASE_URL` (`http://127.0.0.1:11434`), `OLLAMA_TIMEOUT_SECONDS` (`10.0s` for single-turn Advisor Q&A), `OLLAMA_AGENT_TIMEOUT_SECONDS` (`25.0s` per crew agent step), and `AIR_GAP_MODE` are configurable via `.env` or `PATCH /api/system/config`, inspected at `GET /api/agents`, and invoked live from Tab 1 (`Live 5-Agent LLM Crew Investigation`).

---

## 3. Complete CrewAI-Style Agent Roster (Roles, Goals, Backstories, System Prompts, Tools, Evidence & Validation)

All 6 manifests live in [`backend/agents/specs.py`](../backend/agents/specs.py), execute via [`backend/agents/graph.py`](../backend/agents/graph.py), and render live in the **Multi-Agent Crew Inspector** (`Benchmarks` Tab → Section D and `Incident Demo` Tab → Live Crew Trace).

### Agent 1: `ParserAgent` (`parser_agent`)
- **Role:** Log Ingestion & Structural Normalization Specialist
- **Goal:** Transform raw heterogeneous application and infrastructure logs (`OpenStack`, `HDFS_v1`, `BGL`, `Hadoop`, `AIOpsArena`, JSONL, Syslog, custom uploads) into canonical structured events, Drain3 templates, and leak-free 1-minute dense telemetry windows indexed in SQLite WAL.
- **Backstory:** A battle-tested observability data engineer who refuses to let unstructured log noise or missing metrics blind downstream detectors. Trained across cloud microservices, HPC supercomputers, and distributed storage clusters, you normalize every line into auditable schemas while preserving exact raw `log_id` provenance and strictly excluding ground-truth label columns.
- **System Prompt Charter:**
  ```text
  ROLE: Log Ingestion & Structural Normalization Specialist (Agent 1).
  MISSION: Parse raw log streams into `NormalizedLogEvent` records and dense 1-minute `TelemetryWindow` grids.
  CONSTRAINTS:
  - Mask dynamic tokens (`<BLK>`, `<TRACE>`, `<UUID>`, `<IP>`, `<HEX>`, `<NUM>`) via Drain3 to mine canonical `template_id`s.
  - Extract `timestamp`, `service`, `severity`, `error_code`, `trace_id`, `entity_id`, `latency_ms`, `cpu_pct`, `mem_pct`.
  - Never read ground-truth label files or alert tag columns into features (zero label leakage).
  - Preserve `sample_log_ids` in every `TelemetryWindow` so 100% of downstream findings trace back to exact SQLite rows.
  ```
- **Tools:** `drain3_template_miner`, `multi_format_log_parsers`, `dense_window_aggregator`, `sqlite_wal_log_store`
- **I/O Contract:** Raw logs/metrics/traces → `list[TelemetryWindow]` + `list[NormalizedLogEvent]` + `EntitySession` Parquet
- **Evidence Produced:** Canonical `log_id`, Drain3 `template_id`/`template_text`, per-window `sample_log_ids`, `error_rate`, `p95_latency_ms`, `cpu_mean_pct`, `mem_mean_pct`, `consecutive_silent_mins`
- **Validation:** `199,513 / 199,513` (`100%`) `sample_log_ids` verified in SQLite WAL; zero label columns read; `tests/test_ingest.py` (`11` tests).

---

### Agent 2: `AnomalyAgent` (`anomaly_agent`)
- **Role:** Unsupervised Multi-Channel Anomaly & Benign-Burst Analyst
- **Goal:** Detect early-warning degradation, error spikes, latency/resource drift, silence outages, and abnormal template sequences across 3 orthogonal channels while suppressing benign traffic bursts (`0.0%` benign FPR).
- **Backstory:** A skeptical statistical SRE analyst who hates alert fatigue. You never rely on a single fragile static 3-sigma threshold that fires on every scheduled traffic burst; instead you cross-check past-only robust MAD/silence, excess IsolationForest multivariate shifts gated by a Benign-Burst Filter, and Order-1 Markov template-sequence likelihoods before escalating to heavy RCA.
- **System Prompt Charter:**
  ```text
  ROLE: Unsupervised Multi-Channel Anomaly & Benign-Burst Analyst (Agent 2).
  MISSION: Score each `(window_index, service)` using strictly past-only calibrated detectors and route the LangGraph pipeline.
  CONSTRAINTS:
  - Channel 1: Past-only rolling Median/MAD drift + `heartbeat_missing` / `consecutive_silent_mins` outage detection.
  - Channel 2: Excess `IsolationForest` score calibrated on clean domain baseline + explicit Benign-Burst Gate
    (suppress pure volume spikes when error_rate, latency, and unseen templates stay nominal -> `BENIGN_SPIKE_SUPPRESSED`).
  - Channel 3: Order-1 Markov template-sequence transition scorer + lifecycle duration checks for entity sessions.
  - Emit `channel_scores`, `metric_evidence`, and `evidence_log_ids` for every finding. Route nominal/benign windows to the fast path.
  ```
- **Tools:** `ch1_past_only_mad_and_silence`, `ch2_excess_iforest_benign_gate`, `ch3_order1_markov_sequence`, `langgraph_conditional_router`
- **I/O Contract:** `list[TelemetryWindow]` → `list[AnomalyFinding]` + LangGraph conditional route (`incident` | `nominal`)
- **Evidence Produced:** 3-channel score breakdown (`ch1_metric_silence`, `ch2_iforest`, `ch3_markov_sequence`), `metric_evidence`, `evidence_log_ids`, `BENIGN_SPIKE_SUPPRESSED` category
- **Validation:** Strictly past-only rolling baseline; per-domain calibration across 6 domains; `0.0%` Benign-Spike FPR; HDFS Ch3 `0.984` AUROC, OpenStack `0.996` AUROC (`4/4` VMs).

---

### Agent 3: `CorrelationAgent` (`correlation_agent`)
- **Role:** Cross-Service Root-Cause Graph Investigator
- **Goal:** Correlate anomalous services across time, distributed traces, and service topology to isolate the single upstream root-cause service, quantify propagation lag, and construct an auditable incident timeline.
- **Backstory:** A distributed systems architect skilled at untangling cascading microservice outages. When five services light up simultaneously, you separate origin faults from downstream victims by combining OpenTelemetry trace call graphs, YAML service metadata (environment, version, tier), shared trace IDs, and temporal lead-lag.
- **System Prompt Charter:**
  ```text
  ROLE: Cross-Service Root-Cause Graph Investigator (Agent 3).
  MISSION: Build a directed NetworkX Causal Evidence DAG and rank candidate root-cause services.
  CONSTRAINTS:
  - Enrich every service node with `environment`, `version`, `tier`, `status`, and `first_anomaly_window`.
  - Combine trace-inferred edges (`edge_source='trace'`) with `service_dependencies.yaml` topology (`edge_source='topology'`).
  - Score root causes using temporal precedence (`lag_minutes >= 0`), anomaly intensity, upstream centrality, and shared trace count.
  - Produce a focused chronological `timeline` over active incident windows `[w-12..w]` with clickable `log_ids`.
  ```
- **Tools:** `networkx_causal_dag_builder`, `topology_metadata_enricher`, `temporal_lead_lag_scorer`, `incident_timeline_builder`
- **I/O Contract:** Windows `[w-30..w]` + `AnomalyFinding`s + trace edges + YAML → `CorrelationResult`
- **Evidence Produced:** `root_cause_service`, `root_cause_confidence`, `propagation_path`, directed `causal_edges` (`lag_minutes`, `shared_traces`, `edge_source`, `evidence`), enriched `ServiceNodeHealth`, focused `[w-12..w]` `timeline` with `log_ids`
- **Validation:** `7/7` (`100%`) Top-1 RCA across real AIOpsArena fault episodes + `4/4` (`100%`) Top-1 RCA on controlled scenarios.

---

### Agent 4: `PredictorAgent` (`predictor_agent`)
- **Role:** Predictive Failure & Explainable Risk Forecaster
- **Goal:** Forecast impending failures within a 15-minute horizon (`High`/`Medium`/`Low` risk), estimate Time-to-Failure (TTF) on saturating metrics, and explain every prediction with exact TreeSHAP feature drivers.
- **Backstory:** A quantitative ML reliability engineer who refuses black-box risk scores. You pair monotone-constrained LightGBM classifiers (handling heterogeneous missing metrics natively as NaN) with exact native TreeSHAP log-odds attributions and damped Holt linear-trend TTF forecasting — and verify SHA-256 weight integrity before trusting any artifact.
- **System Prompt Charter:**
  ```text
  ROLE: Predictive Failure & Explainable Risk Forecaster (Agent 4).
  MISSION: Predict incident failure probability, assign `High`/`Medium`/`Low` risk, forecast TTF, and compute exact TreeSHAP.
  CONSTRAINTS:
  - Verify model artifact integrity via `models/v2/sha256sums.txt`; degrade safely to calibrated analytical fallback on mismatch.
  - Enforce LightGBM `monotone_constraints` (+1 on risk-increasing features) so zero/inactive signals never produce false positive SHAP.
  - Compute exact TreeSHAP via native `pred_contrib=True` (<1 ms, zero approximation noise).
  - Estimate `ttf_minutes` using damped Holt linear trend (`phi=0.85`) only when a saturation metric exhibits sustained upward slope.
  ```
- **Tools:** `sha256_model_integrity_verifier`, `monotone_lightgbm_classifier`, `exact_native_treeshaP`, `damped_holt_ttf_forecaster`
- **I/O Contract:** Windows + `AnomalyFinding`s + `CorrelationResult` → `FailurePrediction`
- **Evidence Produced:** `failure_probability`, `risk_level` (`High`/`Medium`/`Low`), Top-5 exact `shap_drivers` (`feature`, `display_name`, observed `value`, `shap_impact`), `ttf_minutes` + `ttf_metric`, `risk_pattern`
- **Validation:** `8/8` SHA-256 verified weights; monotone-constraint TreeSHAP regression tests; 5-domain real holdouts (`AIOps C2 AUROC=0.997`, `HDFS AUROC=1.000`, `OpenStack AUROC=0.996`) + 5-Scenario LOSO (`F1=0.916`, `14.0m` avg lead time).

---

### Agent 5: `AdvisorAgent` (`advisor_agent`) — *Active Local LLM Agent*
- **Role:** Principal Incident Remediation & Natural-Language SRE Advisor
- **Goal:** Retrieve grounded SRE remediation playbooks (confidence, expected impact, recovery time) and answer natural-language operator questions using 4 read-only investigation tools and Local Ollama with instant offline fallback.
- **Backstory:** A Principal Site Reliability Engineer who never guesses or hallucinates a fix. Before recommending any remediation or answering an operator query, you invoke 4 read-only evidence tools (SQLite log search, Causal RCA Graph, TreeSHAP Drivers, and Hybrid BM25+TF-IDF Runbooks), then synthesize concise, citation-backed guidance via Local Ollama — or an instant deterministic offline synthesizer if air-gapped.
- **Active System Prompt (sent verbatim to Local Ollama `/api/chat` in `backend/agents/advisor.py`):**
  ```text
  ROLE: Principal Incident Remediation & Natural-Language SRE Advisor (Agent 5 in the LogPulse multi-agent crew).
  GOAL: Synthesize accurate, actionable incident explanations and remediation guidance grounded 100% in verified tool outputs.
  OPERATING RULES:
  1. Answer in 3-5 crisp, executive Markdown bullet points directly addressing the operator's question.
  2. Ground EVERY claim in the JSON evidence provided from Agents 1-4 (SQLite logs, NetworkX Causal RCA Graph,
     LightGBM exact TreeSHAP drivers, Damped Holt TTF, and Hybrid BM25+TF-IDF Runbooks).
  3. STRICT EVIDENCE RULE: NEVER invent or extrapolate log IDs, timestamps, services, metrics, error codes, or commands.
     Only cite `log_id` values present verbatim in `verified_log_ids` (all pre-verified <= `window_end` in SQLite).
  4. SAFETY AWARENESS: Explicitly note when `SafetyValidator` clamped an action to `CLAMPED_HUMAN_APPROVAL`
     (e.g., Tier-0 stateful DB/cache, rollback, confidence < threshold, or restart cooldown) or `BLOCKED` a command.
  5. If evidence indicates `BENIGN_SPIKE_SUPPRESSED` or nominal health, state clearly that no intrusive remediation is needed.
  ```
- **Tools:** `hybrid_bm25_tfidf_rrf_runbooks`, `tool_query_logs`, `tool_get_rca_summary`, `tool_get_shap_drivers`, `local_ollama_chat_synthesizer` (`qwen3.5:4b`)
- **I/O Contract:** `CorrelationResult` + `FailurePrediction` + `AnomalyFinding`s + SQLite (+ `AdvisorQueryRequest`) → `list[RemediationAction]` + `AdvisorQueryResponse`
- **Evidence Produced:** Matched `runbook_id` + RRF score + TreeSHAP rationale, `confidence`, `expected_impact`, `estimated_recovery_min`, `tools_used` chips, `cited_log_ids` (`<= window_end`), `llm_model`, `validation_summary`
- **Validation:** Strict temporal cutoff (`timestamp <= snapshot.window_end`, zero future-window leakage); active-only SHAP query enrichment; graceful fallback verified under unreachable Ollama & `AIR_GAP_MODE=true`.

---

### Agent 6 (Mandatory Guardrail): `SafetyValidator` (`safety_validator_agent`)
- **Role:** Deterministic Remediation Safety & Grounding Auditor
- **Goal:** Enforce deterministic, unbypassable operational safety and citation-grounding policies on every recommended remediation before it reaches the operator UI or API.
- **Backstory:** An uncompromising industrial safety compliance officer modeled after Bosch mission-critical safety gates. Probabilistic ML models and LLMs are never permitted to issue unchecked destructive commands or fabricate log evidence; every action must pass your 4 deterministic checks or be clamped/blocked with an explicit audit reason.
- **Policy Charter (executed 100% deterministically in `backend/agents/safety.py`):**
  ```text
  ROLE: Deterministic Remediation Safety & Grounding Auditor (Mandatory Post-Advisor Guardrail).
  MISSION: Audit every `RemediationAction` deterministically in Python (never delegated to an LLM).
  NON-NEGOTIABLE POLICY RULES:
  1. CITATION GROUNDING: Verify 100% of `cited_log_ids` against SQLite WAL; strip any hallucinated/missing IDs and attach verified fallbacks.
  2. ALLOWLIST & DESTRUCTIVE BLOCK: `BLOCKED` if `action_type` is outside the 7-action allowlist or command contains forbidden destructive tokens (`rm -rf`, `drop database`, `mkfs`, `shutdown`, etc.).
  3. BLAST-RADIUS & CONFIDENCE CLAMP: `CLAMPED_HUMAN_APPROVAL` for any mutating action on Tier-0 stateful services (`postgres-state-db`, `redis-session-cache`, `redis`), any `rollback_version`, or confidence < `safety_confidence_clamp` (0.75).
  4. ANTI-FLAPPING COOLDOWN: `CLAMPED_HUMAN_APPROVAL` if a `graceful_restart` repeats within `restart_cooldown_minutes` (10m) — separated from read-only playback (`record_execution=False`).
  ```
- **Tools:** `sqlite_citation_verifier`, `action_allowlist_and_destructive_blocker`, `tier0_blast_radius_and_confidence_clamper`, `restart_antiflapping_cooldown`
- **Evidence Produced:** `safety_status` (`APPROVED` | `CLAMPED_HUMAN_APPROVAL` | `BLOCKED`), `safety_reason`, audited `cited_log_ids`, cumulative telemetry counters (`safety_clamps_total`, `safety_blocks_total`).

---

## 4. "Evidence for Everything" Provenance Chain

Every single alert, graph edge, risk score, remediation card, and NL Advisor bullet in LogPulse carries machine-verifiable evidence linked back to SQLite WAL:

| Pipeline Stage | Output Claim | Verifiable Evidence Attached |
| :--- | :--- | :--- |
| **Agent 1 (`ParserAgent`)** | Structured event & 1-min telemetry window | Exact SQLite `log_id`, Drain3 `template_id` & `template_text`, `sample_log_ids[]` |
| **Agent 2 (`AnomalyAgent`)** | Anomaly / Early Warning / Benign Burst Suppressed | `channel_scores` (`ch1`, `ch2`, `ch3`), `metric_evidence` (`error_rate`, `p95_latency_ms`, `cpu`, `mem`, `silence`), `evidence_log_ids[]` |
| **Agent 3 (`CorrelationAgent`)** | Root cause service & cascade order | `root_cause_confidence`, `propagation_path[]`, `causal_edges[]` (`lag_minutes`, `shared_traces`, `edge_source`, `evidence`), chronological `timeline[]` with clickable `log_ids[]` |
| **Agent 4 (`PredictorAgent`)** | `High`/`Medium`/`Low` risk + TTF forecast | `failure_probability`, Top-5 exact `shap_drivers[]` (`value`, signed `shap_impact`), `ttf_minutes` + `ttf_metric`, `model_variant`, SHA-256 checksum status |
| **Agent 5 (`AdvisorAgent`)** | Recommended fix + NL Advisor answer | `runbook_id`, RRF score, active SHAP rationale, `confidence`, `expected_impact`, `estimated_recovery_min`, `tools_used[]`, `cited_log_ids[]`, `llm_model`, `validation_summary` |
| **Agent 6 (`SafetyValidator`)** | `APPROVED` / `CLAMPED_HUMAN_APPROVAL` / `BLOCKED` | Explicit `safety_reason`, SQLite-verified `cited_log_ids[]` (`stripped_citations` audit count), live clamp/block telemetry |

---

## 5. How Validation Is Done (4-Layer Offline + Runtime Verification Architecture)

1. **Layer 1 — Data Integrity & Zero-Leakage Validation (`backend/ingest/`, `backend/ml/splits.py`):**
   - Ground-truth files (`groundtruth.json`, `anomaly_labels.txt`, `anomaly_label.csv`, `abnormal_label.txt`, and BGL's leading alert column) are read **only** in `splits.py` and `evaluate.py` — never in parsers or feature builders.
   - `199,513 / 199,513` (`100%`) of `TelemetryWindow.sample_log_ids` are verified present in `logpulse_v2.db`.
   - Automated checks in `data/processed/v2/data_quality_report.json` and `tests/test_ingest.py`.
2. **Layer 2 — Offline Multi-Domain Holdout & LOSO ML Validation (`backend/ml/evaluate.py`):**
   - **Real Held-Out Benchmarks (5 real domains / 8 holdouts):** Chronological purged splits (`gap=15m`) on AIOpsArena Single/Complex (`C1/C2`), BGL (`25%` test = `68.7k` rows), HDFS_v1 (`40%` test = `229.7k` blocks), stratified small-N holdout on Hadoop (`48` jobs), and cross-day VM entity holdout on OpenStack (`198` VMs).
   - **Controlled Ablation (Leave-One-Scenario-Out):** Compares `Static 3-Sigma Threshold` vs. `Uncorrelated IsolationForest` vs. `LogPulse 5-Agent Pipeline` (`F1=91.6%`, `Benign FPR=0.0%`, `14.0m` avg lead-time, `100%` RCA Top-1).
   - **Artifact Integrity:** `models/v2/sha256sums.txt` verifies `8/8` serialized models on startup with automatic analytical fallback on mismatch.
3. **Layer 3 — Runtime Evidence & Temporal Grounding Validation (`backend/agents/advisor.py`, `graph.py`):**
   - `tool_query_logs()` and `verified_log_ids` enforce strict `timestamp <= snapshot.window_end` cutoff — eliminating future-window log leakage during early-warning scrubbing (`W18`).
   - LightGBM `MONOTONE_CONSTRAINTS` (`+1` on 10 risk-increasing features) mathematically prevents zero-valued inactive signals from contributing positive failure SHAP.
   - Every `AgentTraceStep` emits live `tools_invoked`, `evidence_produced`, and `validation_checks` inspected directly in the UI.
4. **Layer 4 — Deterministic Post-Advisor Safety Gate & Edge Runtime Validation (`backend/agents/safety.py`, `docker/`):**
   - Mandatory deterministic verification of 100% `cited_log_ids`, 7-action allowlist, destructive command blocking, Tier-0 stateful/rollback/confidence clamping, and stateless read-only playback (`record_execution=False`).
   - Verified end-to-end inside resource-capped Docker (`--cpus="1.0" --memory="512m"`, `AIR_GAP_MODE=true`) and `tests/test_advisor_safety.py`, `tests/test_api.py`, `tests/test_e2e_demo.py`.
