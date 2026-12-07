# System Architecture — LogPulse: Predictive Incident Intelligence (Velocity + Demo-Reliability Lock)

> **Status:** **LOCKED — Dec 7, 2026 Kickoff (Velocity & Demo-Reliability Stack)** (`LogPulse: Predictive Incident Intelligence`).  
> Optimized for rapid 5-person execution, zero external daemon fragility, deterministic live demo playback, and clean Dec 9 paper-whiteboard defense.

---

## 1. Architectural Principles
1. **Paper-Sketchable 5-Agent Modularity (Dec 9 Interview Constraint):** Exactly **5 standalone typed Python Agent classes** orchestrated via a thin **LangGraph-compatible DAG runner** (`src/core/graph.py` — uses `langgraph.graph.StateGraph` when installed and falls back automatically to native typed execution offline), giving each of our 5 teammates a clean 1:1 boundary.
2. **Deterministic Demo Playback Over Fragile Wall-Clock Streams:** Expose logs as indexed sliding windows controlled by **1-Click Scenario Presets**, a **Timeline Scrubber (`T-20m → Crash`)**, and optional **`1s` Auto-Play** over stateless FastAPI REST endpoints—eliminating WebSocket race conditions and mid-pitch state desyncs.
3. **Probabilistic vs. Deterministic Separation:** Isolate ML/RAG/LLM outputs (`AnomalyAgent`, `PredictorAgent`, `AdvisorAgent`) from a mandatory **Deterministic Safety & Grounding Validator** (`src/safety/guardrails.py`) enforcing action allowlists, blast-radius confidence clamps, cooldowns, and `100%` `log_id` citation verification.
4. **Zero-Trap Local ML, ONNX & Air-Gap Resilience:** Zero C++/wheel traps (`no skl2onnx/numba/Neo4j/Kafka`). Pure-Python Drain-style regex template mining (`>40k lines/sec`), `scikit-learn` `IsolationForest` + EWMA drift, native `PyTorch`/`ONNX` `FP32` vs. `INT8` failure & TTF inference (`onnxruntime`, `intra_op_num_threads=2`), exact tabular **Shapley attributions** in pure NumPy (`<2 ms`), and a 3-tier Advisor cascade (`Fast Cloud LLM → Local Ollama → Deterministic Runbook Synthesizer`).

---

## 2. Locked Repository Structure
```text
.
├── GEMINI.md                  # Mandatory agent instructions, constraints & standards
├── README.md                  # One-command setup, LogHub/organizer attributions, Mermaid diagram & benchmarks
├── .env.example               # Thresholds, ports, AIR_GAP_MODE toggle, optional LLM/Ollama config
├── requirements.txt           # Lean dependency manifest (zero fragile C++ wheels)
├── docs/
│   ├── CONTEXT.md             # Kickoff resolutions, rules, Bosch alignment & open floor checks
│   ├── ARCHITECTURE.md        # Velocity-locked 5-agent design, schemas, safety rules & ADRs (this file)
│   ├── PLAN.md                # Two-day 5-member execution plan
│   ├── PROGRESS.md            # Session-to-session handoff log
│   └── KICKOFF_PROMPT.md      # Completed Day-1 lock specification
├── src/
│   ├── config.py              # Typed Pydantic Settings loaded from .env
│   ├── schemas.py             # Shared Pydantic v2 contracts across all 5 agents, safety, API & UI
│   ├── ingest/                # Agent 1 (ParserAgent): Pure-Python Drain template miner, windowing & SQLite WAL
│   │   ├── parser.py          # Multi-format parser (OpenStack/HDFS/BGL/JSONL/CSV) + regex Drain clusterer
│   │   ├── store.py           # SQLite WAL + in-memory indexed timeline store
│   │   └── scenarios.py       # Real attributed log slice loader & 5 deterministic scenario builders
│   ├── core/                  # Agents 2–5 + DAG/LangGraph orchestrator + classical baseline:
│   │   ├── baseline.py        # Classical 3-sigma Z-score & static threshold baseline (for ablation)
│   │   ├── anomaly.py         # Agent 2 (AnomalyAgent): IsolationForest + EWMA drift & benign-spike filter
│   │   ├── correlation.py     # Agent 3 (CorrelationAgent): YAML topology enricher & NetworkX causal RCA DAG
│   │   ├── predictor.py       # Agent 4 (PredictorAgent): ONNX FP32/INT8 Failure & TTF net + Exact Shapley XAI
│   │   ├── advisor.py         # Agent 5 (AdvisorAgent): Hybrid BM25+Vector RAG + Cloud/Ollama/Template NL Q&A
│   │   └── graph.py           # 5-Agent orchestrator (LangGraph StateGraph when present + native fallback)
│   ├── safety/                # Deterministic remediation policy clamp, citation verifier & cooldown guard
│   │   └── guardrails.py
│   ├── telemetry/             # Per-agent p50/p95 latency, process RAM, FP32 vs INT8 size & SHA-256 checker
│   │   └── tracker.py
│   └── api/                   # Stateless FastAPI REST routes (scenarios, scrubber, step, advisor, eval, telemetry)
│       └── main.py
├── ui/                        # 3-tab React + Vite + TypeScript + Tailwind + ReactFlow + Recharts dashboard
├── scripts/
│   ├── replay_or_seed.py      # Seed/verify all 5 scenarios & test custom log file ingestion
│   ├── train_export_onnx.py   # Train TemporalFailureNet, export FP32 & INT8 ONNX + models/sha256sums.txt
│   └── run_eval.py            # Reproducible CLI evaluation & ablation report -> data/eval_results.json
├── models/                    # FP32 & INT8 ONNX weights, scaler/detector artifacts & sha256sums.txt
├── data/
│   ├── raw_slices/            # Attributed OpenStack, HDFS, BGL & organizer log slices
│   ├── topology/              # service_dependencies.yaml (env, version, tier, upstream/downstream DAG)
│   └── runbooks/              # Curated SRE & industrial remediation playbooks (.md / .yaml)
├── tests/                     # Fast offline unit & end-to-end vertical-slice tests
└── docker/
    ├── Dockerfile.edge        # Resource-capped runtime container (--cpus="1.0" --memory="512m")
    └── docker-compose.yml     # Reproducible local container stack
```

---

## 3. Velocity-Locked Technology Stack
- **Backend & Orchestration:** Python `3.11.9`, `FastAPI`, `Pydantic v2`, 5 pure typed Python agent classes wired via `src/core/graph.py` (optional `LangGraph` `StateGraph` wrapper + zero-dependency native DAG runner).
- **Log Mining & Persistence:** Pure-Python Drain-style regex token masker (`<IP>`, `<UUID>`, `<BLK>`, `<HEX>`, `<NUM>`), in-memory indexed window timeline + `sqlite3` (WAL mode).
- **Anomaly, Failure ML, ONNX & XAI:** `scikit-learn` `IsolationForest` + EWMA drift (`Agent 2`); compact `PyTorch` `TemporalFailureNet` exported directly to **ONNX Runtime** `FP32` & `INT8` (`intra_op_num_threads=2`, `models/sha256sums.txt`) (`Agent 4`); exact baseline-comparison **Tabular Shapley Attributions** in pure NumPy (`<2 ms`).
- **Correlation & Runbook RAG:** `NetworkX 3.6` topology-guided temporal lead-lag (`Δt`) & trace-ID scorer (`Agent 3`); Hybrid **BM25 + Local TF-IDF / Embedded Qdrant (`fastembed`)** Reciprocal Rank Fusion over `data/runbooks/` (`Agent 5`).
- **Frontend (`ui/`):** **React + Vite + TypeScript + Tailwind CSS + `@xyflow/react` (ReactFlow) + `recharts` + `lucide-react`** talking to FastAPI over clean stateless REST endpoints (zero WebSocket desync risk).

---

## 4. Deployment & 3-Tab Live Demo Strategy
- **Primary Demo Target:** `localhost` (`uvicorn src.api.main:app --port 8000` + Vite/static React UI on `:5173` or served directly by FastAPI)—plus verified Docker edge config (`--cpus="1.0" --memory="512m"`).
- **3-Tab Operator & Judge Dashboard (`ui/`):**
  1. **Tab 1 — Live Incident Intelligence, Scrubber & ReactFlow RCA Graph:**
     - **Top Bar Playback Controls:** 1-Click Scenario Selector (5 official scenarios + custom `.log` upload), **Timeline Scrubber Slider (`Window 1 … N`, e.g., `T-20m → Outage`)**, `[⏭ Step]`, and `[▶ 1s Auto-Play]`.
     - **Visuals:** Interactive **ReactFlow Service Health & Causal Evidence Graph**, cross-service anomaly timeline, live normalized log stream with template badges, `High`/`Medium`/`Low` risk card with **Time-to-Failure (`ttf_minutes`)**, safety-verified remediation cards (`Confidence`, `Expected Impact`, `Recovery Time`, `Safety Status`), and **AI Advisor Natural-Language Chat**.
  2. **Tab 2 — Multi-Agent Pipeline Telemetry & Edge Footprint:**
     - Live 5-Agent + SafetyGate execution trace (`ms` per agent), rolling `p50`/`p95` latency, process RAM RSS vs. `512 MB` budget, `FP32` vs. `INT8` ONNX weight size & speed delta, SHA-256 checksum badge, Safety Guardrail clamp counter, and one-click **Offline / Air-Gap Mode** toggle.
  3. **Tab 3 — Quantitative Evaluation, Ablations & Shapley XAI:**
     - Live charts from `scripts/run_eval.py` (`data/eval_results.json`): `Static 3σ Threshold` vs. `Uncorrelated Isolation Forest` vs. `LogPulse 5-Agent Pipeline` (Precision, Recall, F1, Benign-Spike FPR, Early-Warning Lead-Time in minutes) + interactive **Shapley Feature Attribution** bars tied to raw log evidence.

---

## 5. Problem Statement & Scope Lock
- **Selected Track / Prompt Title:** **LogPulse: Predictive Incident Intelligence**.
- **Target Bosch Sector & Persona:** Platform SREs, Connected Factory (`Nexeed` / Bosch IoT Suite) Operations Engineers, and Mobility SDV Cloud-Edge Backend Teams.
- **Core Pain Point & Quantified Business Metric:** Shifts microservice troubleshooting from reactive post-crash log grepping to proactive prevention—delivering **10–20 min early failure lead-time**, **>65% reduction in benign-spike false alarms**, and **~40% faster MTTR** via safety-clamped runbook actions.
- **Explicit Non-Goals (Section 7 Constraints):** No Dynatrace/Grafana clone, no live prod write-backs, no Kubernetes/multi-cluster setups, zero shared venue network load.

---

## 6. High-Level System Design (5 Agents + Deterministic Safety Gate)

```mermaid
flowchart LR
    subgraph Ingest["Ingestion & Deterministic Scrubber"]
        DS["Attributed Log Slices (Organizer / OpenStack / HDFS / BGL)"]
        SC["5-Scenario Presets & Timeline Scrubber"]
        A1["Agent 1: ParserAgent (Regex-Drain Templates + Window Metrics)"]
        DS --> A1
        SC --> A1
    end

    subgraph Brain["5-Agent DAG Core (LangGraph / Native Typed Runner)"]
        A2["Agent 2: AnomalyAgent (IsolationForest + EWMA + Benign-Burst Gate)"]
        A3["Agent 3: CorrelationAgent (YAML Topology + NetworkX Causal DAG)"]
        A4["Agent 4: PredictorAgent (ONNX FP32/INT8 Risk + TTF + Shapley XAI)"]
        A5["Agent 5: AdvisorAgent (Hybrid BM25+Vector RAG + Cloud/Ollama/Template)"]
        A2 --> A3 --> A4 --> A5
    end

    subgraph Guard["Deterministic Guardrail & Store"]
        SG["SafetyValidator (Allowlist + Blast-Radius Clamp + Log-ID Check)"]
        DB[("SQLite WAL + Indexed Timeline Store")]
    end

    subgraph Surface["Stateless FastAPI & React Dashboard"]
        API["FastAPI REST + CLI Eval"]
        UI["React + TS + Tailwind + ReactFlow (3 Tabs)"]
        API --> UI
    end

    A1 --> A2
    A1 --> DB
    DB <--> A3
    DB <--> A5
    A5 --> SG
    SG --> API
```

---

## 7. End-to-End Data Flow & Protocols
- **1. Ingestion & Deterministic Playback (`src/ingest/`):**
  - Parses real attributed log slices (`OpenStack`, `HDFS`, `BGL`, plus drop-in organizer `.log`/`.jsonl`/`.csv` files) into normalized events and `60s` sliding telemetry windows stored in memory + SQLite WAL.
  - Exposes deterministic window indexing (`0 .. N-1`) so UI scrubbing or `1s` auto-stepping evaluates the exact historical causal progression up to `window_idx` with zero race conditions.
- **2. Multi-Agent Pipeline (`src/core/graph.py`):**
  - **Agent 1 (`ParserAgent`):** Normalizes timestamps/severity/service/metrics, masks dynamic tokens into canonical `template_id`s, and computes window rates, `p95_latency_ms`, `template_entropy`, `rare_template_burst`, and 3-window slopes (`error_slope`, `mem_slope`, `latency_slope`).
  - **Agent 2 (`AnomalyAgent`):** Scores windows via `IsolationForest` + EWMA drift; explicitly suppresses benign traffic bursts (`BENIGN_SPIKE_SUPPRESSED` when volume jumps without error-rate, latency, or rare-template shift).
  - **Agent 3 (`CorrelationAgent`):** Enriches services from `service_dependencies.yaml` (`env`, `version`, `tier`, upstream/downstream), aligns cross-service anomalies by lead-lag `Δt` + shared trace/instance IDs, builds the `NetworkX` **Causal Evidence DAG**, and isolates the origin root-cause service.
  - **Agent 4 (`PredictorAgent`):** Runs **ONNX Runtime** (`INT8` default, `FP32` benchmarked) inference over `[t-2, t-1, t]` temporal + upstream-risk features to output `failure_probability`, `risk_level` (`High`/`Medium`/`Low`), trend **Time-to-Failure (`ttf_minutes`)**, and exact **Shapley feature drivers**.
  - **Agent 5 (`AdvisorAgent`):** Retrieves matching runbooks via Hybrid `BM25 + TF-IDF/Vector` RRF and synthesizes recommendations (`Confidence`, `Expected Impact`, `Recovery Time`) + answers operator NL queries via `Cloud API (2.5s timeout) → Local Ollama → Deterministic Runbook Synthesizer`.
- **3. Mandatory Deterministic Safety Gate (`src/safety/guardrails.py`):**
  - Enforces action allowlist, blocks destructive commands, clamps Tier-0 stateful restarts or `<0.75` confidence actions to `CLAMPED_HUMAN_APPROVAL`, enforces restart-flapping cooldowns, and strips any unverified `log_id` citations.

---

## 8. Core Modules, 5-Agent Mapping & Team Ownership
| Module Path | Agent / Layer | Primary Owner | Responsibility | Baseline / Offline Fallback |
| :--- | :--- | :--- | :--- | :--- |
| `src/ingest/` | **Agent 1: `ParserAgent`** | **Member 1 (Data & Playback Lead)** | Multi-format log loader, pure-Python Drain masker, sliding-window metrics, SQLite store & 5 deterministic scenarios. | Regex line fallback; offline attributed log slices included. |
| `src/core/anomaly.py` & `baseline.py` | **Agent 2: `AnomalyAgent`** | **Member 2 (Anomaly ML Lead)** | `IsolationForest` + EWMA drift + benign-spike entropy gate with raw log/metric evidence. | Classical 3-sigma Z-score & static threshold (`baseline.py`). |
| `src/core/correlation.py` | **Agent 3: `CorrelationAgent`** | **Member 3 (Graph & RCA Lead)** | Service dependency enrichment, cross-service timelines & `NetworkX` Causal Evidence DAG for ReactFlow. | Temporal precedence fallback for standalone services. |
| `src/core/predictor.py` | **Agent 4: `PredictorAgent`** | **Member 4 (ONNX & XAI Lead)** | PyTorch → `FP32`/`INT8` ONNX failure & TTF predictor, `High`/`Medium`/`Low` risk tiering & exact Shapley XAI. | Calibrated analytical saturation risk fallback on checksum mismatch. |
| `src/core/advisor.py`, `src/safety/`, `src/api/` & `ui/` | **Agent 5: `AdvisorAgent` + `Safety` + React UI** | **Member 5 (Frontend, RAG & Safety Lead)** | Hybrid Runbook RAG, NL Advisor Q&A, deterministic `SafetyValidator`, FastAPI REST & 3-tab React + ReactFlow dashboard. | 100% offline deterministic runbook synthesizer (`<5 ms`). |

---

## 9. Data Schemas & Attributions (`src/schemas.py`)
- **Typed Contracts:** `NormalizedLogEvent`, `TelemetryWindow`, `AnomalyFinding`, `CausalEdge`, `ShapDriver`, `FailurePrediction` (`High`/`Medium`/`Low`, `ttf_minutes`, `shap_drivers`, `causal_edges`), `RemediationAction` (`confidence`, `expected_impact`, `estimated_recovery_min`, `cited_log_ids`, `safety_status`), `AgentTraceStep`, and `DashboardSnapshot`.
- **Mandatory Attributions:**
  - Organizer-provided log repository (`data/raw_slices/`) + **LogHub** open benchmark log templates & patterns (*Zhu et al., "Loghub: A Large Collection of System Log Datasets for AI-driven Log Analytics", IEEE ISSRE 2023* — `OpenStack`, `HDFS`, `BGL`).
  - Open-source runtimes: `FastAPI` (MIT), `scikit-learn` (BSD-3), `PyTorch` (BSD-3), `ONNX Runtime` (MIT), `NetworkX` (BSD-3), `React` & `ReactFlow` (`@xyflow/react`, MIT).

---

## 10. Evaluation Plan & Architecture Decision Records (ADRs)
- **Ablation 1 (Prediction Quality & Alert Fatigue):** `Static 3σ/Threshold Baseline` vs. `Uncorrelated Isolation Forest` vs. `LogPulse 5-Agent Correlated Temporal Pipeline` across all 5 scenarios (`Precision`, `Recall`, `F1`, `Benign-Spike FPR`, `Average Lead-Time Minutes`).
- **Ablation 2 (Edge Runtime Efficiency):** `FP32 ONNX` vs. `INT8 Quantized ONNX` (`intra_op_num_threads=2`) measuring `p50`/`p95` window latency (`ms`), model size (`KB`), and container RAM (`<512 MB`).
- **Whiteboard ADRs:**
  - *ADR-01:* Pure-Python Drain template mining + window derivatives + ONNX tabular/temporal ML (`<50 ms` `p95`, 100% offline) instead of per-line LLM calls; LLM/RAG reserved strictly for runbook synthesis and NL Q&A.
  - *ADR-02:* Stateless REST + Deterministic Window Scrubber + SQLite WAL instead of Kafka/Neo4j/WebSocket daemons—guaranteeing zero demo race conditions and `<512 MB` edge container execution.
  - *ADR-03:* Mandatory post-Advisor `SafetyValidator` clamping low-confidence (`<0.75`) or Tier-0 stateful actions to `CLAMPED_HUMAN_APPROVAL` and verifying 100% of cited `log_id`s against SQLite/memory state.
