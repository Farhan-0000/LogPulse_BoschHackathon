# LogPulse: Predictive Incident Intelligence (v2)

**LogPulse** is a two-layer multi-agent predictive log analytics and incident intelligence platform built for the **BGSW AI Innovation Hackathon**. It combines a **`<10 ms` deterministic edge-ML pipeline** (Drain3 template mining, 3-channel per-domain anomaly detection with Benign-Burst Suppression, NetworkX causal RCA DAG, SHA-256 verified Monotone LightGBM + exact native TreeSHAP, damped Holt Time-to-Failure, and Hybrid BM25+TF-IDF RRF runbooks) with a **live 5-Agent + SafetyValidator LangGraph Crew** powered by **Local Ollama (`qwen3.5:4b`, `think=false`)** — featuring CrewAI-style roles/backstories/system prompts, 10 strictly allowlisted read-only tools, structured `Observed Facts` vs. `Hypotheses` separation, Python anti-hallucination evidence auditing, and instant (`<100 ms`) air-gap offline fallback inside a **Material UI v6** web dashboard engineered for a **1 CPU / 512 MB** edge container.

> Full multi-agent role/backstory/system-prompt specification & 4-layer validation architecture: **[docs/AGENTIC_ARCHITECTURE.md](docs/AGENTIC_ARCHITECTURE.md)** (also served live at `GET /api/agents`).

---

## Architecture (Two-Layer Hybrid: `<10 ms` Edge-ML + Live 5-Agent `qwen3.5:4b` Crew + Safety Gate)

```mermaid
flowchart LR
    RAW["Logs / Metrics / Traces\n(AIOpsArena Single+Complex, LogHub\nOpenStack/HDFS_v1/Hadoop/BGL, 5 Scenarios)"] --> A1
    A1["#1 ParserAgent\nDrain3 + Dense 1m Grid + SQLite WAL\nTools: get_window_telemetry, query_window_logs"] --> A2
    A2["#2 AnomalyAgent\nPast-Only MAD/Silence + Excess IF + Markov\nTools: get_anomaly_findings, check_benign_burst_status"]
    A2 -- "Nominal / Benign\n(Fast Playback Path)" --> FAST["Fast Nominal Path\n(Skips heavy RCA/ML; RB-BENIGN)"]
    A2 -- "Anomalous / Early Warning\n(or Live Crew Run)" --> A3
    A3["#3 CorrelationAgent\nNetworkX Causal DAG + Trace/YAML Lag\nTools: get_causal_graph_rca, get_incident_timeline"] --> A4
    A4["#4 PredictorAgent\nMonotone LightGBM + TreeSHAP + Holt TTF\nTools: get_failure_prediction_shap, get_ttf_and_data_limitations"] --> A5
    A5["#5 AdvisorAgent\nHybrid BM25+TF-IDF RRF + SQLite Cutoff\nTools: search_sre_runbooks, verify_cited_log_ids"] --> SG
    FAST --> SG
    SG["#6 Guardrail: SafetyValidator (100% LLM-Free)\nAllowlist + Destructive Block + Tier-0 Clamp\n+ Cooldown + Anti-Hallucination Audit"] --> API["Stateless FastAPI REST API\n+ Material UI v6 Dashboard"]
```

- **Two LangGraph `StateGraph` Orchestrators:**
  1. **Fast Timeline Scrubber (`backend/agents/graph.py` → `GET /api/cases/{id}/snapshot`):** Conditional `StateGraph` scoring windows in **`~7–11 ms`** so operators can scrub across 15 datasets smoothly.
  2. **Live 5-Agent Two-Step LLM Crew (`backend/agents/crew_runner.py` → `POST /api/cases/{id}/investigate`):** Each of Agents 1–5 runs **Step 1** (autonomous `qwen3.5:4b` tool calling over its 2 allowlisted tools + deterministic baseline safety-net) → **Step 2** (strictly mutually exclusive `AgentSynthesisPayload` JSON separating `observed_facts` vs. `hypotheses`, `evidence_ids`, `limitations`, and `handoff_note`) → **Python anti-hallucination evidence audit** → **Node 6 deterministic `SafetyValidator`**.
- **Zero Cloud API Fragility:** Uses **Local Ollama** (`qwen3.5:4b`, `think=false`, `10s` Advisor / `25s` per-agent timeout) with **zero cloud LLM API keys**, degrading cleanly per-agent (cross-agent error isolation) or globally (`AIR_GAP_MODE=true` / `force_offline=true`) to deterministic grounded synthesis in `<100 ms`.
- **Zero Label Leakage & Strict Temporal Grounding:** Raw ground-truth files (`groundtruth.json`, `anomaly_labels.txt`, `anomaly_label.csv`, `abnormal_label.txt`, and BGL's leading alert column) are read exclusively inside `backend/ml/splits.py` and `backend/ml/evaluate.py`. All runtime log queries and citation checks enforce `timestamp <= snapshot.window_end`.

---

## 1-Command Local Quickstart

```bash
# 1. Install Python dependencies (Python 3.11+)
pip install -r requirements.txt

# 2. (Optional — for live local LLM crew & Advisor) Pull qwen3.5:4b in Ollama
#    Note: LogPulse runs 100% offline/air-gapped even if Ollama is not running.
ollama pull qwen3.5:4b

# 3. Launch unified FastAPI backend + pre-built Material UI v6 SPA
uvicorn backend.api.app:app --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000** in your browser (Swagger API docs at **http://127.0.0.1:8000/docs**, Crew specs at **http://127.0.0.1:8000/api/agents**).

For live frontend hot-reload during development:
```bash
cd frontend && npm install && npm run dev
# Frontend runs at http://127.0.0.1:5173 (proxies /api -> http://127.0.0.1:8000)
# Production rebuild: npm run build
```

---

## Reproducible Offline CLI Pipeline (Ingest, Train, Evaluate, Test)

```bash
# Fast smoke check (<10s)
python -m backend.ingest.cli --smoke
python -m backend.ml.splits --smoke
python -m backend.ml.train --smoke
python -m backend.ml.evaluate --smoke

# Full checkpointed ingest, purged splits, SHA-256 model training & unified benchmark
python -m backend.ingest.cli --all
python -m backend.ml.splits
python -m backend.ml.train
python -m backend.ml.evaluate

# Full v2 test suite (ingest, ML agents, advisor/safety, 5-agent LLM crew, FastAPI, E2E demo)
python -m pytest -q tests/test_ingest.py tests/test_agents_ml.py tests/test_advisor_safety.py tests/test_crew_investigation.py tests/test_api.py tests/test_e2e_demo.py
```

---

## Resource-Capped Edge Docker Deployment (`1 CPU / 512 MB`)

```bash
docker compose -f docker/docker-compose.v2.yml up --build
# Runs at http://127.0.0.1:8000 with cpus=1.0, mem_limit=512m, AIR_GAP_MODE=true
```

---

## Verified Benchmark & Live Crew Results (`data/processed/v2/eval_unified.json`)

Real held-out evaluations and controlled scenario ablations are reported in strictly separated tables with zero artificial metric clamping.

### Table 1 — Real Held-Out Benchmarks Across 5 Real Domains / 8 Holdouts (Zero Test/Scenario Leakage)
| Dataset Holdout | Eval Unit / Size | Method | Precision | Recall | F1 | FPR | AUROC | Notes / RCA |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **AIOpsArena Single Case-1 Test** | 41 wins (10 fault) | Static 3σ Baseline | 24.4% | 100.0% | 39.2% | 100.0% | 0.416 | 31/31 clean windows false-alarmed |
| **AIOpsArena Single Case-1 Test** | 41 wins | **LogPulse Agent 2 + Monotone LGBM** | **50.0%** | **80.0%** | **61.5%** | **25.8%** | **0.897** | **RCA Top-1 1/1 (`frontend`)**; Agent 2 AUROC `0.852` |
| **AIOpsArena Single Case-2 Test** | 211 wins (14 fault) | Static 3σ Baseline | 6.6% | 100.0% | 12.4% | 100.0% | 0.500 | 197/197 clean windows false-alarmed |
| **AIOpsArena Single Case-2 Test** | 1,899 svc-wins | **LogPulse Monotone LightGBM (`H=15m`)** | **48.3%** | **87.1%** | **62.2%** | **2.2%** | **0.997** | **RCA Top-1 1/1 (`currencyservice`)** |
| **AIOpsArena Complex Case-1 Test** | 509 wins (36 fault) | Static 3σ Baseline | 7.1% | 100.0% | 13.2% | 100.0% | 0.500 | 473/473 clean windows false-alarmed |
| **AIOpsArena Complex Case-1 Test** | 509 wins | **LogPulse Agent 2 + RCA** | **100.0%** | 22.2% | **36.4%** | **0.0%** | **0.749** | Svc-H15m AUROC `0.870`; **RCA Top-1 3/3 (`frontend`×2, `checkoutservice`)** |
| **AIOpsArena Complex Case-2 Test** | 131 wins (20 fault) | Static 3σ Baseline | 15.4% | 100.0% | 26.7% | 99.1% | 0.505 | 110/111 clean windows false-alarmed |
| **AIOpsArena Complex Case-2 Test** | 131 wins | **LogPulse Agent 2 + Monotone LGBM** | **83.3%** | **100.0%** | **90.9%** | **3.6%** | **0.985** | Real LGBM AUROC `0.965`; **RCA Top-1 2/2 (`frontend`×2)** |
| **LogHub BGL Full Test (25%)** | 6,870 wins / 68.7k rows | Static 3σ Baseline | 37.7% | 98.0% | 54.5% | 10.1% | 0.960 | Raw `FATAL` spikes match static threshold directly |
| **LogHub BGL Full Test (25%)** | 68,700 svc-wins | **LogPulse Agent 2 / Monotone LGBM** | — | — | — | — | **0.909** | Agent 2 AUROC `0.909`; Monotone LGBM AUROC `0.764` |
| **LogHub HDFS_v1 Test (40%)** | **229,707** `blk_*` blocks | Static 3σ Baseline | 3.9% | 4.4% | 4.1% | 2.8% | — | 251 / 5,673 anomalous blocks detected |
| **LogHub HDFS_v1 Test (40%)** | **229,707** `blk_*` blocks | **LogPulse Ch3 Markov + LGBM** | **58.1%** | **62.7%** | **60.3%** | **1.2%** | **0.984** | **3,557 / 5,673** anomalous blocks; LGBM AUROC `1.000` |
| **LogHub Hadoop Test** *(small-N)* | **48** MapReduce apps | Static 3σ Baseline | 84.6% | 25.0% | 38.6% | 50.0% | — | 11 / 44 anomalous jobs detected |
| **LogHub Hadoop Test** *(small-N)* | **48** MapReduce apps | **LogPulse Ch3 Markov Entity** | **96.8%** | **68.2%** | **80.0%** | **25.0%** | **0.892** | **30 / 44** anomalous jobs; PR-AUC `0.989` |
| **LogHub OpenStack Abnormal** | **198** VM sessions | Static 3σ Baseline | 0.0% | 0.0% | 0.0% | 0.0% | — | 0 / 4 anomalous VMs detected |
| **LogHub OpenStack Abnormal** | **198** VM sessions | **LogPulse Ch3 Markov + Lifecycle** | **57.1%** | **100.0%** | **72.7%** | **1.6%** | **0.996** | **4 / 4** anomalous VMs detected |

> **Transparent Split Caveats:** `openstack_abnormal.log` (`2017-05-14`) predates `openstack_normal1/2` (`2017-05-16..17`) and lacks CPU/RAM telemetry (`100% NaN`); evaluated honestly as a cross-day out-of-distribution VM entity holdout. `Hadoop` has 55 total MapReduce apps (11 Normal across WordCount/PageRank, 44 Anomalous); 7 Normal apps fit the unsupervised Markov baseline and 4 Normal + 44 Anomalous are held out in test. AIOpsArena external `redis` pod failures are mapped to direct client `cartservice` in train.

### Table 2 — 5-Scenario Controlled Ablation (Leave-One-Scenario-Out)
| Method | Precision | Recall | F1 | Benign-Spike FPR | Avg Lead-Time | RCA Top-1 | Window Latency (`p50 / p95`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Static 3-Sigma Threshold Baseline | 95.7% | 55.0% | 69.8% | 20.0% | 4.5 min | — | — |
| Uncorrelated IsolationForest (No Benign Gate) | 95.8% | 86.3% | 90.8% | 20.0% | 13.3 min | — | — |
| **LogPulse 5-Agent Pipeline (LOSO Monotone LGBM)** | **88.4%** | **95.0%** | **91.6%** | **0.0%** | **14.0 min** | **100.0% (4/4)** | **6.93 ms / 10.58 ms** |

### Table 3 — Live 5-Agent LangGraph Crew Verification (`POST /api/cases/{id}/investigate`)
| Scenario & Window | Mode | Total Latency | LLM Agents | Tool Calls (LLM / Safety-Net) | Verified Evidence | Hallucinations Stripped | Safety Gate Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`scenario_db_pool_cascade` W24** | **Live Ollama (`qwen3.5:4b`)** | **47.1s** | **5 / 5** | **10 LLM** / `0` net | **26** | **1 caught & stripped** | `2` clamped (Tier-0 `postgres-state-db`) |
| **`scenario_benign_batch_burst` W16** | **Live Ollama (`qwen3.5:4b`)** | **39.0s** | **5 / 5** | **9 LLM** / `1` net | **18** | **4 caught & stripped** | `1` approved (`RB-BENIGN-10` `inspect_only`) |
| **`scenario_db_pool_cascade` W24** | **Instant Offline (`force_offline`)** | **64–231 ms** | `0 / 5` | `0` LLM / `10` net | **43** | `0` | `2` clamped (Tier-0 `postgres-state-db`) |
| **`scenario_benign_batch_burst` W16** | **Instant Offline (`force_offline`)** | **14.6–48.6 ms** | `0 / 5` | `0` LLM / `10` net | **31** | `0` | `1` approved (`RB-BENIGN-10` `inspect_only`) |

---

## 3-Minute Live Judge Demo Script

1. **0:00–0:45 — Cascading Failure, Causal Graph & Monotone TreeSHAP (`Tab 1: Incident Demo`)**
   - Default case opens on **Scenario 1: Cascading DB Pool Failure** (`W24`): show **High Risk**, **Root Cause: `postgres-state-db`**, animated Dagre/ReactFlow cascade (`postgres-state-db → nova-compute / auth-keycloak → api-gateway`) with `env · version` badges, **Incident Timeline**, **Top-5 Exact TreeSHAP bars**, and **SafetyValidator** clamping Tier-0 mutation to `CLAMPED · HUMAN APPROVAL`.
   - Click **`Run 5-Agent Crew (Ollama)`** in the **Live 5-Agent LLM Crew Investigation** panel while narrating the charts (or click **`Instant Offline Run`** for a `<100 ms` air-gap run).
2. **0:45–1:30 — Live 5-Agent `qwen3.5:4b` Crew Audit (`Tab 1`)**
   - Showcase the green **`Local Ollama (qwen3.5:4b)`** audit bar (`LLM Tool Calls`, `Verified Evidence`, `Hallucinations Stripped`, `Safety Gate`).
   - Expand **Agent #3 (`CorrelationAgent`)** and **Agent #6 (`SafetyValidator`)** to highlight strict **Observed Facts** vs. **Hypotheses (Inferred Reasoning — Not Causal Proof)**, inspect live **Tool Call JSON**, toggle **View Role Backstory & System Prompt**, and click a blue **`log_id`** evidence chip to jump straight to that raw SQLite log row in **Tab 2**.
3. **1:30–2:15 — OOM TTF, Benign-Burst Suppression & Single-Turn AI Advisor (`Tab 1 → Tab 2`)**
   - Switch to **Scenario 2: Rising Memory/CPU OOM Leak** (`W21` rising `mem_mean_pct` + **Est. Time-to-Failure**, `W26` crash silence) and **Scenario 5: Benign Scheduled Batch Burst** (`W16`: `Benign Burst Suppressed`, `RB-BENIGN-10` `inspect_only`, **0% false alarms**).
   - In **Tab 2 (`Logs & AI Advisor`)**, click starter chips **"What's wrong with these logs?"** / **"Which fix is safest and why?"** to show the 4 read-only tool badges and `<= window_end` verified citations.
4. **2:15–3:00 — Honest Benchmarks, Crew Spec, SHA-256 & Air-Gap Toggle (`Tab 3: Benchmarks`)**
   - Walk through **Section A** (5-Scenario LOSO Ablation: `0%` Benign FPR, `100%` RCA Top-1), **Section B** (5-Domain / 8-Holdout Real Benchmarks with transparent caveats), **Section C** (SHA-256 `8/8` verified weights, `<512 MB` RAM bar, one-click **Air-Gap Mode** toggle), and **Section D** (Full 6-Agent CrewAI-style Manifesto + 4-Layer Validation table).

---

## Attributions & Licenses

- **LogHub Benchmark Datasets (OpenStack, HDFS_v1, Hadoop, BGL):** Jieming Zhu, Shilin He, Pinjia He, Jinyang Liu, Michael R. Lyu, *"Loghub: A Large Collection of System Log Datasets for AI-driven Log Analytics"*, IEEE ISSRE 2023.
- **AIOpsArena Microservice Telemetry (`single/Case-1`, `single/Case-2`, `complex/Case-1`, `complex/Case-2`):** Public multimodal microservice logs, cAdvisor/Istio metrics, and distributed traces benchmark covering single-fault and compound multi-fault scenarios.
- **Local LLM Runtime & Weights:** **Ollama** (MIT) serving local **Qwen 3.5 4B (`qwen3.5:4b`)** with zero cloud API keys and deterministic offline fallback.
- **Open-Source Frameworks & Libraries:**
  - **Drain3** (Apache-2.0) — streaming log template mining
  - **LightGBM** (MIT) — monotone gradient boosted trees & native exact TreeSHAP (`pred_contrib=True`)
  - **LangGraph** & **LangChain Core** (MIT) — conditional & multi-agent `StateGraph` orchestration
  - **FastAPI** (MIT), **Pydantic v2** (MIT), **HTTPX** (BSD-3) — stateless REST API, strict schema validation & local Ollama HTTP client
  - **NetworkX** (BSD-3) & **scikit-learn** (BSD-3) — causal DAG RCA & `IsolationForest`
  - **Material UI (MUI v6)** (MIT), **ReactFlow (`@xyflow/react`)** (MIT), **Dagre (`@dagrejs/dagre`)** (MIT), **Recharts** (MIT), **React** (MIT), **Vite** (MIT)
