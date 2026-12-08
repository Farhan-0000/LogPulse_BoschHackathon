# LogPulse: Predictive Incident Intelligence (v2)

**LogPulse** is a multi-agent predictive log analytics and incident intelligence platform built for the **BGSW AI Innovation Hackathon**. It ingests historical and uploaded application/infrastructure logs (plus optional metrics and distributed traces), mines canonical log templates with **Drain3**, detects early anomalies while suppressing benign traffic spikes, builds a dynamic **NetworkX** causal root-cause DAG, predicts upcoming failures (`High` / `Medium` / `Low`) with **LightGBM + exact native TreeSHAP** and **damped Holt Time-to-Failure**, and synthesizes **safety-checked** runbook remediations plus a tool-using **Local Ollama / Offline AI Advisor** — all inside a clean **Material UI v6** web dashboard engineered to run within a **1 CPU / 512 MB** edge container.

---

## Architecture (5 Typed Agents + Mandatory Safety Gate)

```mermaid
flowchart LR
    RAW["Logs / Metrics / Traces\n(AIOpsArena, LogHub OpenStack/HDFS/BGL,\n5 Scenarios, Custom Uploads)"] --> A1
    A1["Agent 1: ParserAgent\nDrain3 Templates + Dense (svc, 1m) Grid\n+ Entity Sessions + SQLite WAL"] --> A2
    A2["Agent 2: AnomalyAgent\nCh1: Past-Only MAD + Silence\nCh2: Excess IF + Benign-Burst Gate\nCh3: Order-1 Markov Sequence"]
    A2 -- "Nominal / Benign" --> FAST["Fast Nominal Path\n(Skips RCA/ML; RB-BENIGN)"]
    A2 -- "Anomalous / Early Warning" --> A3
    A3["Agent 3: CorrelationAgent\nTrace Edges + YAML Topology\nNetworkX Causal RCA DAG"] --> A4
    A4["Agent 4: PredictorAgent\nLightGBM (Native NaN) + Exact TreeSHAP\n+ Damped Holt TTF + SHA-256 Check"] --> A5
    A5["Agent 5: AdvisorAgent\nBM25 + TF-IDF RRF Runbooks\n+ 4 Read-Only Tools\n+ Local Ollama -> Offline Fallback"] --> SG
    FAST --> SG
    SG["Mandatory Guardrail: SafetyValidator\nAllowlist + Destructive Block + Tier-0 Clamp\n+ Cooldown + 100% SQLite Log-ID Check"] --> API["Stateless FastAPI REST API\n+ Material UI v6 SPA"]
```

- **Orchestrator:** Real conditional `langgraph.graph.StateGraph` (`backend/agents/graph.py`) with automatic sequential fallback.
- **Zero Cloud API Fragility:** Uses **Local Ollama** (`qwen2.5:3b`, `3s` timeout) when available, degrading instantaneously (`<5 ms`) to a deterministic grounded Offline Synthesizer when `AIR_GAP_MODE=true` or Ollama is stopped.
- **Zero Label Leakage:** Raw ground-truth files (`groundtruth.json`, `anomaly_labels.txt`) are read exclusively inside `backend/ml/splits.py` and `backend/ml/evaluate.py` — never in feature builders or runtime inference.

---

## 1-Command Local Quickstart

```bash
# 1. Install Python dependencies (Python 3.11+)
pip install -r requirements.txt

# 2. Launch unified FastAPI backend + pre-built Material UI v6 SPA
uvicorn backend.api.app:app --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000** in your browser.

For live frontend hot-reload during development:
```bash
cd frontend && npm install && npm run dev
# Frontend runs at http://127.0.0.1:5173 (proxies /api -> http://127.0.0.1:8000)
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

# Full v2 test suite (ingest, ML agents, advisor/safety/LangGraph, FastAPI, E2E demo)
python -m pytest -q tests/test_ingest.py tests/test_agents_ml.py tests/test_advisor_safety.py tests/test_api.py tests/test_e2e_demo.py
```

---

## Resource-Capped Edge Docker Deployment (`1 CPU / 512 MB`)

```bash
docker compose -f docker/docker-compose.v2.yml up --build
# Runs at http://127.0.0.1:8000 with cpus=1.0, mem_limit=512m, AIR_GAP_MODE=true
```

---

## Verified Benchmark Results (`data/processed/v2/eval_unified.json`)

Real held-out evaluations and controlled scenario ablations are reported in strictly separated tables with zero artificial metric clamping.

### Table 1 — Real Held-Out Benchmarks (Zero Test/Scenario Leakage)
| Dataset Holdout | Method | Precision | Recall | F1 | FPR | AUROC | Notes / RCA |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **AIOpsArena Case-1 Test** (`w=451..560`, `frontend` packet loss) | Static 3σ Baseline | 9.1% | 100.0% | 16.7% | 100.0% | 0.405 | 100/100 false-alarm windows |
| **AIOpsArena Case-1 Test** | **LogPulse Agent 2 Anomaly** | **41.7%** | **100.0%** | **58.8%** | **14.0%** | **0.968** | 86% FPR reduction; `frontend` in affected graph |
| **AIOpsArena Case-1 Test** | **LogPulse Real LightGBM (`H=15m`)** | **24.2%** | **60.0%** | **34.5%** | **4.9%** | **0.922** | Trained strictly on real train split |
| **AIOpsArena Case-2 Test** (`w=121..359`, `currencyservice` pod-failure) | Static 3σ Baseline | 5.9% | 100.0% | 11.1% | 100.0% | 0.500 | 225/225 false-alarm windows |
| **AIOpsArena Case-2 Test** | **LogPulse Agent 2 + RCA** | **12.5%** | **14.3%** | **13.3%** | **6.2%** | 0.502 | 94% FPR reduction; **RCA Top-1 Hit (`currencyservice`)** |
| **LogHub OpenStack Abnormal** (`198` VMs, `4` anomalies) | Static 3σ Baseline | 0.0% | 0.0% | 0.0% | 0.0% | — | **0 / 4** anomalous VMs detected |
| **LogHub OpenStack Abnormal** | **LogPulse Ch3 Markov + Lifecycle** | **57.1%** | **100.0%** | **72.7%** | **1.6%** | **0.996** | **4 / 4** anomalous VMs detected |

> **Transparent Split Caveats:** `openstack_abnormal.log` (`2017-05-14`) predates `openstack_normal1/2` (`2017-05-16..17`) and lacks CPU/RAM telemetry (`100% NaN`); it is evaluated honestly as a cross-day out-of-distribution VM entity holdout. AIOpsArena Case-2 Fault 1 targets external `redis-cart-0` (observed via direct client `cartservice`).

### Table 2 — 5-Scenario Controlled Ablation (Leave-One-Scenario-Out)
| Method | Precision | Recall | F1 | Benign-Spike FPR | Avg Lead-Time | RCA Top-1 | Window Latency (`p50 / p95`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Static 3-Sigma Threshold Baseline | 95.7% | 55.0% | 69.8% | 20.0% | 4.5 min | — | — |
| Uncorrelated IsolationForest (No Benign Gate) | 95.8% | 86.3% | 90.8% | 20.0% | 13.3 min | — | — |
| **LogPulse 5-Agent Pipeline (LOSO LightGBM)** | **88.4%** | **95.0%** | **91.6%** | **0.0%** | **14.0 min** | **100.0% (4/4)** | **3.88 ms / 4.71 ms** |

---

## 3-Minute Live Judge Demo Script

1. **0:00–0:45 — Cascading Failure & Exact TreeSHAP (`Tab 1: Incident Demo`)**
   - Default case opens on **Scenario 1: Cascading DB Pool Failure** (`W24`): show **High Risk**, **Root Cause: `postgres-state-db`**, animated Dagre/ReactFlow cascade (`postgres-state-db → nova-compute / auth-keycloak → api-gateway`), **Top-5 Exact TreeSHAP bars**, and **SafetyValidator** clamping Tier-0 mutation to `CLAMPED · HUMAN APPROVAL`.
   - Scrub slider back to **`W02`** to show conditional LangGraph fast-path skipping heavy RCA/ML, then scrub to **`W18`** to show early warning before outage.
2. **0:45–1:25 — OOM Damped Holt TTF & Benign-Burst Suppression (`Tab 1`)**
   - Switch to **Scenario 2: Rising Memory/CPU OOM Leak**, scrub to **`W21`** to show rising `mem_mean_pct` trend line + **Est. Time-to-Failure (`~X.X min`)**, then **`W26`** to show shaded red `heartbeat_missing` crash silence.
   - Switch to **Scenario 5: Benign Scheduled Batch Burst** (`W16`): show 3.5x log volume spike cleanly labeled **`Benign Burst Suppressed`** (`Low` risk, `RB-BENIGN-10` `inspect_only` approved, **0% false alarms**).
3. **1:25–2:15 — Real Datasets, Citation Verification & Tool-Using AI Advisor (`Tab 1 → Tab 2`)**
   - Switch to **AIOpsArena Case-2** (`W172`) to show real 9-service trace topology isolating **`currencyservice`**, then switch back to Scenario 1 (`W24`) and click **`Inspect Cited Logs`** on the remediation card.
   - Tab 2 opens pre-filtered to exact SQLite-verified `log_id`s. Click starter chip **"Explain the root cause & cascade"** in the **AI Advisor** to show the 4 read-only tool transparency chips (`Queried SQLite logs`, `Checked Causal Graph`, `Inspected TreeSHAP Drivers`, `Searched Runbook Index`) and clickable log citation chips.
4. **2:15–3:00 — Honest Benchmarks, SHA-256 Verification & Air-Gap Toggle (`Tab 3: Benchmarks`)**
   - Open **Tab 3 (`Benchmarks`)**: walk through **Section A** (5-Scenario LOSO Ablation: `0%` Benign FPR, `100%` RCA Top-1), **Section B** (Real Held-Out benchmarks: OpenStack `4/4` `0.996` AUROC + AIOpsArena Case-1 `0.967` AUROC with transparent caveats), and **Section C** (SHA-256 verified weights badge, `<512 MB` RAM bar, live per-agent latency trace, and one-click **Air-Gap Mode** toggle).

---

## Attributions & Licenses

- **LogHub Benchmark Datasets (OpenStack, HDFS, BGL):** Jieming Zhu, Shilin He, Pinjia He, Jinyang Liu, Michael R. Lyu, *"Loghub: A Large Collection of System Log Datasets for AI-driven Log Analytics"*, IEEE ISSRE 2023.
- **AIOpsArena Microservice Telemetry (Case-1, Case-2):** Public multimodal microservice logs, cAdvisor/Istio metrics, and distributed traces benchmark.
- **Open-Source Frameworks & Libraries:**
  - **Drain3** (Apache-2.0) — streaming log template mining
  - **LightGBM** (MIT) — gradient boosted trees & native exact TreeSHAP (`pred_contrib=True`)
  - **LangGraph** & **LangChain Core** (MIT) — conditional multi-agent `StateGraph` orchestration
  - **FastAPI** (MIT) & **Pydantic v2** (MIT) — stateless REST API & schema validation
  - **NetworkX** (BSD-3) & **scikit-learn** (BSD-3) — causal DAG RCA & `IsolationForest`
  - **Material UI (MUI v6)** (MIT), **ReactFlow (`@xyflow/react`)** (MIT), **Dagre (`@dagrejs/dagre`)** (MIT), **Recharts** (MIT), **React** (MIT), **Vite** (MIT)
