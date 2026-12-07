# LogPulse: Predictive Incident Intelligence

**BGSW AI Innovation Hackathon (Dec 7–8, 2026 @ VIT Chennai)**  
Proactive 5-Agent Log Intelligence System for Early Failure Prediction, Cross-Service Root-Cause Correlation, Exact Shapley Explainability, and Deterministic Safety-Clamped Remediation.

---

## 1. Architecture Overview (5 Agents + Deterministic Safety Gate)

```mermaid
flowchart LR
    subgraph Ingest["Ingestion & Deterministic Scrubber"]
        DS["Attributed Log Slices (Organizer / OpenStack / HDFS / BGL)"]
        SC["5-Scenario Presets & Timeline Scrubber"]
        A1["Agent 1: ParserAgent (Regex-Drain Templates + Window Metrics)"]
        DS --> A1
        SC --> A1
    end

    subgraph Brain["5-Agent DAG Core (LangGraph-Compatible)"]
        A2["Agent 2: AnomalyAgent (IsolationForest + EWMA + Benign-Burst Gate)"]
        A3["Agent 3: CorrelationAgent (YAML Topology + NetworkX Causal DAG)"]
        A4["Agent 4: PredictorAgent (ONNX FP32/INT8 Risk + TTF + Shapley XAI)"]
        A5["Agent 5: AdvisorAgent (Hybrid BM25+Vector RAG + 3-Tier NL Q&A)"]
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

## 2. Quickstart (100% Localhost & Air-Gap Ready)

### Step 1 — Export ONNX Models (`FP32` + `INT8`) & Seed Attributed Log Scenarios
```powershell
python scripts/train_export_onnx.py
python scripts/replay_or_seed.py
python scripts/run_eval.py
```

### Step 2 — Launch FastAPI Backend (`:8000`)
```powershell
uvicorn src.api.main:app --host 127.0.0.1 --port 8000 --reload
```

### Step 3 — Launch React + TypeScript + ReactFlow Dashboard (`:5173`)
```powershell
cd ui
npm install
npm run dev
```
*(Or run `npm run build` inside `ui/` to serve the entire application from FastAPI on `http://127.0.0.1:8000`.)*

### Edge Container Execution (`--cpus="1.0" --memory="512m"`)
```powershell
docker compose -f docker/docker-compose.yml up --build
```

---

## 3. Reproducible Benchmark Results (`python scripts/run_eval.py`)

Evaluated across **3,096 attributed multi-service log lines** (`80` sliding windows spanning cascading DB pool saturation, hypervisor memory leak OOM, HDFS I/O error storms, gateway SLA latency drift, and benign batch bursts):

| Pipeline / Model | Precision | Recall | F1 Score | Benign-Burst FPR | Avg Lead-Time | `p95` Latency | Weight Size |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline A: Static 3σ Volume & Thresholds** | 0.867 | 0.886 | 0.876 | 100.0% | 8.8 min | 0.01 ms | 1.20 KB |
| **Baseline B: Uncorrelated Isolation Forest** | 0.478 | 0.750 | 0.584 | 100.0% | 7.5 min | 17.77 ms | 148.00 KB |
| **LogPulse 5-Agent Pipeline (ONNX FP32)** | **1.000** | **0.977** | **0.989** | **0.0%** | **9.8 min** | 24.18 ms | 5.23 KB |
| **LogPulse 5-Agent Pipeline (ONNX INT8)** | **1.000** | **0.977** | **0.989** | **0.0%** | **9.8 min** | **22.98 ms** | **2.29 KB** (`-56.2%`) |

---

## 4. Drop-In Organizer Dataset Support
Drop any `.log`, `.jsonl`, or `.txt` file from the organizer repository into `data/raw_slices/` (or use the **Paste / Upload `.log`** button in Tab 1). `ParserAgent` automatically detects OpenStack, HDFS, BGL, Syslog, and JSONL formats and indexes them into the 5-agent scrubber timeline.

### OpenStack CSV Export
The bundled LogHub OpenStack `normal1`, `normal2`, and `abnormal` traces can be normalized into one spreadsheet-ready CSV. The export includes parsed timestamps, Nova service/component/severity, request/tenant/user/instance IDs, HTTP method/path/status/response size, latency, templates, and an `anomalous_instance` label from `anomaly_labels.txt`:

```powershell
python scripts/export_openstack_csv.py
```

Output: `data/processed/openstack_logs.csv`. Select files with repeated `--input` options or set a different `--output` path.

---

## 5. Dataset & Open-Source Model Attributions
- **LogHub Benchmark Suite (OpenStack, HDFS, BGL Log Templates & Failure Signatures):**  
  Jieming Zhu, Shilin He, Pinjia He, Jinyang Liu, Michael R. Lyu. *"Loghub: A Large Collection of System Log Datasets for AI-driven Log Analytics"*, IEEE International Symposium on Software Reliability Engineering (ISSRE), 2023 (Apache-2.0 / Research Attribution).
- **Runtimes & Libraries:** `FastAPI` (MIT), `Pydantic v2` (MIT), `scikit-learn` (BSD-3), `PyTorch` (BSD-3), `ONNX Runtime` (MIT), `NetworkX` (BSD-3), `React` & `@xyflow/react` (MIT).
