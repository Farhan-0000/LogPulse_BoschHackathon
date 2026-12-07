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

These results cover the bundled scenario benchmark. A separate check against the labeled OpenStack abnormal slice currently detects **0 of 7 labeled windows**; see `data/processed/openstack_anomaly_eval_refactor.json`. Treat the synthetic benchmark and OpenStack slice as separate validation results.

## 4. Drop-In Organizer Dataset Support
`ParserAgent` supports OpenStack, HDFS, BGL, ISO/syslog, JSONL, and CSV log rows with `timestamp`, `cmdb_id`, and `message` columns. In Tab 1, paste logs or upload a `.log`, `.txt`, `.jsonl`, or `.csv` file up to 5 MB. Uploaded input is analyzed through the same scrubber pipeline; a derived JSON snapshot and evidence-backed findings are saved to `data/processed/uploads/`. Raw upload contents are not persisted, and bundled source datasets remain unchanged.

### Feature Windows (AIOpsArena + OpenStack)
Build configurable window features and a source/unit/aggregation dictionary (default: one-minute windows grouped by service):

```powershell
python scripts/build_feature_windows.py --dataset all --window-seconds 60 --group-by service
python -m pytest -q tests/test_feature_engineering.py
```

Outputs are isolated in `data/processed/features/`: separate AIOpsArena logs/metrics/traces and combined Parquet tables per case, an OpenStack Parquet table, `feature_dictionary.json`, and `build_summary.json`. The feature job does not read ground-truth labels and does not compute rolling features.

### Chronological Training / Evaluation Splits
After inspecting the generated feature tables, prepare chronological split files and separate label sidecars:

```powershell
python scripts/prepare_training_splits.py --min-baseline-minutes 30
python -m pytest -q tests/test_training_splits.py tests/test_feature_engineering.py
```

Outputs are in `data/processed/splits/`, with timestamp boundaries, duplicate checks, fault mapping, coverage, and limitations in `preparation_report.json`. Labels stay out of feature Parquet files. The current report flags AIOpsArena Case 2's 22-minute clean baseline and OpenStack's source-date ordering; inspect these limitations before using the splits for training or evaluation.

### Explicit Detector Preparation, Training, and Evaluation
These commands are terminal-controlled. Preparation validates inputs without training; training only starts when the explicit `training.train` command runs. Training runs use CPU, show stage/record progress, and save to unique directories under `models/anomaly/`. Evaluation loads a saved run and writes test metrics, predictions, and evidence findings under `data/processed/training/`.

```powershell
python -m training.prepare --dataset all
python -m training.train --dataset openstack
python -m training.train --dataset aiopsarena
python -m training.train --dataset all
python -m training.evaluate --dataset all
```

`training.prepare` exits nonzero when the Phase 4 report contains readiness limitations. Training remains an explicit choice, but evaluation reports those same caveats. The API only reads `findings_latest.json`; it never starts preparation, training, or evaluation on startup.

### Anomaly Dashboard
The **Anomaly Findings** tab reads the saved Phase 3–6 artifacts through read-only `/api/pipeline/*` endpoints. It includes selectable AIOpsArena/OpenStack feature windows, per-service trends with prior-window medians, finding filters and evidence details, saved model metadata, and held-out detector comparisons. Refreshing the dashboard does not train or evaluate models. The compatibility benchmark refresh only reads its saved report; all training is controlled through the terminal pipeline. Training status is reported from saved model artifacts and the `.training.lock` marker used by the explicit training command.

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
