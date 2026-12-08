# Session Handoff Log (`PROGRESS.md`)

> **Agent & Team Rule:** Read this file and `docs/PLAN.md` at the start of every session. Update the five sections below in place before ending your session.

---

## Current State
- **Active Branch:** `v2-clean` — **ALL 6 PHASES COMPLETE, CONTAINERIZED & END-TO-END VERIFIED (DEMO READY)**.
- **v1 Backup:** Full legacy `src/`, `ui/`, `scripts/`, `training/`, and v1 `tests/` remain safely on Git branch `v1-backup` (tag `v1-snapshot`).
- **Complete LogPulse v2 System (`backend/` + `frontend/` + `docker/`):**
  - **Phase 1 (`backend/ingest/*`):** Drain3 template miner, dense `(service, 1m)` grids with `heartbeat_missing`, OpenStack/HDFS entity sessions, trace edges, 5 validation scenarios, SQLite WAL (`data/processed/logpulse_v2.db`, 12 cases), zstd Parquet (`data/processed/v2/`).
  - **Phase 2 (`backend/agents/{baseline,anomaly,correlation,predictor}.py`, `backend/ml/*`):** 3-channel calibrated `AnomalyAgent`, `NetworkX` `CorrelationAgent`, `LightGBM` + exact TreeSHAP (`pred_contrib=True`) + damped Holt TTF `PredictorAgent`, SHA-256 verified weights (`models/v2/sha256sums.txt`), and separated Real + LOSO benchmarks (`data/processed/v2/eval_unified.json`).
  - **Phase 3 (`data/runbooks/incident_playbooks_v2.yaml`, `backend/agents/{advisor,safety,graph}.py`, `backend/telemetry/tracker.py`):** 10 v2 playbooks, Hybrid BM25+TF-IDF RRF `AdvisorAgent` + 4 read-only tools + Local Ollama/Offline cascade, mandatory deterministic `SafetyValidator`, conditional `LangGraph StateGraph`, `TelemetryTracker`.
  - **Phase 4 (`backend/api/*`):** Stateless FastAPI REST API + `case_id` aliases + SPA mounting (`frontend/dist/`).
  - **Phase 5 (`frontend/`):** Material Design 3 (`@mui/material` v6) 3-tab React + TypeScript dashboard (`1. Incident Demo`, `2. Logs & AI Advisor`, `3. Benchmarks`), `@xyflow/react` + `@dagrejs/dagre` causal graph, Recharts charts, clickable `Inspect Cited Logs` flow.
  - **Phase 6 (`.dockerignore`, `docker/Dockerfile.v2`, `docker/docker-compose.v2.yml`, `tests/test_e2e_demo.py`, `README.md`, `TODO.md`):**
    - Full v2 test suite: **33 / 33 passing** (`test_ingest.py`, `test_agents_ml.py`, `test_advisor_safety.py`, `test_api.py`, `test_e2e_demo.py`).
    - Live localhost verification (`uvicorn` + compiled MUI SPA + `AIR_GAP_MODE=true`): all endpoints `200 OK`, `296.7 MB` RSS RAM, `38.2 ms` incident snapshot, `2.59 ms` offline advisor.
    - 2-stage Docker edge container (`logpulse-v2:edge`, `cpus=1.0`, `mem_limit=512m`) built and verified.

---

## Completed
- [x] Phase 1: Foundation, contracts, Drain3 parsers, dense grids, 5 scenarios, SQLite WAL store, checkpointed ingest CLI (`tests/test_ingest.py`: 10 passed).
- [x] Phase 2: Agents 2–4, purged splits, file-locked trainer, SHA-256 checksums, unified real + LOSO evaluator (`tests/test_agents_ml.py`: 7 passed).
- [x] Phase 3: 10 v2 runbooks, `AdvisorAgent`, deterministic `SafetyValidator`, conditional `LangGraph` orchestrator, `TelemetryTracker` (`tests/test_advisor_safety.py`: 4 passed).
- [x] Phase 4: Stateless FastAPI REST API (`backend/api/*`) + `tests/test_api.py` (8 passed).
- [x] Phase 5: Material UI v6 3-tab React + TypeScript dashboard (`frontend/` -> `frontend/dist/` built with 0 errors).
- [x] Phase 6: `.dockerignore`, `docker/Dockerfile.v2`, `docker/docker-compose.v2.yml`, `tests/test_e2e_demo.py` (4 passed; **33/33 total passing**), `README.md` with full attributions & 3-minute demo script, live localhost verification, and live 1-CPU/512MB Docker container build & smoke test.
- [x] Post-Audit Fixes: Fixed gRPC/hpack `error_code` extraction (`aiops_case1` ERROR coverage `0 -> 12,023/12,025`, `aiops_case2` `130 -> 7,752/7,883`), identifier-safe `TIMEOUT_OR_RESTART_RE` (`scenario_memory_leak_oom` warmup `timeout_or_restart_count` `100 -> 0`), and calibrated `AnomalyAgent` Channel 2 threshold (`scenario_benign_batch_burst` `0` anomalies across all 30 windows `w=0..29`; LOSO `F1` rose `0.864 -> 0.916`, AIOps Case-1 Real LightGBM `AUROC` rose `0.911 -> 0.922`; **33/33 tests passing**).

---

## Decisions Made
- **3-Minute Recent-Incident Lookback in Conditional LangGraph Routing:** `_node_detect_anomaly` elevates to the full RCA/Predictor path when either the current window is elevated OR a confirmed anomaly occurred in the immediately preceding 3 windows, matching `CorrelationAgent`'s active lookback on real pod-failure traces (AIOpsArena Case-2 W172).
- **Short Demo Aliases in `AppContext`:** Supported clean aliases (`cascading_db_pool`, `benign_batch_burst`, `aiopsarena_case1`, etc.) alongside canonical `scenario_*`/`aiops_*` IDs.
- **Lean 2-Stage Docker Image (`libgomp1` + Workspace Lockfile Safe):** Excluded raw CSVs/logs and `node_modules` via `.dockerignore`, added `libgomp1` for LightGBM on `python:3.11-slim`, and copied pre-indexed `logpulse_v2.db` + `data/processed/v2/` + `models/v2/` + Stage 1 `frontend/dist/` for instant air-gapped startup under `1 CPU / 512 MB`.

---

## Known Issues / Notes
- Deferred non-blocking polish ideas are tracked concisely in `TODO.md`.

---

## Next Tasks
1. **Rehearse the 3-Minute Live Demo Script** from `README.md` (`uvicorn backend.api.app:app --port 8000` or `docker compose -f docker/docker-compose.v2.yml up`) with Wi-Fi unplugged and capture a 60-second backup video.
2. **Prepare Dec 9 Whiteboard Defense:** Review each of the 5 agent boundaries (`parsers.py`, `anomaly.py`, `correlation.py`, `predictor.py`, `advisor.py` + `safety.py`), Pydantic contracts, TreeSHAP (`pred_contrib=True`), damped Holt TTF, and the real vs. LOSO benchmark tables.

---

## Session History
| Timestamp (IST) | Session Summary | Updated By |
| :--- | :--- | :--- |
| `2026-12-03` | Initialized hackathon governance, context synthesis, architecture skeleton, execution plan, and kickoff prompt. | Agent (Setup) |
| `2026-12-07 12:46` | Built and verified v1 vertical slice (`src/` + `ui/`). | Agent (v1 Build) |
| `2026-12-08 00:02` | Backed up v1 to `v1-backup` (`v1-snapshot`) and prepared clean `v2-clean` workspace (`backend/` + `frontend/` MUI v6 + Drain3 + LightGBM + Ollama) with `data/` preserved. | Agent (v2 Prep) |
| `2026-12-08 00:27` | Completed & verified Phase 1 (`backend/config.py`, `backend/schemas.py`, `backend/ingest/*`, `tests/test_ingest.py`). | Agent (Phase 1) |
| `2026-12-08 00:46` | Completed & verified Phase 2 (`backend/agents/{baseline,anomaly,correlation,predictor}.py`, `backend/ml/*`, `tests/test_agents_ml.py`). | Agent (Phase 2) |
| `2026-12-08 00:53` | Completed & verified Phase 3 (`data/runbooks/incident_playbooks_v2.yaml`, `backend/agents/{advisor,safety,graph}.py`, `backend/telemetry/tracker.py`, `tests/test_advisor_safety.py`). | Agent (Phase 3) |
| `2026-12-08 01:18` | Completed & verified Phase 4 (`backend/api/*`, `tests/test_api.py` 8 passed, live `uvicorn` verified). | Agent (Phase 4) |
| `2026-12-08 04:56` | Completed & verified Phase 5 (`frontend/` MUI v6 SPA; `npm install` + `tsc -b && vite build` passed with 0 errors). | Agent (Phase 5) |
| `2026-12-08 05:05` | Completed & verified Phase 6 (`.dockerignore`, `docker/Dockerfile.v2`, `docker/docker-compose.v2.yml`, `tests/test_e2e_demo.py`, `README.md`, 33/33 tests passing, live localhost + 1-CPU/512MB Docker container verified). | Agent (Phase 6) |
| `2026-12-08 09:19` | Verified and fixed all 3 audit caveats (`parsers.py` gRPC/hpack `error_code`, `features.py` identifier-safe `TIMEOUT_OR_RESTART_RE`, `anomaly.py` Channel 2 threshold); refreshed checkpoints, retrained SHA-256 models, updated `eval_unified.json` (LOSO `F1=0.916`, Case-1 Real LGBM `AUROC=0.922`), and verified 33/33 tests passing. | Agent (Audit Fixes) |
