# Session Handoff Log (`PROGRESS.md`)

> **Agent & Team Rule:** Read this file and `docs/PLAN.md` at the start of every session. Update the five sections below in place before ending your session.

---

## Current State
- **Active Branch:** `v2-clean` (clean workspace ready for **Phase 1: Foundation, Contracts & Ingestion**).
- **v1 Backup:** Full legacy `src/`, `ui/`, `scripts/`, `training/`, and v1 `tests/` are preserved safely on Git branch `v1-backup` (tag `v1-snapshot`).
- **v2 Architecture Lock (`backend/` + `frontend/`):**
  - **Unified 5-Agent + SafetyGate Pipeline** orchestrated via `LangGraph StateGraph` (conditional routing):
    - Agent 1: `Drain3` template miner + dense `(service, 1m)` grid (with `heartbeat_missing`) + OpenStack `instance_id` entity sessions + SQLite WAL (`data/processed/logpulse_v2.db`).
    - Agent 2: 3-channel calibrated `AnomalyAgent` (rolling MAD/silence + `IsolationForest` with benign-burst gate + Order-1 Markov entity-sequence).
    - Agent 3: Dynamic trace-inferred (`trace.csv`) + `service_dependencies.yaml` `NetworkX` Causal RCA DAG.
    - Agent 4: `LightGBM` failure predictor (`H=15m`) + native exact TreeSHAP (`pred_contrib=True`) + damped Holt TTF.
    - Agent 5: Hybrid BM25 + TF-IDF Cosine RRF runbooks + **Local Ollama** tool-using NL Advisor (with deterministic offline SQL fallback).
    - Guardrail: Mandatory deterministic `SafetyValidator`.
  - **Frontend (`frontend/`):** Simplified 3-page **React + TypeScript + Material UI (MUI v6)** SPA (`1. Incident Demo`, `2. Logs & AI Advisor`, `3. Benchmarks`) with `@xyflow/react` + `@dagrejs/dagre` auto-layout.
- **Preserved Local Assets (`data/` untouched on disk):**
  - `data/raw_slices/AIOpsArena/{Case-1,Case-2}`, `data/raw_slices/OpenStack/` (`normal1`, `normal2`, `abnormal`, `anomaly_labels.txt`), `data/raw_slices/HDFS_2k.log`, `data/raw_slices/BGL_2k.log`, `data/topology/service_dependencies.yaml`, `data/runbooks/incident_playbooks.yaml`.

---

## Completed
- [x] Audited v1 codebase and identified root causes of real-data detection gaps (synthetic-only predictor, `0/7` OpenStack detection, `threshold=0.0` bug, missing heartbeat rows on AIOpsArena Case-2 pod failures, split-brain UI).
- [x] Updated `.gitignore` to keep large raw datasets (`AIOpsArena/`, `BGL.log`, `openstack_normal*.log`) and generated artifacts (`data/processed/v2/`, `models/v2/`, `frontend/dist/`) out of Git while intact on disk.
- [x] Committed full v1 backup on branch `v1-backup` (tagged `v1-snapshot`).
- [x] Created clean `v2-clean` branch, removed legacy `src/`, `ui/`, `scripts/`, `training/`, and v1 `tests/test_*.py`, and pointed root `package.json` workspaces to `frontend`.

---

## Decisions Made
- **Clean Rebuild on `v2-clean`:** Build strictly under `backend/` and `frontend/` while keeping `data/` at the repo root (zero dataset duplication, zero legacy test/import collisions).
- **Native LightGBM + Exact TreeSHAP (`pred_contrib=True`):** Replaces synthetic PyTorch/ONNX MLP with real-data training, native `NaN` handling, and `<1 ms` exact TreeSHAP with zero `shap`/`numba` dependency traps.
- **Local Ollama Only + Deterministic Offline Fallback:** Removes cloud API glue (Groq/Gemini) for simplicity and 100% air-gap demo reliability.
- **Hackathon Speed Guardrails:** Always smoke-test (`--smoke` / 100 rows) before long runs, checkpoint per dataset/stage, cap debugging snags at 2–3 attempts before adopting a simpler fallback, and log non-blocking polish items in `TODO.md`.

---

## Known Issues / Notes
- Legacy `docs/ARCHITECTURE.md` and `docs/PLAN.md` still describe the v1 `src/`/`ui/` prototype; follow the v2 `backend/` + `frontend/` plan in the Dev Prompts (and update docs in Phase 6).

---

## Next Tasks
1. **Run Dev Prompt 1:** Build Phase 1 (`requirements.txt`, `.env.example`, `backend/config.py`, `backend/schemas.py`, `backend/ingest/*`, `tests/test_ingest.py`) and smoke-test + run full checkpointed ingest.
2. **Run Dev Prompts 2–6 in order:** Agents 2–4 & ML (`Phase 2`) -> Advisor, Safety & LangGraph (`Phase 3`) -> Stateless FastAPI (`Phase 4`) -> Clean Material UI v6 Frontend (`Phase 5`) -> Multi-stage Docker & Demo Verification (`Phase 6`).

---

## Session History
| Timestamp (IST) | Session Summary | Updated By |
| :--- | :--- | :--- |
| `2026-12-03` | Initialized hackathon governance, context synthesis, architecture skeleton, execution plan, and kickoff prompt. | Agent (Setup) |
| `2026-12-07 12:46` | Built and verified v1 vertical slice (`src/` + `ui/`). | Agent (v1 Build) |
| `2026-12-08 00:02` | Backed up v1 to `v1-backup` (`v1-snapshot`) and prepared clean `v2-clean` workspace (`backend/` + `frontend/` MUI v6 + Drain3 + LightGBM + Ollama) with `data/` preserved. | Agent (v2 Prep) |
