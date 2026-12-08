# Session Handoff Log (`PROGRESS.md`)

> **Agent & Team Rule:** Read this file and `docs/PLAN.md` at the start of every session. Update the five sections below in place before ending your session.

---

## Current State
- **Active Branch:** `main` (synced with `v2-clean`) — **Initial Phases 1–6 + Audit Fixes Complete; Ready for Fresh 5-Domain Rebuild (Phases 1R → 2R → 3R)**.
- **v1 Backup:** Full legacy `src/`, `ui/`, `scripts/`, `training/`, and v1 `tests/` remain safely on Git branch `v1-backup` (tag `v1-snapshot`).
- **Fresh Raw Datasets Now On Disk (`data/raw_slices/` — old `HDFS_2k.log`, `BGL_2k.log`, and flat `AIOpsArena/Case-*` were intentionally removed by user):**
  1. `data/raw_slices/AIOpsArena/single/{Case-1,Case-2}/` (`log/log.csv`, `metric/{container,istio}/*.csv`, `trace/trace.csv`, `groundtruth/groundtruth.json`)
  2. `data/raw_slices/AIOpsArena/complex/{Case-1,Case-2}/` (same structure — multi-fault complex operational scenarios)
  3. `data/raw_slices/BGL/BGL.log` (`708.8 MiB`, 4.75M lines — leading alert tag read ONLY in `splits.py`, NEVER in parsers/features)
  4. `data/raw_slices/Hadoop/` (`55` `application_*/container_*.log` folders in Log4j format + `abnormal_label.txt` — labels read ONLY in `splits.py`)
  5. `data/raw_slices/HDFS_v1/` (`HDFS.log` `1,578 MB` / 11.1M lines + `preprocessed/anomaly_label.csv` — labels read ONLY in `splits.py`)
  6. `data/raw_slices/OpenStack/` (`openstack_normal1.log`, `openstack_normal2.log`, `openstack_abnormal.log`, `anomaly_labels.txt`)
- **Existing Verified v2 Codebase (`backend/` + `frontend/` + `docker/`):**
  - Full 5-agent + `SafetyValidator` `LangGraph` backend, stateless FastAPI REST API, Material UI v6 3-tab frontend (`frontend/dist/`), 2-stage Docker (`logpulse-v2:edge`, `208.6 MiB / 512 MiB` RAM), and `33/33` passing v2 tests are already built and verified (including all 3 post-audit fixes: gRPC/hpack `error_code` extraction, identifier-safe `TIMEOUT_OR_RESTART_RE`, and calibrated Channel 2 threshold).
  - **Note:** Currently cached `data/processed/v2/`, `data/processed/logpulse_v2.db`, and `models/v2/` are from the **previous** dataset layout (`aiops_case1/2`, `hdfs_2k`, `bgl_2k`) and should be wiped cleanly at the start of **Phase 1R** for a fresh end-to-end ingestion, training, and evaluation run.

---

## Completed
- [x] Phase 1: Foundation, contracts, Drain3 parsers, dense grids, 5 scenarios, SQLite WAL store, checkpointed ingest CLI (`tests/test_ingest.py`: 10 passed).
- [x] Phase 2: Agents 2–4, purged splits, file-locked trainer, SHA-256 checksums, unified real + LOSO evaluator (`tests/test_agents_ml.py`: 7 passed).
- [x] Phase 3: 10 v2 runbooks, `AdvisorAgent`, deterministic `SafetyValidator`, conditional `LangGraph` orchestrator, `TelemetryTracker` (`tests/test_advisor_safety.py`: 4 passed).
- [x] Phase 4: Stateless FastAPI REST API (`backend/api/*`) + `tests/test_api.py` (8 passed).
- [x] Phase 5: Material UI v6 3-tab React + TypeScript dashboard (`frontend/` -> `frontend/dist/` built with 0 errors).
- [x] Phase 6: `.dockerignore`, `docker/Dockerfile.v2`, `docker/docker-compose.v2.yml`, `tests/test_e2e_demo.py` (4 passed; **33/33 total passing**), `README.md`, live localhost + 1-CPU/512MB Docker verification (`208.6 MiB / 512 MiB`).
- [x] Post-Audit Fixes: Fixed gRPC/hpack `error_code` extraction, identifier-safe `TIMEOUT_OR_RESTART_RE`, and calibrated `AnomalyAgent` Channel 2 threshold (LOSO `F1=0.916`, Case-1 Real LGBM `AUROC=0.922`).
- [x] Replaced `data/raw_slices/` with the expanded 5-domain real dataset suite (`AIOpsArena/{single,complex}`, `BGL`, `Hadoop`, `HDFS_v1`, `OpenStack`) and synchronized `GEMINI.md` + `docs/PROGRESS.md` for a clean rebuild.

---

## Decisions Made
- **Per-Domain Unsupervised `AnomalyAgent` + Unified Multi-Domain `LightGBM`:** Each real domain (`aiops`, `openstack`, `bgl`, `hdfs`, `hadoop`, `scenarios`) calibrates its own `anomaly_<domain>.joblib` on its own clean baseline (preventing cross-domain distribution dilution), while `predictor_real_lgbm.joblib` trains across ALL real domains' `train` splits using native `NaN` split routing.
- **Memory-Safe Streaming Ingest Required for Phase 1R:** `HDFS_v1/HDFS.log` (1.58 GB / 11.1M lines) and `BGL/BGL.log` (709 MB / 4.75M lines) MUST be streamed line-by-line into `(service, 1m)` aggregations, `entity_sessions.parquet`, and bounded SQLite samples (`logpulse_v2.db < 300 MB`), never materialized as 11M Pydantic objects in RAM.
- **Zero Label Leakage:** Raw ground-truth files (`groundtruth.json`, `anomaly_labels.txt`, `anomaly_label.csv`, `abnormal_label.txt`, and BGL's leading alert column) are read strictly inside `backend/ml/splits.py` and `backend/ml/evaluate.py`.

---

## Known Issues / Notes
- Existing `data/processed/v2/`, `data/processed/logpulse_v2.db`, and `models/v2/` reflect the old raw layout (`aiops_case1/2`, `hdfs_2k`, `bgl_2k`); wipe them at the start of Phase 1R.
- Note that the 3 post-audit fixes in `parsers.py`, `features.py`, and `anomaly.py` are already applied in the working tree — preserve them during Phase 1R–2R updates!
- Deferred non-blocking polish ideas are tracked in `TODO.md`.

---

## Next Tasks
1. **Run Phase 1R (Fresh 5-Domain Streaming Ingestion):** Clean old `data/processed/v2/`, `logpulse_v2.db`, `models/v2/`; add Hadoop Log4j parser & streaming BGL/HDFS_v1/Hadoop/AIOpsArena (`single`+`complex`) builders; smoke-test (`--smoke`), run `pytest tests/test_ingest.py`, and run full checkpointed `--all` (15 cases total).
2. **Run Phase 2R (Multi-Domain Purged Splits, Training & Unified Benchmarks):** Build purged sidecar labels for all 5 real domains + 5 scenarios, train all 6 domain `AnomalyAgent`s + unified multi-domain `LightGBM`, verify `models/v2/sha256sums.txt`, and regenerate `data/processed/v2/eval_unified.json`.
3. **Run Phase 3R (Orchestrator, API, UI Benchmarks & Docker Sync):** Wire new domain models/aliases/runbooks, render all real holdouts dynamically in `BenchmarksPage.tsx`, rebuild `frontend/dist/`, run full `pytest`, and rebuild/smoke-test the `1 CPU / 512 MB` Docker container.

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
| `2026-12-08 09:19` | Verified and fixed all 3 audit caveats (`parsers.py` gRPC/hpack `error_code`, `features.py` identifier-safe `TIMEOUT_OR_RESTART_RE`, `anomaly.py` Channel 2 threshold); verified 33/33 tests passing. | Agent (Audit Fixes) |
| `2026-12-08 10:06` | Updated `GEMINI.md` to locked v2 stack and refreshed `docs/PROGRESS.md` with the new 5-domain `data/raw_slices/` layout (`AIOpsArena/{single,complex}`, `BGL`, `Hadoop`, `HDFS_v1`, `OpenStack`) ready for Phase 1R–3R rebuild in a fresh session. | Agent (Handoff Prep) |
