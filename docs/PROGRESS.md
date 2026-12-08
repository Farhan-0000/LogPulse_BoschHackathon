# Session Handoff Log (`PROGRESS.md`)

> **Agent & Team Rule:** Read this file and `docs/PLAN.md` at the start of every session. Update the five sections below in place before ending your session.

---

## Current State
- **Active Branch:** `main` (synced with `v2-clean`) — **ALL REBUILD PHASES COMPLETE (Phases 1R + 2R + 3R Verified End-to-End Across All 5 Real Domains, 15 Cases, 35/35 Tests, and 1 CPU / 512 MiB Docker Container)**.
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
  - **Phases 1R → 2R → 3R Complete:**
    - `data/processed/v2/` holds 45 zstd feature Parquets + 11 purged label sidecars + `data_quality_report.json` + `eval_unified.json` across 15 cases; `data/processed/logpulse_v2.db` is `185.34 MB` (WAL mode, `199,513/199,513` `sample_log_ids` verified).
    - `models/v2/` holds all 8 SHA-256 verified models (`anomaly_{aiops,openstack,bgl,hdfs,hadoop,scenarios}.joblib`, `predictor_real_lgbm.joblib`, `predictor_lgbm.joblib`).
    - `backend/agents/graph.py` routes all 6 domain models with lazy window-slicing & LRU-4 heavy-case eviction for 512 MiB edge stability; `data/runbooks/incident_playbooks_v2.yaml` now includes `RB-HADOOP-MR-11` and `RB-BGL-HW-12`; `data/topology/service_dependencies.yaml` covers Hadoop/HDFS/BGL services.
    - `frontend/dist/` rebuilt with 0 TypeScript/Vite errors displaying all 8 real holdouts + caveats dynamically in `BenchmarksPage.tsx`.
    - **35/35** v2 tests passing across all 5 test suites; live `1 CPU / 512 MiB` Docker container (`logpulse-v2:edge`) smoke-tested across all 5 real domains (`434.9 MiB / 512 MiB` under full 5-domain stress, `sha256_verified: true`, `cases_loaded: 15`).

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
- [x] **Phase 1R (Fresh 5-Domain Streaming Ingestion):** Wiped stale `data/processed/v2*`, `logpulse_v2*.db*`, and `models/v2*`; added Hadoop Log4j parser with container-role mapping & multiline Java stack trace inheritance, gRPC `code = <Name>` extraction, `trace_id=` stripping before `TIMEOUT_OR_RESTART_RE`, and memory-safe streaming builders for HDFS_v1 (11.1M lines -> 575,061 `blk_*` sessions, 6,966 dense windows), BGL (4.75M lines -> 274,830 sparse-guarded windows across 27,483 active minutes), Hadoop (55 `application_*` job sessions, 6,064 windows), OpenStack (3 traces, 2,070 instance sessions), AIOpsArena (`single`/`complex` Case-1/2), and 5 validation scenarios. Verified `--smoke --force` (`9.62s`), `pytest tests/test_ingest.py` (`11/11` passed), and full `--all` (`15/15` cases, `185.34 MB` SQLite DB, `199,513/199,513` `sample_log_ids` verified).
- [x] **Phase 2R (Multi-Domain Purged Splits, Per-Domain AnomalyAgents, Unified LightGBM & 8-Holdout Benchmarks):** Built leakage-safe sidecar label Parquets (`splits/*_labels.parquet`) + `data_quality_report.json` across all 5 real domains + 5 scenarios (fixing `datetime64[us]` epoch scaling via `.dt.as_unit("s")`). Optimized `AnomalyAgent` rolling MAD + `Order1MarkovSequenceScorer` log-prob cache (~22x faster on 274k BGL rows and 575k HDFS sessions). Trained all 6 domain-calibrated `AnomalyAgent`s + unified multi-domain `predictor_real_lgbm.joblib` (`194,633` real rows, `4,451` positives across all 5 real domains with domain-balanced sample weights) + `predictor_lgbm.joblib` (`8/8` SHA-256 verified). Verified smoke chain, `pytest tests/test_agents_ml.py` (`8/8`), and full `eval_unified.json` (7/7 = 100% AIOpsArena RCA Top-1, HDFS Ch3 Markov `AUROC=0.984`/`F1=0.603` on 229.7k held-out blocks, Hadoop `F1=0.800`/`AUROC=0.892`, OpenStack `Recall=1.000`/`AUROC=0.996`, BGL Real LGBM `AUROC=0.913`, 5-Scenario LOSO `F1=0.916`/`Benign FPR=0.0%`/`RCA Top-1=100%`).
- [x] **Phase 3R (Orchestrator, API, Runbooks, MUI Benchmarks & Edge Docker Sync):** Added `RB-HADOOP-MR-11` and `RB-BGL-HW-12` playbooks + Hadoop/HDFS/BGL topology metadata; wired all 6 domain models in `graph.py` with lazy vectorized slicing for 274k-row BGL and LRU-4 heavy-case eviction for 512 MiB edge stability; updated `context.py` case ordering (15 cases) + legacy aliases; rebuilt `frontend/dist/` (`tsc -b && vite build`, 0 errors) with dynamic 8-holdout `BenchmarksPage.tsx` and smart fault windows; verified **35/35** v2 tests passing; rebuilt & smoke-tested `logpulse-v2:edge` (`1 CPU / 512 MiB`, `434.9 MiB / 512 MiB` under 5-domain cold-cache stress, `sha256_verified: true`, `cases_loaded: 15`); updated `README.md` and `docs/PROGRESS.md`.

---

## Decisions Made
- **Per-Domain Unsupervised `AnomalyAgent` + Unified Multi-Domain `LightGBM`:** Each real domain (`aiops`, `openstack`, `bgl`, `hdfs`, `hadoop`, `scenarios`) calibrates its own `anomaly_<domain>.joblib` on its own clean baseline (preventing cross-domain distribution dilution), while `predictor_real_lgbm.joblib` trains across ALL real domains' `train` splits using native `NaN` split routing.
- **Bounded Priority Log Sampling (`_BucketLogSampler`):** Multi-million-line streams (`HDFS_v1`, `BGL`, `Hadoop`, `AIOpsArena`) and large OpenStack normal traces retain prioritized `FATAL`/`ERROR`/`WARN` + capped `INFO` samples per `(service, minute)` so `logpulse_v2.db` stays compact (`185.34 MB < 300 MB`) while guaranteeing 100% of `TelemetryWindow.sample_log_ids` exist in SQLite.
- **Domain-Balanced Sample Weights for Unified Multi-Domain LightGBM:** `predictor_real_lgbm.joblib` trains across all 194,633 real train rows (`aiops`, `bgl`, `hdfs`, `hadoop`, `openstack`) with inverse-domain-frequency `sample_weight` (`target_cap=20,000`) so 165k BGL rows never drown out AIOpsArena/HDFS/Hadoop/OpenStack signals while retaining 100% of real training rows.
- **Edge-Safe Lazy Slicing & Bounded LRU Cache (`backend/agents/graph.py`):** Cases with `>25k` window rows (e.g., `bgl_full` at `274,830` rows) store compact vectorized `findings_df` and materialize Pydantic `AnomalyFinding` objects lazily per `[w-30..w]` playback window; `entity_sessions.parquet` files `>2 MB` (`hdfs_v1` 575k blocks) are not held in runtime RAM; non-scenario caches evict via LRU-4 so the `512 MiB` Docker container stays safely under cap even after probing all 5 real domains.
- **Zero Label Leakage:** Raw ground-truth files (`groundtruth.json`, `anomaly_labels.txt`, `anomaly_label.csv`, `abnormal_label.txt`, and BGL's leading alert column) are read strictly inside `backend/ml/splits.py` and `backend/ml/evaluate.py`.

---

## Known Issues / Notes
- All 35/35 v2 tests pass (note: on Windows, `TestClient` requires loopback socket creation outside strict socket-blocking sandboxes).
- All 3 post-audit fixes in `parsers.py`, `features.py`, and `anomaly.py` are preserved and covered by regression tests in `tests/test_ingest.py` and `tests/test_agents_ml.py`.
- Deferred non-blocking polish ideas are tracked in `TODO.md`.

---

## Next Tasks
1. **Demo Rehearsal & 60s Backup Video:** Capture localhost walkthrough across Tab 1 (`scenario_db_pool_cascade` W24, `scenario_memory_leak_oom` W21/W26, `scenario_benign_batch_burst` W16, `aiops_complex_case1` W1613, `bgl_full` W22523, `hadoop_jobs` W2900), Tab 2 (Citation lookup + offline AI Advisor), and Tab 3 (5-domain 8-holdout Benchmarks + Air-Gap toggle).
2. **Dec 9 Physical Interview Whiteboard Drill:** Review 5-agent boundaries, Drain3 masking, 3-channel AnomalyAgent + Order-1 Markov, LightGBM native NaN + TreeSHAP, damped Holt TTF, and SafetyValidator rules across all 5 team members.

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
| `2026-12-08 10:44` | Completed **Phase 1R** clean streaming ingestion rebuild across all 15 cases (5 real domains + 5 scenarios): Hadoop Log4j parser + multiline stack traces, gRPC `code=` extraction, `trace_id=` stripping, streaming HDFS_v1/BGL/Hadoop/AIOpsArena builders, `--smoke` (`9.62s`), `pytest tests/test_ingest.py` (`11/11`), full `--all` (`185.34 MB` SQLite WAL DB, `199,513/199,513` `sample_log_ids` verified). | Agent (Phase 1R) |
| `2026-12-08 11:02` | Completed **Phase 2R** multi-domain purged splits, 6 per-domain calibrated `AnomalyAgent`s + unified multi-domain `LightGBM` (`194,633` real rows, `8/8` SHA-256 verified), and separated 8-holdout Real + 5-Scenario LOSO benchmarks (`eval_unified.json`, `pytest tests/test_agents_ml.py`: `8/8` passed). | Agent (Phase 2R) |
| `2026-12-08 11:28` | Completed **Phase 3R** end-to-end sync: added `RB-HADOOP-MR-11`/`RB-BGL-HW-12` + Hadoop/HDFS/BGL topology, wired 6 domain models + lazy BGL slicing/LRU-4 cache in `graph.py`, updated `context.py` ordering & aliases, rebuilt `frontend/dist/` with dynamic 8-holdout `BenchmarksPage.tsx` (0 errors), passed **35/35** v2 tests, rebuilt & verified `1 CPU / 512 MiB` Docker container (`434.9 MiB / 512 MiB`, `cases_loaded: 15`, `sha256_verified: true`), and refreshed `README.md`. | Agent (Phase 3R) |
