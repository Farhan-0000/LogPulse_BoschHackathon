# Session Handoff Log (`PROGRESS.md`)

> **Agent & Team Rule:** Read this file and `docs/PLAN.md` at the start of every session. Update the five sections below in place before ending your session (keep entries concise; move superseded items to the brief history table at the bottom if needed).

---

## Current State
- **Milestone 2 Audit:** AnomalyAgent implementation and demo benchmark work, but real OpenStack labeled abnormal data is currently missed (0/4 labeled windows flagged); milestone acceptance remains open pending calibration and validation on LogHub labels.
- **OpenStack Dataset Export:** OpenStack parsing now captures Nova request IDs as trace IDs and uses the structured HTTP response duration/status; `scripts/export_openstack_csv.py` exports the three bundled LogHub traces in chunks to `data/processed/openstack_logs.csv` with request, tenant, user, instance, HTTP, normalized event, and anomaly-label columns.
- **Phase:** **Phase 1 End-to-End Vertical Slice Built & Benchmark-Verified** (`Dec 7, 2026 @ 12:36 IST` @ VIT Chennai).
- **Architecture Lock:** **LOCKED (Velocity + Demo-Reliability Stack)** — 5 Pure Typed Python Agents (`LangGraph`-compatible DAG) + `FP32`/`INT8` ONNX Runtime + Exact Shapley XAI + Deterministic `SafetyValidator` + Stateless FastAPI Scrubber + **React + Vite + TypeScript + Tailwind + ReactFlow** UI.
- **Verified CLI Benchmark (`scripts/run_eval.py`):**
  - `LogPulse INT8`: **F1 = 0.989**, **Precision = 1.000**, **Recall = 0.977**, **Benign-Burst FPR = 0.0%** (vs. `100.0%` false alarms on Static 3σ & Uncorrelated Isolation Forest), **Avg Lead-Time = 9.8 min**, **`p95` Latency = 22.98 ms**, **ONNX INT8 Size = 2.29 KB (`-56.2%` vs FP32)**, **SHA-256 Verified = True**.

---

## Completed
- [x] Audited Milestone 2 end to end: project-specific tests pass (5/5); UTF-8 CLI evaluation reports demo-scenario F1 0.989 and benign-spike FPR 0%; direct replay of the 18,434-event OpenStack abnormal trace found 4 labeled windows but 0 predicted anomalies or early warnings.
- [x] Optimized the LogHub OpenStack path and added a chunked normalized CSV export for normal and abnormal traces, including supplied anomalous-instance labels.
- [x] Audited local Python/Node packages and optimized stack for hackathon velocity & zero-crash demo reliability (`ARCHITECTURE.md`, `PLAN.md`).
- [x] Implemented shared Pydantic v2 contracts (`src/schemas.py`), `.env.example`, `src/config.py`, `data/topology/service_dependencies.yaml`, and `data/runbooks/incident_playbooks.yaml`.
- [x] Implemented **Agent 1 (`ParserAgent`)**, SQLite WAL store (`src/ingest/store.py`), and 5 deterministic LogHub-attributed multi-service scenarios (`data/raw_slices/*.log` + custom `.log`/`.jsonl` auto-loader).
- [x] Implemented **Agent 2 (`AnomalyAgent`)** + `StaticZScoreBaseline` (`src/core/baseline.py`), **Agent 3 (`CorrelationAgent`)** with `NetworkX` Causal Evidence DAG, **Agent 4 (`PredictorAgent`)** with pure-Python `FP32`/`INT8` ONNX serializer (`src/core/onnx_builder.py`) + batched Shapley XAI + TTF, **Agent 5 (`AdvisorAgent`)** with Hybrid BM25+TFIDF RRF + 3-tier offline-safe NL Q&A, and mandatory **`SafetyValidator`** (`src/safety/guardrails.py`).
- [x] Built stateless FastAPI backend (`src/api/main.py`), cross-platform RSS/latency telemetry (`src/telemetry/tracker.py`), Docker edge config (`docker/Dockerfile.edge`, `docker/docker-compose.yml`), CLI scripts (`train_export_onnx.py`, `replay_or_seed.py`, `run_eval.py`), `README.md`, `tests/test_vertical_slice.py`, and the 3-tab **React + TypeScript + Tailwind + ReactFlow** dashboard (`ui/`).
- [x] Audited `Linkden_learning/` (`AERE — Autonomous Enterprise Resilience Engine`) and all 5 research papers in `study papers/` (`DeepLog`, `LogAnomaly`, `LogCNN`, `PLELog`, `LogRobust`) for high-velocity algorithmic, governance, evaluation, and React UX upgrades.
- [x] Ingested real LogHub datasets (`OpenStack/openstack_abnormal.log` + `anomaly_labels.txt`, `OpenStack_2k.log`, `HDFS_2k.log`, `BGL_2k.log`); added `_OPENSTACK_LOG_RE` + `time:` latency parser, adaptive sparse-span window compaction (`max_windows=60`) in `src/ingest/parser.py`, `nova-api`/`nova-scheduler` topology entries, and auto-discovery of `loghub_openstack_abnormal` (27,530 structured events indexed; `5/5 pytest` passed).

---

## Decisions Made
- **OpenStack Export Format:** Export all three bundled normal/abnormal traces in 5,000-line batches; include raw messages for auditability and label only abnormal-trace instances present in the provided anomaly label list.
- **Pure-Python ONNX Wire Serializer (`src/core/onnx_builder.py`):** Bypassed missing `onnx`/`skl2onnx` exporter packages by serializing spec-compliant Opset-13 `FP32` (`MatMul`) and `INT8` (`DynamicQuantizeLinear` + `MatMulInteger`) `.onnx` binaries directly from trained PyTorch weights, verified via `onnxruntime` and `models/sha256sums.txt`.
- **Stateless Scrubber Over WebSockets:** Used deterministic window indexing (`/api/scrub/{idx}`, `/api/step`, `/api/scenarios/{id}/load`) with optional `1s` frontend auto-play so judges can scrub smoothly to `T-10m` pre-outage without race conditions.
- **Batched Coalition Shapley XAI (`<0.4 ms`):** Computed exact baseline-comparison permutation Shapley values in a single batched `onnxruntime` call, avoiding `numba`/`shap` binary incompatibilities on `numpy 2.4`.

---

## Known Issues / Floor Clarifications Needed
- **Anomaly Agent real-data gap:** The OpenStack abnormal trace is aggregated to 32 wide windows; error rate remains 0%, resource telemetry is absent/defaulted, and max observed anomaly score is 0.405 vs. threshold 0.55. The detector flags none of the 4 windows containing supplied anomalous-instance IDs. Existing evaluation excludes this dataset and its label file.
- The full CSV is intentionally large (~133 MB) because it retains each original message and normalized template; use repeated `--input` options to export a subset.
- **Organizer Log Repo Drop-In:** Drop official organizer log files into `data/raw_slices/` (or paste via UI **Paste / Upload `.log`**) once downloaded on floor and tune service mappings in `data/topology/service_dependencies.yaml` if custom service names appear.
- **Exact Venue Bell Cutoff Hours:** Confirm Day 1 close and Day 2 final submission times with floor organizers.

---

## Next Tasks
- Calibrate OpenStack windowing/features and anomaly thresholds against `anomaly_labels.txt`; add a labeled-data evaluation with precision/recall and evidence checks before re-closing Milestone 2.
- Re-run `python scripts/export_openstack_csv.py` after changing the bundled OpenStack source files or parser.
1. **Drop In Organizer Dataset (`Member 1 & Member 2`):** Copy official organizer `.log`/`.jsonl` files into `data/raw_slices/` and run `python scripts/replay_or_seed.py`.
2. **Mentor Check-In (`All 5 Members`):** Demo the live 3-tab vertical slice early to visiting BGSW mentors and gather domain feedback.
3. **UI Polish & Custom Topology Tuning (`Member 3 & Member 5`):** Refine ReactFlow node positions/colors and runbook hints based on organizer dataset services.

---

## Session History
| Timestamp (IST) | Session Summary | Updated By |
| :--- | :--- | :--- |
| `2026-12-03` | Initialized hackathon governance, context synthesis, architecture skeleton, execution plan, and kickoff prompt. | Agent (Setup) |
| `2026-12-07 11:55` | Executed Day-1 Kickoff Lock for `LogPulse: Predictive Incident Intelligence`. | Agent (Kickoff Lock) |
| `2026-12-07 12:46` | Locked Velocity + Demo-Reliability stack and built/verified complete 5-Agent + ONNX INT8 + SafetyGate + FastAPI + React/ReactFlow vertical slice (`5/5 pytest` passed, `tsc + vite build` clean, `F1=0.989`). | Agent (Phase 1 Build) |
| `2026-12-07 13:35` | Completed deep audit of `Linkden_learning/` (`AERE`) and `study papers/` (5 canonical log-analytics papers); queued high-leverage upgrades pending team selection. | Agent (Research Audit) |
| `2026-12-07 13:15` | Verified downloaded LogHub datasets (`OpenStack` full + `2k`, `HDFS_2k`, `BGL_2k`); fixed sparse-span windowing blowup (`max_windows=60`), added real OpenStack log/latency parser & topology, and wired `loghub_openstack_abnormal` with `anomaly_labels.txt` ground truth (`27,530` events indexed, `5/5 pytest` passed). | Agent (Real Dataset Integration) |
