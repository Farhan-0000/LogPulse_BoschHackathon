# Hackathon Execution Plan — LogPulse: Predictive Incident Intelligence (Velocity Stack)

> **Official Event Dates:** Dec 7–8, 2026 (Hackathon @ VIT Chennai) → Dec 9, 2026 (Physical Interviews @ VIT Chennai).  
> **Locked Stack:** FastAPI (Stateless Scrubber REST) + 5 Typed Python Agents (LangGraph-compatible) + ONNX `FP32`/`INT8` + Deterministic Safety Gate + **React (Vite + TS + Tailwind + ReactFlow)**.

---

## Phase 0: Kickoff, Stack Optimization & Mentor Calibration
**Window:** Day 1 (`Dec 7, 11:45 – 13:30 IST`)
- [x] **Capture Official Problem Statement (`11:45 – 12:00 IST`):** Locked `LogPulse: Predictive Incident Intelligence` 5 objectives, 5 scenarios, and 2-day milestones.
- [x] **Velocity & Demo-Reliability Stack Lock (`12:00 – 12:15 IST`):** Audited host Python/Node environment; locked React + ReactFlow UI, deterministic timeline scrubber, pure-Python Drain parser, ONNX `FP32`/`INT8` `TemporalFailureNet`, exact NumPy Shapley XAI, and 3-tier offline-safe Advisor.
- [ ] **Organizer Dataset Drop-In & Mentor Calibration (`12:15 – 13:30 IST` — All 5 Members):** Drop official organizer log files into `data/raw_slices/` and validate the 4 mentor calibration questions with visiting Bosch experts.

---

## Phase 1: Day 1 — "Build the System's Eyes" + End-to-End Vertical Slice
**Window:** Day 1 Afternoon → Day 1 Close (`Dec 7, 12:15 – 21:00 IST`)  
**Official Gates:** *Day 1 Milestone 1 (Dataset setup & exploration) + Day 1 Milestone 2 (Anomaly Agent with evidence) + Working End-to-End Vertical Slice*

- [x] **Shared Contracts, Topology & Runbooks (`src/schemas.py`, `src/config.py`, `data/` — Member 5 & Member 3):** Lock Pydantic v2 models, `service_dependencies.yaml`, and curated SRE/industrial runbooks.
- [x] **Day 1 Milestone 1 — `ParserAgent`, SQLite Store & 5 Real Log Scenarios (`src/ingest/` — Member 1):** Build multi-format log parser (OpenStack/HDFS/BGL/JSONL/CSV) + regex-Drain template miner + `60s` sliding-window metric aggregator + deterministic 5-scenario loader.
- [x] **OpenStack CSV Export:** Normalize bundled LogHub normal/abnormal OpenStack traces to CSV with Nova request context, HTTP fields, latency, and instance anomaly labels.
- [ ] **Day 1 Milestone 2 — Classical Baseline & `AnomalyAgent` (`src/core/baseline.py`, `src/core/anomaly.py` — Member 2):** Implementation and synthetic benchmark pass; acceptance remains open because the labeled real OpenStack abnormal trace currently produces no anomaly/early-warning detections. Retune and validate against labeled LogHub windows before marking complete.
- [x] **Initial `CorrelationAgent`, `PredictorAgent` (ONNX `FP32`/`INT8`), `AdvisorAgent` & `SafetyValidator` (`src/core/`, `src/safety/` — Members 3, 4, 5):** Wire full 5-agent vertical slice with exported ONNX weights (`models/sha256sums.txt`), exact Shapley drivers, hybrid runbook retrieval, and blast-radius/citation safety clamping.
- [x] **FastAPI Scrubber API & 3-Tab React + ReactFlow Dashboard (`src/api/`, `ui/` — Member 5 / React Lead):** Ship stateless playback/scrubber REST endpoints + dark-mode SRE React dashboard (Tab 1 Live Ops & ReactFlow RCA DAG, Tab 2 Telemetry & Air-Gap Toggle, Tab 3 Ablation Eval & Shapley XAI).
- [ ] **Day 1 Offline Checkpoint (`20:00 – 21:00 IST` — All):** Run `pytest`, `scripts/run_eval.py`, and full offline browser walkthrough (Wi-Fi off); update `docs/PROGRESS.md`.

---

## Phase 2: Day 2 — "Build the System's Brain & Advisor" Hardening & Organizer Data Tuning
**Window:** Day 2 Morning → Early Afternoon (`Dec 8, 08:30 – 14:00 IST`, `Start of Day 2 → T-4:00`)  
**Official Gate:** *Day 2 Milestone 3 (Correlation, Prediction, Explainable Recommendations & NL Advisor tuned on full organizer repo)*

- [ ] **Organizer Dataset Deep Tuning (`Member 1 & Member 2`):** Calibrate window thresholds, template masks, and anomaly boundaries on full organizer log files; verify zero false positives on normal spikes.
- [ ] **Causal Graph & Timeline Polish (`Member 3`):** Enrich ReactFlow node badges (`env`, `version`, `lag_seconds`, shared `trace_id`) and cross-service swimlane timelines.
- [ ] **Model Calibration & CLI Ablation Finalization (`Member 4`):** Re-run `scripts/train_export_onnx.py` & `scripts/run_eval.py` across organizer + LogHub slices; verify `F1 ≥ 0.85`, `Benign-Spike FPR < 10%`, and `FP32` vs. `INT8` delta.
- [ ] **Advisor NL Q&A + Edge Container Proof (`Member 5`):** Test interactive operator prompts (both online LLM/Ollama and `AIR_GAP_MODE=true`) and verify `docker compose` under `--cpus="1.0" --memory="512m"`.

---

## Phase 3: Feature Freeze, Polish, Backup Video & Final Milestone
**Window:** Day 2 Final 4 Hours (`Dec 8, 14:00 – 18:00 IST`, `T-4:00 → Final Demo`)
- [ ] **Hard Feature Freeze (`14:00 IST` / `T-4:00`):** Bug fixes, UX clarity, and demo timing only.
- [ ] **60-Second Unedited Backup Video (`15:00 IST` / `T-3:00`):** Capture localhost walkthrough showing timeline scrub to `T-12m` early warning, ReactFlow RCA graph, Shapley drivers, safety clamp, NL Advisor query, and Air-Gap toggle.
- [ ] **README & Attribution Audit (`15:30 IST` / `T-2:30`):** Complete `README.md` with Mermaid diagram, dataset/model citations, one-command startup, and `run_eval.py` tables.
- [ ] **Live Demo Rehearsal (`16:30 – 17:30 IST`):** Rehearse crisp 3-minute live prototype demo (working prototype over slides) with Wi-Fi unplugged.

---

## Phase 4: Team Cross-Brief & Dec 9 Physical Hiring Interviews
**Window:** Dec 8 Evening + **Dec 9, 2026 @ VIT Chennai**
- [ ] **5-Member Cross-Brief & Blank-Paper Sketch Drill (Dec 8 Night):** Every teammate draws the 5-agent pipeline, Pydantic contracts, ONNX/Shapley math, NetworkX correlation scoring, and safety clamp rules from memory.
- [ ] **Dec 9 Formal Arrival:** Arrive early in formal attire with printed resumes, passport photos, VIT ID, and academic certificates.
