# GEMINI.md — BGSW AI Innovation Hackathon Agent Rules

## 1. Mandatory Session Protocol
1. **Before writing code or making plans:** Read `docs/PROGRESS.md` and `docs/PLAN.md` first. Read `docs/ARCHITECTURE.md` and `docs/CONTEXT.md` whenever touching system design, stack, or constraints.
2. **Pre-Kickoff Lock:** While `[TBD — LOCK ON PROBLEM STATEMENT]` placeholders exist in `docs/ARCHITECTURE.md`, **do NOT invent domain features or guess the problem statement**. Only build generic infrastructure or run `docs/KICKOFF_PROMPT.md` once the prompt drops.
3. **Before ending any session:** Update `docs/PROGRESS.md` (`Current State`, `Completed`, `Decisions Made`, `Known Issues`, `Next Tasks`) and sync task statuses in `docs/PLAN.md`.

---

## 2. Hard Constraints (From Official Invite, Dec 7 Prompt & BGSW Precedents)
- **Event & Stakes:** BGSW AI Innovation Hackathon — **Dec 7–8, 2026** (in-person, VIT Chennai), followed immediately by **Physical Hiring Interviews on Dec 9, 2026** (6-month Intern @ ₹40k/mo, Jan–Jul 2027; potential ₹16 LPA FTE in Bengaluru/Coimbatore).
- **Locked Problem Statement (`LogPulse: Predictive Incident Intelligence`):** 5-member randomly assigned team building a working Web/Docker multi-agent system (**3–5+ clearly defined agents**) covering: (1) log ingestion/parsing, (2) anomaly detection, (3) cross-service correlation, (4) ML failure prediction (`High`/`Medium`/`Low` risk), and (5) explainable remediation recommendations + NL AI Advisor.
- **Official Scope Exclusions:** Do **not** build a full monitoring suite (Dynatrace/Grafana integration), live production hooks, Kubernetes/multi-cluster setups, or anything impacting shared venue infrastructure.
- **Dec 9 Whiteboard Defensibility:** Every teammate is interviewed individually the morning after Day 2. Every module, agent boundary, model choice, schema, and trade-off must be clean, modular, and explainable on paper—no opaque magic or unexplainable glue code.
- **No Thin Wrappers or Slideware:** Official prompt and BGSW precedents explicitly prioritize a **working prototype over PowerPoint**. Ship live end-to-end execution, a **comparative baseline/ablation**, **quantitative metrics**, and **deterministic safety/validation guardrails**.
- **Zero-Hardware / Software-in-the-Loop (SiL) Discipline:** Prove edge/gateway readiness via resource-capped Docker (`--cpus="1.0" --memory="512m"`), lightweight CPU-pinned inference (`LightGBM` + `IsolationForest` + `Drain3` + Order-1 Markov, `<5 ms`/window), real attributed multi-domain datasets (`AIOpsArena/{single,complex}`, `LogHub` `OpenStack`/`BGL`/`Hadoop`/`HDFS_v1`; never `random.uniform()` noise), interactive fault/scenario playback, and an offline/air-gap mode.
- **Offline & Venue Wi-Fi Resilience:** Campus Wi-Fi is unreliable under load. Cache weights, wheels, and processed Parquet/SQLite slices locally; use **Local Ollama ONLY** with an instant deterministic offline fallback (zero cloud LLM API keys required); keep demo execution 100% localhost-capable.
- **Dataset & Weight Attribution:** Explicitly cite and attribute every public dataset (`LogHub` OpenStack/BGL/HDFS_v1/Hadoop, `AIOpsArena` single/complex) and open-source library (`Drain3`, `LightGBM`, `LangGraph`, `FastAPI`, `Material UI v6`, `ReactFlow`) in `README.md` and code headers.

---

## 3. Judging Criteria & Weights
> **Note:** The official `LogPulse` prompt specifies that mentors evaluate **both implementation/results and technical approach**, with heavy emphasis on a **working multi-agent prototype, explainable predictions, and dashboard demonstration** (not slides), without publishing numeric % weights. Retain provisional weights below unless mentors announce numeric overrides.

| Criterion | Provisional Weight | What BGSW Judges Look For |
| :--- | :---: | :--- |
| **Working Prototype & Systems Rigor** | **30%** | Live end-to-end execution; comparative model/baseline experiments; measured p50/p95 latency & RAM/disk footprint; CLI reproducibility. |
| **Business Impact & Feasibility** | **25%** | Solves a concrete Bosch industrial/mobility/SE problem (downtime, defects, safety, SDV velocity, energy); realistic deployment & ROI path. |
| **Technical Depth, Safety & XAI** | **20%** | Handles noisy/multimodal real-world inputs; deterministic safety validators clamping unsafe actions; explainability (SHAP, Grad-CAM, grounded citations). |
| **Innovation & Bosch Alignment** | **15%** | Smart architecture (e.g., fast edge model + async VLM/agent escalation, SiL fault injector) aligned with BGSW focus areas (Agentic AI, Edge AI, SDV, AI Security, CV). |
| **UX, Pitch & Interview Readiness** | **10%** *(+100% Dec 9 gate)* | Demo-first narrative, clear operator UI + evaluation tab, 60s backup video, and full team fluency for Dec 9 paper architecture defense. |

---

## 4. Locked v2 Modular Tech Stack (`backend/` + `frontend/`)
Do NOT modify legacy `src/` or `ui/` (kept only on `v1-backup` as reference). Build strictly under `backend/` and `frontend/`:

- **Backend, Storage & APIs:** Python 3.11+, stateless FastAPI REST (`backend/api/`), Pydantic v2 (`backend/schemas.py`), SQLite WAL (`data/processed/logpulse_v2.db`), zstd Parquet (`data/processed/v2/`), and explicit offline CLIs (`backend.ingest.cli`, `backend.ml.{splits,train,evaluate}`).
- **Log Mining, ML & XAI:** `Drain3` template miner (`<BLK>`, `<TRACE>`, `<UUID>`, `<IP>`, `<HEX>`, `<NUM>`); 3-channel per-domain calibrated `AnomalyAgent` (past-only Median/MAD + silence, past-only excess `IsolationForest` + Benign-Burst Gate, Order-1 Markov + lifecycle duration); `NetworkX` trace-inferred + YAML causal RCA DAG; unified `LightGBM` (`LGBMClassifier`, native `NaN` handling) + exact native TreeSHAP (`pred_contrib=True`, `<1 ms`, zero `shap`/`numba`) + damped Holt linear trend TTF (`phi=0.85`).
- **GenAI, Agents & Safety Guardrail:** Conditional `LangGraph StateGraph` orchestrator (`backend/agents/graph.py`), Hybrid BM25 + TF-IDF Cosine RRF runbooks (`data/runbooks/incident_playbooks_v2.yaml`), 4 read-only deterministic advisor tools, **Local Ollama ONLY** (`/api/chat`, `3.0s` timeout) → deterministic offline synthesizer fallback, and mandatory post-Advisor deterministic `SafetyValidator`.
- **Frontend / Demo UI (`frontend/`):** React 18 + TypeScript + Vite + **Material UI (MUI v6)** (Light-first with Dark toggle), `@tanstack/react-query`, `@xyflow/react` + `@dagrejs/dagre` auto-layout, and `recharts` — structured into 3 focused tabs: **1. Incident Demo**, **2. Logs & AI Advisor**, **3. Benchmarks**.
- **Infra & Reproducibility:** 2-stage Docker (`docker/Dockerfile.v2`, `docker/docker-compose.v2.yml`, `cpus: 1.0`, `mem_limit: 512m`, `AIR_GAP_MODE=true`) with `.dockerignore` excluding raw multi-GB logs/CSVs.

---

## 5. Code Quality & Engineering Standards
- **Vertical Slice First:** Connect `ingest/sim → inference/agent → safety check → API → UI` end-to-end on Day 1 before adding secondary features.
- **Strict Boundaries & Typing:** Keep ingestion, core ML/agent logic, deterministic safety rules, API routes, and UI in separate modules. Use Python type hints + Pydantic models across all module boundaries (and strict TypeScript if using React).
- **Config & Secrets Hygiene:** Load all configuration, thresholds, and API keys via `.env` (provide `.env.example`). Zero hardcoded secrets or machine-specific absolute paths.
- **Built-In Instrumentation:** Measure and expose end-to-end latency (`p50`/`p95` in ms + per-agent trace), live process RSS vs. `512 MB` container cap, safety clamp/block counts, and SHA-256 model weight verification (`models/v2/sha256sums.txt`) with safe analytical fallback.
- **Graceful Degradation:** External API timeouts, malformed inputs, or simulated cloud disconnects must degrade cleanly to local fallbacks or safe-state alerts—never crash the demo loop.
