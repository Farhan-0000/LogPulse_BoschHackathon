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
- **Zero-Hardware / Software-in-the-Loop (SiL) Discipline:** Prove edge/gateway readiness via resource-capped Docker (`--cpus="1.0" --memory="512m"`), quantized inference (INT8 ONNX, pinned CPU threads), real attributed log dataset replay (organizer repo + HDFS/BGL/OpenStack; never `random.uniform()` noise), interactive fault/scenario injection, and an offline/air-gap mode.
- **Offline & Venue Wi-Fi Resilience:** Campus Wi-Fi is unreliable under load. Cache weights, wheels, and log slices locally; provide local model/rule fallbacks when cloud APIs fail; keep demo execution 100% localhost-capable.
- **Dataset & Weight Attribution:** Explicitly cite and attribute every public dataset (e.g., LogHub HDFS/BGL/OpenStack, organizer repo) and pretrained model in `README.md` and code headers.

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

## 4. Preferred Modular Tech Stack
No stack restrictions are stated in `BGSW.pdf`. Default to the simplest subset of this battle-tested stack that fits the Day-1 problem statement:

- **Backend & APIs:** Python 3.11+, FastAPI (REST + WebSockets), Pydantic v2, standalone CLI evaluation scripts (`scripts/run_eval.py`). *(Use C++ / ROS / Tree-sitter AST only if explicitly required by an automotive/robotics/SE track.)*
- **Edge AI, ML & Vision:** PyTorch / scikit-learn → exported to **ONNX Runtime** (INT8 quantized, `intra_op_num_threads=2`) or TFLite; OpenCV; ByteTrack (if tracking); SHAP / Grad-CAM for explainability.
- **GenAI, Agents & Multimodal RAG:** LangGraph (stateful graph with a mandatory deterministic rule-based safety validator node), Hybrid Retrieval (BM25 + Qdrant/Chroma local vector store + reranker), layout-aware PDF/table extraction, cloud LLM API paired with a local model fallback.
- **IIoT & SiL Simulation:** Local MQTT broker (Mosquitto/EMQX using ISA-95 Unified Namespace topics, e.g., `bosch/line1/asset01/telemetry`) or `asyncua` OPC UA; Python Virtual Asset Simulator + Interactive Fault Injector; optional laptop webcam/mic or smartphone sensor stream (Phyphox/Sensor Logger).
- **Frontend / Demo UI:** React (Vite + TypeScript + Tailwind) or Streamlit—structured into 3 views: **Live Demo & Fault Injector**, **Edge Telemetry & Architecture**, and **Evaluation Metrics**.
- **Infra & Reproducibility:** Docker & Docker Compose (explicit CPU/memory limits + `--network none` / air-gap simulation toggle).

---

## 5. Code Quality & Engineering Standards
- **Vertical Slice First:** Connect `ingest/sim → inference/agent → safety check → API → UI` end-to-end on Day 1 before adding secondary features.
- **Strict Boundaries & Typing:** Keep ingestion, core ML/agent logic, deterministic safety rules, API routes, and UI in separate modules. Use Python type hints + Pydantic models across all module boundaries (and strict TypeScript if using React).
- **Config & Secrets Hygiene:** Load all configuration, thresholds, and API keys via `.env` (provide `.env.example`). Zero hardcoded secrets or machine-specific absolute paths.
- **Built-In Instrumentation:** Measure and expose end-to-end latency (`p50`/`p95` in ms: ingest + preprocess + inference + safety check), memory/model size deltas (FP32 vs. INT8 where applicable), and SHA-256 model weight verification with safe fallback.
- **Graceful Degradation:** External API timeouts, malformed inputs, or simulated cloud disconnects must degrade cleanly to local fallbacks or safe-state alerts—never crash the demo loop.
