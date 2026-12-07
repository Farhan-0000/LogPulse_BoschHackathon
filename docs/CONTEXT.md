# BGSW AI Innovation Hackathon — Context Synthesis

## ✅ Kickoff Resolutions & ⚠️ Remaining Unconfirmed Details (Dec 7, 2026)
The official Day-1 problem statement (**LogPulse: Predictive Incident Intelligence**) resolved core scope and team assumptions. Items marked **⚠️ UNCONFIRMED** must still be verified on the hackathon floor:

| Area | Kickoff Status (Dec 7, 2026) | Active Constraint / Remaining Check |
| :--- | :--- | :--- |
| **Problem Statement** | **✅ LOCKED:** *LogPulse: Predictive Incident Intelligence* | Multi-agent historical & streaming log analysis: parse → detect anomalies → correlate across services → predict failures (`High`/`Medium`/`Low`) → recommend actions + NL AI Advisor. |
| **Team Size & Formation** | **✅ LOCKED:** **5 randomly assigned members** | Free choice of architecture, stack, and agent count (minimum 3–5 distinct agents; 1 agent/module mapped per teammate for Dec 9 interview fluency). |
| **Datasets & Allowed Stack** | **✅ PARTIALLY LOCKED:** Organizer log repository provided (e.g., HDFS, BGL, OpenStack) | Additional datasets allowed if not excessively large and include ≥1 known failure scenario; **⚠️ confirm exact organizer repo URL/path** and attribute all public datasets/weights. |
| **Scope & Hardware** | **✅ LOCKED:** Web or Docker software prototype (no physical hardware track) | **Explicitly out of scope:** Full Dynatrace/Grafana rebuilds, live prod hooks, Kubernetes/multi-cluster setups, or impacting shared venue infra. |
| **Judging Rubric & Weights** | **⚠️ NUMERIC % UNCONFIRMED** | Prompt confirms mentors evaluate **implementation/results + approach**, prioritizing a **working prototype over slides** and **explainable predictions**. Retain provisional % weights unless announced. |
| **Exact Daily Bell Hours** | **⚠️ UNCONFIRMED** (Kickoff active Dec 7 ~11:45 IST) | Confirm exact Day 1 close / overnight access rule and Day 2 final submission & demo cutoff times with organizers. |
| **Submission & Interview Gate** | **⚠️ SUBMISSION PORTAL UNCONFIRMED** (Interviews fixed **Dec 9, 2026**) | Ship live Web/Docker prototype + Git repo + CLI evaluation harness; every teammate prepares for individual Dec 9 technical/whiteboard rounds. |

---

## 1. Official Event Facts & Hiring Stakes (`BGSW.pdf`)
- **Organizer:** Bosch Global Software Technologies (BGSW) — *University Hiring Program 2027* & *Launch of BGSW AI Club Initiative*.
- **Venue:** **VIT Chennai campus** (open to eligible VIT Vellore and Chennai students).
- **Eligibility:**
  - **Batch:** 2027 Graduating B.E./B.Tech students.
  - **Branches:** Artificial Intelligence & Machine Learning (AI & ML); Artificial Intelligence & Data Science (AI & DS).
  - **Academics:** ≥70% aggregate or ≥7.0 CGPA throughout academics; **no active backlogs** at selection.
- **Compensation & Career Path:**
  - **Internship:** 6 months (**January 2027 – July 2027**) at **₹40,000/month** stipend.
  - **Full-Time Conversion (FTE):** **₹16,00,000 per annum (CTC)** in **Bengaluru or Coimbatore**, contingent on internship performance, program completion, and business requirements *(explicitly not guaranteed; student forum reports advise clarifying team placement and conversion expectations during Dec 9 HR/Q&A)*.
  - **Other Recognition:** Invite notes *"exciting rewards and recognition"*, with no specific cash prize listed.

---

## 2. Official & Preparation Timeline
| Date | Milestone | Source |
| :--- | :--- | :--- |
| **Nov 20, 2026** | Official VIT CDC hackathon & hiring invite circulated. | `BGSW.pdf` |
| **Nov 22, 2026 (10:00 AM)** | NEO PAT registration deadline (no manual registration or extension). | `BGSW.pdf` |
| **Dec 2–6, 2026** | Pre-hackathon prep: modular boilerplate, offline model/wheel cache, dataset prep, interview review. | Strategy Guide |
| **Dec 7–8, 2026** | **BGSW AI Innovation Hackathon** (in-person @ VIT Chennai): kickoff, mentor check-ins, build, final demos. | `BGSW.pdf` |
| **Dec 9, 2026** | **Physical Interviews** (in-person @ VIT Chennai): individual technical/whiteboard + HR rounds. | `BGSW.pdf` |
| **Jan – Jul 2027** | 6-month AI / Software Engineering Internship window at BGSW. | `BGSW.pdf` |

---

## 3. Mandatory Compliance & Technical Constraints

### On-Campus Selection Rules (`BGSW.pdf` Mandatory Notes)
1. **Strict Punctuality:** Latecomers **will not be allowed** to attend the selection process.
2. **Dress Code:** Formal dress is mandatory for the selection process.
3. **Physical Documents Required:** Updated printed resumes, passport-size photos, College photo ID, and all relevant academic/project certificates.
4. **Portal Readiness:** Resume and project details must be updated in the Campus Interaction Portal for company shortlisting.
5. **Tentative Clause:** Branches, eligibility, and dates remain subject to company/CDC updates.

### Engineering & Competitive Constraints (Inferred from BGSW Precedents)
- **Working Prototype Over Slides:** Past Bosch winners (BOROSA 2025, BGSW–BITES 2024, Fit.Fest 2025, KanthabAI) shipped live, end-to-end systems—never static mockups.
- **Systems & Experimental Rigor:** Judges reward comparative benchmarks (e.g., two-stage vs. single-stage CV, FP32 vs. INT8, naive RAG vs. hybrid + reranker), packet/schema verification, and standalone CLI evaluation scripts.
- **Safety & Explainability:** Industrial and automotive AI carries physical/financial risk; pair probabilistic ML/LLM outputs with **deterministic safety validators** and **XAI attributions** (SHAP, Grad-CAM, faithfulness/citation scores).
- **Offline Autonomy:** Congested campus Wi-Fi can break cloud-only demos; include local weights, cached dependencies, an air-gap simulation mode, and a 60-second fallback demo video.
- **Individual Interview Defense (Dec 9):** VIT Bosch interviewers routinely require candidates to draw system architectures and write Python/SQL/DSA on paper without IDE assistance.

---

## 4. Expected Deliverables (Official `LogPulse` Requirements + BGSW Systems Bar)
1. **Working Web/Docker Prototype (Primary Focus — Not PowerPoint):** End-to-end localhost/Docker application demonstrating historical & streaming log ingestion through anomaly detection, cross-service correlation, failure prediction, and remediation recommendations.
2. **Multi-Agent Architecture (3–5+ Distinct Agents):** Stateful 5-agent LangGraph pipeline (`ParserAgent`, `AnomalyAgent`, `CorrelationAgent`, `PredictorAgent`, `AdvisorAgent`) + mandatory deterministic safety guardrail node.
3. **Interactive Dashboard & Scenario Injector:** Displays parsed log events, service health, anomalies, correlated timelines, Root-Cause Evidence Graph, `High`/`Medium`/`Low` risk predictions with Time-to-Failure (TTF), Natural-Language AI Advisor Q&A, and live 5-scenario fault injection.
4. **Explainable Predictions & Safety Clamping:** TreeSHAP feature drivers, grounded raw log/metric citations, causal propagation path, and deterministic blast-radius/confidence clamping with confidence, impact, and recovery-time estimates.
5. **Reproducible CLI Benchmarks & Edge Telemetry (`scripts/run_eval.py`):** Comparative baseline ablations (Static Threshold vs. Uncorrelated Isolation Forest vs. Correlated Temporal GBDT; FP32 vs. INT8 ONNX), `p50`/`p95` latency, RAM footprint under `--cpus="1.0" --memory="512m"`, attributed datasets (`README.md`), and a 60s backup video.

---

## 5. Bosch Domain Landscape, Platforms & Reference Tooling

### Bosch Business Sectors & Recurring Pain Points
- **Mobility (Bosch Mobility Solutions, ETAS):** EV powertrains/batteries, ADAS (vision + radar fusion), ECUs, **Software-Defined Vehicles (SDVs)**, automotive cybersecurity, assembly-line uptime.
- **Industrial Technology (Bosch Rexroth, Bosch Connected Industry):** Hydraulic/electric drives, CNCs, smart factories, predictive maintenance, visual part inspection, *Manufacturing Co-Intelligence* (human-in-the-loop agentic AI).
- **Consumer Goods (BSH Home Appliances, Power Tools, Security Systems):** Sheet-metal/PCB surface defect inspection, smart connected appliances, battery health prediction, surveillance CV.
- **Energy & Building Tech (Thermotechnology, Building Technologies):** Adaptive HVAC control, load optimization, boiler/chiller fault detection, OTA device management, worker/fire safety monitoring.

### Bosch Platforms, Initiatives & BGSW 2025–2026 Focus Areas
*(Domain alignment context — **not** confirmed hackathon APIs)*
- **BGSW Strategic Themes:** **Agentic AI** (enterprise & edge HVAC/shopfloor copilot), **Edge AI & TinyML**, **SDV Architecture & Dev/Test Productivity**, **AI Security (`AIShield` — prompt-injection/adversarial defense)**, **Multimodal Enterprise RAG**, and **Explainable AI (XAI)** (BCAI focus).
- **Bosch Platforms & OSS:** **Bosch IoT Suite** (device mgmt/OTA), **Nexeed** (smart-factory digital twins & 60K-sensor predictive maintenance), **ctrlX AUTOMATION / ctrlX COREvirtual** (Linux-based industrial PLC/edge OS), **Bosch Sensortec** (MEMS/IMUs), and **Eclipse IoT OSS** (Ditto, hawkBit, Hono).

### Zero-Hardware SiL Tools & Public Industrial Datasets
- **SiL Emulation:** Resource-capped Docker (`--cpus="1.0" --memory="512m"`), Mosquitto/EMQX MQTT (ISA-95 Unified Namespace), Python `asyncua` (OPC UA), interactive Fault Injector UI, laptop webcam/mic, smartphone IMU streaming (Phyphox / Sensor Logger). *(Avoid heavy QEMU/Renode setup unless bare-metal firmware is explicitly required; `ctrlX COREvirtual` or Wokwi only if PLC/MCU is explicitly requested.)*
- **Reference Public Datasets:** **NASA C-MAPSS** (turbofan RUL), **CWRU Bearing** (vibration faults), **Bosch Production Line / CNC Machining** (manufacturing telemetry), **MVTec AD** (industrial surface defects), **UCI SECOM** (semiconductor yield), **LBNL HVAC** (building telemetry).
