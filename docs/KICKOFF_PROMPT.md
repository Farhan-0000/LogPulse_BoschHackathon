# Day-1 Kickoff Prompt (`KICKOFF_PROMPT.md`)

## How to Use (Dec 7 Morning @ VIT Chennai)
1. Copy everything inside the prompt block below into a new agent session the moment the official problem statement is announced.
2. Fill in the `<PASTE ...>` fields under `OFFICIAL KICKOFF INPUTS` (type `Not announced` for anything BGSW leaves unspecified).
3. Review the locked `docs/ARCHITECTURE.md` and `docs/PLAN.md` with the whole team before writing feature code, and take the generated mentor questions straight to the visiting BGSW experts within the first 90 minutes.

---

## Ready-to-Paste Prompt

```markdown
The BGSW AI Innovation Hackathon problem statement has just been announced.

First, read these files in full:
1. `GEMINI.md`
2. `docs/PROGRESS.md`
3. `docs/CONTEXT.md`
4. `docs/ARCHITECTURE.md`
5. `docs/PLAN.md`

### OFFICIAL KICKOFF INPUTS
- **Verbatim Problem Statement / Track Chosen:**
  <PASTE FULL PROBLEM STATEMENT & DELIVERABLES HERE>

- **Official Judging Criteria & Weights (if announced):**
  <PASTE OFFICIAL RUBRIC OR WRITE "Not announced — keep provisional weights">

- **Official Schedule & Deadlines (Day 1 & Day 2 clock times, overnight rules, submission format):**
  <PASTE CLOCK SCHEDULE & SUBMISSION FORMAT>

- **Team Roster & Role Strengths (3–5 members):**
  <LIST TEAMMATES & STRENGTHS: e.g., ML/CV, Backend/Agents, IoT/Systems, Frontend/Pitch>

- **Sponsor Tools / Allowed APIs / Provided Datasets or Hardware:**
  <PASTE ANY MANDATED TOOLS, DATASETS, CLOUD CREDITS, OR HARDWARE>

- **Initial Mentor / Organizer Clarifications (if any):**
  <PASTE NOTES OR WRITE "None yet — generate 90-min mentor calibration questions">

---

### YOUR TASK (SINGLE-PASS LOCK)
Do NOT write application code yet. Lock our engineering plan across the workspace in one pass:

1. **Update `GEMINI.md` & `docs/CONTEXT.md` (Only Where Needed):**
   - Replace provisional rubric weights, team rules, schedule, or allowed-tool assumptions with the official kickoff inputs above.
   - Remove resolved items from the Ambiguities table in `docs/CONTEXT.md`; keep anything still unconfirmed flagged clearly.

2. **Fill Every `[TBD — LOCK ON PROBLEM STATEMENT]` Section in `docs/ARCHITECTURE.md`:**
   - Select the **leanest, highest-rigor subset** of our preferred modular stack that solves the exact problem statement (≤5 paper-sketchable components so every teammate can draw and defend it on paper in the Dec 9 physical interviews).
   - Define concrete scope, quantified Bosch business metric/ROI, and explicit 48-hour non-goals.
   - Replace the placeholder Mermaid diagram with the real end-to-end component & protocol architecture.
   - Specify exact data ingestion/simulation strategy (real attributed dataset replay, multimodal document parser, AST parser, or live webcam/sensor stream—never `random.uniform()` fake noise) plus an interactive Fault / Edge-Case Injector.
   - Define concrete module paths/owners, Pydantic input/output schemas, storage choice, **deterministic safety validator rules** (clamping/blocking unsafe or ungrounded outputs), **XAI method** (SHAP, Grad-CAM, or grounded citations), and offline/air-gap fallback behavior.
   - Define our **comparative benchmark / ablation experiment** (e.g., classical/FP32/naive baseline vs. proposed quantized/hybrid/agentic pipeline) and target metrics (`p50`/`p95` latency, RAM/model footprint, task accuracy/F1/faithfulness).
   - Write crisp **ADRs 01–03** justifying model, protocol/storage, and safety/scaling trade-offs for Dec 9 interview defense.

3. **Fill Every `[TBD]` Slot & Clock Time in `docs/PLAN.md`:**
   - Bind exact Day 1 & Day 2 clock timestamps to Phases 0–3 based on the official schedule.
   - Replace all `[TBD]` checkboxes with concrete, problem-specific feature, safety, XAI, and evaluation milestones assigned to specific teammates, keeping the **Day 1 Night Vertical-Slice Gate** and **Day 2 `T-4h` Hard Feature Freeze** intact.

4. **Update `docs/PROGRESS.md`:**
   - Mark Architecture Lock as **LOCKED**, record key kickoff decisions, list any remaining blockers, and set Phase 1 vertical-slice tasks under `Next Tasks`.

5. **Output Your Kickoff Brief in Chat (Concise):**
   - **Architecture Summary:** 5 bullets max covering data source, core model/agent, deterministic safety + XAI, baseline ablation, and demo flow.
   - **90-Minute BGSW Mentor Calibration Questions:** 4 sharp domain/engineering questions to validate our assumptions with visiting Bosch mentors immediately.
   - **First 60-Minute Execution Split:** Exact first file/task each teammate starts right now to hit the vertical slice.
```
