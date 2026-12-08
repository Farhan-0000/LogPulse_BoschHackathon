# LogPulse v2 — Post-Hackathon Enhancements & Backlog (`TODO.md`)

All core v2 rebuild milestones (Phases 1R–3R, Milestone 3 Audit Fixes 1–6, and Phases 1–3 Live 5-Agent LangGraph `qwen3.5:4b` Crew + Material UI v6 Panel) are complete and verified. Non-blocking polish & post-hackathon ideas:

## Recently Completed
- [x] CrewAI-style 6-agent manifests (`backend/agents/specs.py`), `GET /api/agents`, and Tab 3 Section D Crew Inspector.
- [x] True 5-Agent + SafetyValidator LangGraph Two-Step LLM Crew (`qwen3.5:4b`, `think=false`, 10 allowlisted read-only tools, Observed Facts vs. Hypotheses, Python anti-hallucination evidence audit, cross-agent error isolation, `POST /api/cases/{case_id}/investigate`, and Tab 1 `CrewInvestigationPanel.tsx`).
- [x] Monotone-constrained LightGBM (`8/8` SHA-256 verified), strict `<= window_end` log cutoffs, and stateless read-only cooldown playback (`record_execution=False`).

## Deferred / Post-Hackathon Stretch Items
- [ ] **Rebuild Edge Docker Image:** Re-run `docker compose -f docker/docker-compose.v2.yml build` before containerized deployment so `logpulse-v2:edge` packages the latest monotone weights, `crew_runner.py`, and rebuilt `frontend/dist/`.
- [ ] **SSE / Streaming Per-Agent Crew Progress:** Stream each `AgentInvestigationStep` from `POST /api/cases/{case_id}/investigate` via Server-Sent Events (SSE) so judges see Agents #1 → #6 populate live one by one during the ~40s local `qwen3.5:4b` run.
- [ ] **Optional GPU / Quantized Ollama Acceleration:** Benchmark `qwen3.5:4b` on GPU or `qwen2.5:3b` fast-profile toggle to bring full 5-agent live LLM latency under ~10s on laptops without discrete GPUs.
- [ ] **Compressed Archive Log Uploads:** Add optional streaming extraction for `.zip` / `.tar.gz` log bundles in `POST /api/cases/upload`.
- [ ] **Pod-Level Replica Drop Feature (AIOpsArena Case-2 Fault 2):** Track per-pod replica disappearance (`currencyservice-0` when 2/3 replicas stay healthy) to improve window-level recall while keeping FPR ~6%.
- [ ] **AIOpsArena Cross-Case Deduplication Flag:** Optionally tag overlapping timestamps between `AIOpsArena/single/*` and `complex/Case-1` as `demo_only` in `splits.py` for strict cross-suite holdout isolation.
- [ ] **Frontend Dependency Upgrade:** Migrate `recharts` from `v2.15` to `v3.x` when upgrading frontend packages post-hackathon.
- [ ] **Archive Doc Cleanup:** Sync legacy v1 `docs/ARCHITECTURE.md` and `docs/PLAN.md` to mirror v2 `README.md` and `docs/AGENTIC_ARCHITECTURE.md`.
