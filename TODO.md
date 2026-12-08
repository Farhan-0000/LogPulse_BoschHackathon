# LogPulse v2 — Consolidated Deferred Enhancements (`TODO.md`)

Non-blocking polish items deferred after Phase 6 completion:
- [ ] Add optional streaming upload support for compressed multi-file archives (`.zip` / `.tar.gz`) in `POST /api/cases/upload`.
- [ ] Add pod-level (27-pod) replica drop feature for AIOpsArena Case-2 Fault 2 (`currencyservice-0` single-replica pod failure where 2/3 replicas stay alive) to raise window recall while keeping FPR ~6%.
- [ ] Rebuild `logpulse-v2:edge` Docker image (`docker compose -f docker/docker-compose.v2.yml build`) if deploying containerized version with the post-audit refreshed weights/DB.
- [ ] Migrate `recharts` from `v2.15` to `v3.x` when upgrading frontend dependencies post-hackathon.
- [ ] Sync legacy v1 `docs/ARCHITECTURE.md` and `docs/PLAN.md` to mirror v2 `README.md` if archive documentation cleanup is desired.
- [ ] Deduplicate overlapping AIOpsArena `single/{Case-1,Case-2}` fault timestamps against `complex/Case-1` in `splits.py` (mark `single/*` as `demo_only` if desired for strict zero-overlap AIOpsArena cross-case evaluation).
