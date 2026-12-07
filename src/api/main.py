"""Stateless FastAPI Backend for LogPulse: Predictive Incident Intelligence.

Provides deterministic window scrubbing, 1-click scenario switching, custom log upload,
live Air-Gap / INT8 ONNX toggles, Agent 5 NL Q&A, and CLI evaluation benchmark serving.
"""

from __future__ import annotations

import json
import time
import re
import uuid
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.config import ROOT_DIR, settings
from src.core.graph import LogPulseOrchestrator
from src.ingest.scenarios import LoadedScenario, materialize_all_scenarios
from src.ingest.store import LogPulseStore
from src.schemas import (
    AdvisorQueryRequest,
    AdvisorQueryResponse,
    DashboardSnapshot,
    EvaluationReport,
    ScenarioMeta,
)
from src.telemetry.tracker import TelemetryTracker
from src.api.pipeline import router as pipeline_router


class CustomLogUploadRequest(BaseModel):
    title: str = Field(default="Custom Uploaded Log Slice", max_length=120)
    raw_text: str = Field(min_length=10, max_length=5_000_000)


class RuntimeToggleRequest(BaseModel):
    air_gap_mode: bool | None = None
    use_int8_onnx: bool | None = None


class LogPulseRuntime:
    """Holds initialized scenarios, 5-agent orchestrator, and current scrubber state."""

    def __init__(self) -> None:
        self.store = LogPulseStore(settings.sqlite_path)
        self.orchestrator = LogPulseOrchestrator(settings, self.store)
        self.telemetry = TelemetryTracker()
        self.scenarios: dict[str, LoadedScenario] = materialize_all_scenarios(self.orchestrator.parser)
        self.current_scenario_id: str = "cascading_db_pool"
        self.current_step: int = 8  # Default open right on early-warning cascade onset!
        self.orchestrator.bind_scenario(self.scenarios[self.current_scenario_id])
        self._last_state = self._execute_current()

    def _execute_current(self):
        t0 = time.perf_counter()
        state = self.orchestrator.run_step(self.current_step)
        total_ms = (time.perf_counter() - t0) * 1000.0
        logs_cnt = sum(w.log_volume for w in state["step_windows"])
        self.telemetry.record_run(total_ms, logs_cnt, state["trace"])
        self._last_state = state
        return state

    def select_scenario(self, scenario_id: str, initial_step: int | None = None) -> DashboardSnapshot:
        if scenario_id not in self.scenarios:
            raise KeyError(f"Unknown scenario_id: {scenario_id}")
        self.current_scenario_id = scenario_id
        scen = self.scenarios[scenario_id]
        self.orchestrator.bind_scenario(scen)
        if initial_step is not None:
            self.current_step = max(0, min(initial_step, len(scen.windows_by_step) - 1))
        else:
            # Start at early-warning window so judges immediately see signal, with full scrub ability
            self.current_step = min(8, len(scen.windows_by_step) - 1)
        self._execute_current()
        return self.build_snapshot()

    def scrub_to(self, window_index: int) -> DashboardSnapshot:
        scen = self.scenarios[self.current_scenario_id]
        self.current_step = max(0, min(window_index, len(scen.windows_by_step) - 1))
        self._execute_current()
        return self.build_snapshot()

    def step_next(self) -> DashboardSnapshot:
        scen = self.scenarios[self.current_scenario_id]
        self.current_step = (self.current_step + 1) % len(scen.windows_by_step)
        self._execute_current()
        return self.build_snapshot()

    def ingest_uploaded_logs(self, title: str, raw_text: str) -> DashboardSnapshot:
        lines = raw_text.splitlines()
        sid = f"uploaded_{uuid.uuid4().hex[:12]}"
        events = self.orchestrator.parser.parse_lines(lines, source_prefix="UPLD")
        if not events:
            raise ValueError("No valid log lines found in uploaded payload.")
        windows_by_step, events_by_step = self.orchestrator.parser.build_windows(events, window_seconds=60)
        meta = ScenarioMeta(
            scenario_id=sid,
            title=title,
            dataset_source="Live Operator Upload",
            description=f"Uploaded {len(events)} log lines structured across {len(windows_by_step)} time windows.",
            expected_behavior="Dynamic 5-agent anomaly, correlation, and failure risk evaluation.",
            total_windows=len(windows_by_step),
            failure_window_index=None,
        )
        gt = {
            i
            for i, wins in enumerate(windows_by_step)
            if any(w.error_rate >= 0.12 or w.mem_mean_pct >= 75.0 for w in wins)
        }
        self.scenarios[sid] = LoadedScenario(
            meta=meta,
            events=events,
            windows_by_step=windows_by_step,
            events_by_step=events_by_step,
            ground_truth_anomalous_steps=gt,
        )
        snapshot = self.select_scenario(sid, initial_step=len(windows_by_step) - 1)
        # Keep an auditable, derived result for the demo/operator. Raw input remains
        # in memory only and is never written over source datasets.
        report_dir = ROOT_DIR / "data" / "processed" / "uploads"
        report_dir.mkdir(parents=True, exist_ok=True)
        safe_title = re.sub(r"[^a-zA-Z0-9_-]+", "_", title).strip("_")[:60] or "log_upload"
        report = {
            "analysis_id": sid,
            "title": title,
            "created_at": snapshot.window_timestamp.isoformat(),
            "source": "operator_upload",
            "raw_input_persisted": False,
            "parsed_events": len(events),
            "window_count": len(windows_by_step),
            "anomaly_findings": [finding.model_dump(mode="json") for step in range(len(windows_by_step))
                                  for finding in self.orchestrator.anomaly_agent.evaluate_step(windows_by_step[step])
                                  if finding.is_anomalous],
            "current_snapshot": snapshot.model_dump(mode="json"),
        }
        (report_dir / f"{safe_title}_{sid}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        return snapshot

    def build_snapshot(self) -> DashboardSnapshot:
        scen = self.scenarios[self.current_scenario_id]
        st = self._last_state
        idx = self.current_step
        wins = st["step_windows"]
        win_ts = wins[0].end_time

        # Gather recent logs from current + previous window (prioritizing WARN/ERROR/FATAL + context)
        step_evs = list(scen.events_by_step.get(idx, []))
        step_evs.sort(
            key=lambda e: (0 if e.severity in ("FATAL", "ERROR", "WARN") else 1, -e.timestamp.timestamp())
        )
        recent_logs = step_evs[:28]

        mins_to_event: float | None = None
        if scen.meta.failure_window_index is not None:
            mins_to_event = float(max(0, scen.meta.failure_window_index - idx))

        fp32_kb, int8_kb = self.orchestrator.predictor_agent.model_sizes_kb()
        telem = self.telemetry.snapshot(
            orchestrator_backend=self.orchestrator.backend_name,
            air_gap_mode=settings.air_gap_mode,
            use_int8=self.orchestrator.predictor_agent.use_int8,
            onnx_threads=self.orchestrator.predictor_agent.intra_op_threads,
            sha256_verified=self.orchestrator.predictor_agent.sha256_verified,
            fp32_size_kb=fp32_kb,
            int8_size_kb=int8_kb,
            clamps_total=self.orchestrator.safety.clamps_total,
            blocks_total=self.orchestrator.safety.blocks_total,
        )

        return DashboardSnapshot(
            scenario=scen.meta,
            scenarios_available=[s.meta for s in self.scenarios.values()],
            current_window_index=idx,
            total_windows=len(scen.windows_by_step),
            window_timestamp=win_ts,
            minutes_to_Event=mins_to_event,
            recent_logs=recent_logs,
            window_metrics=wins,
            anomalies=st["current_findings"],
            correlation=st["correlation"],
            prediction=st["prediction"],
            recommendations=st["safe_actions"],
            telemetry=telem,
        )


runtime = LogPulseRuntime()

app = FastAPI(
    title="LogPulse: Predictive Incident Intelligence API",
    version="1.0.0",
    description="5-Agent Predictive Log Intelligence with ONNX INT8 Inference, Shapley XAI & Deterministic Safety Gate.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(pipeline_router)


@app.get("/api/health")
def health_check() -> dict:
    return {
        "status": "ok",
        "orchestrator": runtime.orchestrator.backend_name,
        "air_gap_mode": settings.air_gap_mode,
        "sha256_verified": runtime.orchestrator.predictor_agent.sha256_verified,
        "scenarios_loaded": len(runtime.scenarios),
    }


@app.get("/api/state", response_model=DashboardSnapshot)
def get_state() -> DashboardSnapshot:
    return runtime.build_snapshot()


@app.post("/api/scenarios/{scenario_id}/load", response_model=DashboardSnapshot)
def load_scenario(scenario_id: str, step: int | None = None) -> DashboardSnapshot:
    try:
        return runtime.select_scenario(scenario_id, initial_step=step)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/scrub/{window_index}", response_model=DashboardSnapshot)
def scrub_timeline(window_index: int) -> DashboardSnapshot:
    return runtime.scrub_to(window_index)


@app.post("/api/step", response_model=DashboardSnapshot)
def step_forward() -> DashboardSnapshot:
    return runtime.step_next()


@app.post("/api/upload", response_model=DashboardSnapshot)
def upload_custom_logs(req: CustomLogUploadRequest) -> DashboardSnapshot:
    try:
        return runtime.ingest_uploaded_logs(req.title, req.raw_text)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/settings/toggle", response_model=DashboardSnapshot)
def toggle_runtime_settings(req: RuntimeToggleRequest) -> DashboardSnapshot:
    if req.air_gap_mode is not None:
        settings.air_gap_mode = req.air_gap_mode
        runtime.orchestrator.advisor_agent.cfg.air_gap_mode = req.air_gap_mode
    if req.use_int8_onnx is not None:
        settings.use_int8_onnx = req.use_int8_onnx
        runtime.orchestrator.predictor_agent.use_int8 = req.use_int8_onnx
    runtime._execute_current()
    return runtime.build_snapshot()


@app.post("/api/advisor/ask", response_model=AdvisorQueryResponse)
def ask_advisor(req: AdvisorQueryRequest) -> AdvisorQueryResponse:
    scen = runtime.scenarios[runtime.current_scenario_id]
    st = runtime._last_state
    return runtime.orchestrator.advisor_agent.answer_nl_query(
        question=req.question,
        scenario_title=scen.meta.title,
        step_windows=st["step_windows"],
        findings=st["current_findings"],
        correlation=st["correlation"],
        prediction=st["prediction"],
        recommendations=st["safe_actions"],
        store=runtime.store,
    )


@app.get("/api/eval", response_model=EvaluationReport)
def get_eval_report() -> EvaluationReport:
    if not settings.eval_results_path.exists():
        raise HTTPException(status_code=404, detail="No legacy benchmark report is saved. Use the saved Phase 6 evaluation report.")
    raw = json.loads(settings.eval_results_path.read_text(encoding="utf-8"))
    return EvaluationReport.model_validate(raw)


@app.post("/api/eval/run", response_model=EvaluationReport)
def trigger_eval_report() -> EvaluationReport:
    """Compatibility refresh endpoint; reads the saved report and never trains."""
    return get_eval_report()


@app.get("/api/anomaly-findings")
def get_anomaly_findings() -> dict:
    """Read the latest explicitly generated anomaly results; never train at startup."""
    path = ROOT_DIR / "data" / "processed" / "training" / "findings_latest.json"
    if not path.exists():
        return {"generated_at": None, "findings": [], "counts": {"total": 0, "high": 0, "medium": 0, "low": 0}, "message": "Run python -m training.evaluate after training to generate findings."}
    return json.loads(path.read_text(encoding="utf-8"))


# Serve production React build directly from FastAPI if ui/dist exists
_ui_dist = ROOT_DIR / "ui" / "dist"
if _ui_dist.exists():
    app.mount("/", StaticFiles(directory=str(_ui_dist), html=True), name="ui")
