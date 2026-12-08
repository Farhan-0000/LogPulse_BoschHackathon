"""Thread-safe stateless AppContext holding read-only catalogs, store, orchestrator, and runtime flags."""

from __future__ import annotations

import io
import logging
import re
import threading
import uuid
from pathlib import Path
from typing import Any

import httpx
import pandas as pd

from backend.agents.crew_runner import AgenticCrewRunner
from backend.agents.graph import LogPulseOrchestrator
from backend.agents.predictor import verify_model_checksum
from backend.config import Settings, get_settings
from backend.ingest.features import build_telemetry_windows_df, events_to_dataframe
from backend.ingest.parsers import LogParserAgent, extract_error_code, infer_severity_from_message, normalize_aiops_cmdb_id
from backend.ingest.store import LogPulseStore
from backend.schemas import CaseSummary, RuntimeConfigPatch, SystemTelemetry
from backend.telemetry.tracker import TelemetryTracker

logger = logging.getLogger(__name__)

CASE_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
MAX_UPLOAD_BYTES = 5 * 1024 * 1024  # 5 MB

SCENARIO_ORDER = [
    "scenario_db_pool_cascade",
    "scenario_memory_leak_oom",
    "scenario_hdfs_io_storm",
    "scenario_gateway_cache_latency",
    "scenario_benign_batch_burst",
]

REAL_ORDER = [
    "aiops_complex_case1",
    "aiops_complex_case2",
    "aiops_single_case1",
    "aiops_single_case2",
    "openstack_abnormal",
    "openstack_normal1",
    "openstack_normal2",
    "hdfs_v1",
    "hadoop_jobs",
    "bgl_full",
]

CASE_ID_ALIASES: dict[str, str] = {
    "cascading_db_pool": "scenario_db_pool_cascade",
    "memory_leak_oom": "scenario_memory_leak_oom",
    "hdfs_error_storm": "scenario_hdfs_io_storm",
    "gateway_latency_spike": "scenario_gateway_cache_latency",
    "benign_batch_burst": "scenario_benign_batch_burst",
    "aiopsarena_case1": "aiops_single_case1",
    "aiopsarena_case2": "aiops_single_case2",
    "aiops_case1": "aiops_single_case1",
    "aiops_case2": "aiops_single_case2",
    "hdfs_2k": "hdfs_v1",
    "bgl_2k": "bgl_full",
    "hadoop": "hadoop_jobs",
}


class APIError(Exception):
    """Consistent structured API exception serialized as `{code, message, detail}`."""

    def __init__(self, status_code: int, code: str, message: str, detail: Any = None) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.detail = detail


class AppContext:
    """Application runtime context initialized inside FastAPI lifespan (zero import side effects)."""

    def __init__(
        self,
        settings: Settings | None = None,
        db_path: Path | None = None,
        processed_dir: Path | None = None,
        models_dir: Path | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.processed_dir = processed_dir or self.settings.processed_dir
        self.models_dir = models_dir or self.settings.models_dir
        self.store = LogPulseStore(db_path or self.settings.db_path)
        self.telemetry = TelemetryTracker(self.settings)
        self.orchestrator = LogPulseOrchestrator(
            settings=self.settings,
            store=self.store,
            models_dir=self.models_dir,
            processed_dir=self.processed_dir,
            telemetry=self.telemetry,
        )
        self.crew_runner = AgenticCrewRunner(self.orchestrator)

        # Runtime-configurable flags (thread-safe; never mutate frozen Settings)
        self._lock = threading.Lock()
        self.air_gap_mode: bool = self.settings.air_gap_mode
        self.ollama_model: str = self.settings.ollama_model
        self.ollama_timeout_seconds: float = self.settings.ollama_timeout_seconds
        self.anomaly_alpha: float = self.settings.anomaly_alpha
        self.safety_confidence_clamp: float = self.settings.safety_confidence_clamp
        self.restart_cooldown_minutes: int = self.settings.restart_cooldown_minutes

        # Thread-safe in-memory registry for uploaded custom cases
        self._uploaded_cases: dict[str, CaseSummary] = {}

        # Verify SHA-256 model integrity once at startup
        self.sha256_verified: bool = self._check_model_checksums()

    def _check_model_checksums(self) -> bool:
        sums_file = self.models_dir / "sha256sums.txt"
        if not sums_file.exists():
            return False
        artifacts = sorted(self.models_dir.glob("*.joblib"))
        if not artifacts:
            return False
        return all(verify_model_checksum(p, sums_file) for p in artifacts)

    @property
    def orchestrator_mode(self) -> str:
        return "langgraph" if self.orchestrator._compiled_graph is not None else "sequential_fallback"

    def get_runtime_config(self) -> dict[str, Any]:
        with self._lock:
            return {
                "air_gap_mode": self.air_gap_mode,
                "ollama_model": self.ollama_model,
                "ollama_timeout_seconds": self.ollama_timeout_seconds,
                "anomaly_alpha": self.anomaly_alpha,
                "safety_confidence_clamp": self.safety_confidence_clamp,
                "restart_cooldown_minutes": self.restart_cooldown_minutes,
            }

    def patch_config(self, patch: RuntimeConfigPatch) -> SystemTelemetry:
        with self._lock:
            if patch.air_gap_mode is not None:
                self.air_gap_mode = bool(patch.air_gap_mode)
            if patch.ollama_model is not None and patch.ollama_model.strip():
                self.ollama_model = patch.ollama_model.strip()
            if patch.ollama_timeout_seconds is not None:
                self.ollama_timeout_seconds = float(patch.ollama_timeout_seconds)
            if patch.anomaly_alpha is not None:
                self.anomaly_alpha = float(patch.anomaly_alpha)
            if patch.safety_confidence_clamp is not None:
                self.safety_confidence_clamp = float(patch.safety_confidence_clamp)
            if patch.restart_cooldown_minutes is not None:
                self.restart_cooldown_minutes = int(patch.restart_cooldown_minutes)
        return self.get_telemetry()

    def check_ollama_fast(self) -> bool:
        cfg = self.get_runtime_config()
        if cfg["air_gap_mode"]:
            return False
        url = self.settings.ollama_base_url.rstrip("/")
        try:
            resp = httpx.get(f"{url}/api/tags", timeout=0.4)
            return resp.status_code == 200
        except Exception:
            return False

    def get_telemetry(self) -> SystemTelemetry:
        cfg = self.get_runtime_config()
        return self.telemetry.snapshot(
            cases_loaded=len(self.list_cases("all")),
            air_gap_mode=cfg["air_gap_mode"],
            ollama_model=cfg["ollama_model"],
            probe_ollama=not cfg["air_gap_mode"],
        )

    @staticmethod
    def validate_case_id(case_id: str) -> str:
        if not case_id or not CASE_ID_RE.match(case_id):
            raise APIError(
                status_code=400,
                code="INVALID_CASE_ID",
                message="Invalid case_id format.",
                detail="case_id must match ^[a-zA-Z0-9_-]{1,64}$",
            )
        return case_id

    def require_case(self, case_id: str) -> CaseSummary:
        clean_id = self.validate_case_id(case_id)
        resolved_id = CASE_ID_ALIASES.get(clean_id, clean_id)
        summary = self.store.get_case(resolved_id)
        if summary is None:
            raise APIError(
                status_code=404,
                code="CASE_NOT_FOUND",
                message=f"Case '{clean_id}' not found.",
                detail="Call GET /api/cases to inspect available case IDs.",
            )
        return summary

    def list_cases(self, kind: str = "all") -> list[CaseSummary]:
        if kind not in {"all", "real", "scenario", "upload"}:
            raise APIError(
                status_code=400,
                code="INVALID_KIND_FILTER",
                message=f"Unsupported kind '{kind}'.",
                detail="Use one of: all, real, scenario, upload.",
            )

        all_cases = self.store.list_cases()
        with self._lock:
            by_id = {c.case_id: c for c in all_cases}
            for cid, summary in self._uploaded_cases.items():
                by_id.setdefault(cid, summary)

        scenarios: list[CaseSummary] = []
        reals: list[CaseSummary] = []
        uploads: list[CaseSummary] = []

        for c in by_id.values():
            if c.kind == "scenario":
                scenarios.append(c)
            elif c.kind == "real":
                reals.append(c)
            else:
                uploads.append(c)

        sc_rank = {cid: i for i, cid in enumerate(SCENARIO_ORDER)}
        real_rank = {cid: i for i, cid in enumerate(REAL_ORDER)}
        scenarios.sort(key=lambda c: (sc_rank.get(c.case_id, 999), c.case_id))
        reals.sort(key=lambda c: (real_rank.get(c.case_id, 999), c.case_id))
        uploads.sort(key=lambda c: c.case_id, reverse=True)

        if kind == "scenario":
            return scenarios
        if kind == "real":
            return reals
        if kind == "upload":
            return uploads
        return [*scenarios, *reals, *uploads]

    def ingest_upload(self, title: str, raw_text: str, filename: str = "upload.log") -> CaseSummary:
        """Parse uploaded text/CSV logs via Agent 1, persist to SQLite under `upload_<hex>`, and return summary."""
        raw_bytes = raw_text.encode("utf-8", errors="replace")
        if len(raw_bytes) == 0 or not raw_text.strip():
            raise APIError(
                status_code=400,
                code="EMPTY_UPLOAD",
                message="Uploaded log payload is empty.",
            )
        if len(raw_bytes) > MAX_UPLOAD_BYTES:
            raise APIError(
                status_code=413,
                code="UPLOAD_TOO_LARGE",
                message=f"Upload exceeds maximum allowed size of {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.",
            )

        case_id = f"upload_{uuid.uuid4().hex[:10]}"
        parser = LogParserAgent()
        ext = Path(filename).suffix.lower()

        logs_df: pd.DataFrame
        if ext == ".csv":
            try:
                csv_df = pd.read_csv(io.StringIO(raw_text))
                if {"message", "cmdb_id"}.issubset(csv_df.columns) or {"message", "service"}.issubset(csv_df.columns):
                    svc_col = "cmdb_id" if "cmdb_id" in csv_df.columns else "service"
                    ts_col = "timestamp" if "timestamp" in csv_df.columns else ("date" if "date" in csv_df.columns else None)
                    if ts_col is not None:
                        if pd.api.types.is_numeric_dtype(csv_df[ts_col]):
                            ts_s = pd.to_datetime(csv_df[ts_col], unit="s", utc=True, errors="coerce")
                        else:
                            ts_s = pd.to_datetime(csv_df[ts_col], utc=True, errors="coerce")
                    else:
                        ts_s = pd.date_range("2026-12-07T10:00:00Z", periods=len(csv_df), freq="5s", tz="UTC")
                    rows = []
                    for i, r in enumerate(csv_df.itertuples(index=False)):
                        msg = str(getattr(r, "message", ""))
                        svc, comp = normalize_aiops_cmdb_id(str(getattr(r, svc_col, "uploaded-service")))
                        tid, ttext = parser.template_miner.mine(msg)
                        ts_val = ts_s.iloc[i] if pd.notna(ts_s.iloc[i]) else pd.Timestamp("2026-12-07T10:00:00Z")
                        rows.append(
                            {
                                "log_id": f"{case_id}-L{i:06d}",
                                "case_id": case_id,
                                "timestamp": ts_val,
                                "service": svc,
                                "component": comp,
                                "severity": infer_severity_from_message(msg),
                                "error_code": extract_error_code(msg),
                                "template_id": tid,
                                "template_text": ttext,
                                "raw_message": msg,
                                "trace_id": None,
                                "entity_id": None,
                                "latency_ms": float("nan"),
                                "cpu_pct": float("nan"),
                                "mem_pct": float("nan"),
                            }
                        )
                    logs_df = pd.DataFrame(rows)
                else:
                    events = parser.parse_lines(raw_text.splitlines(), case_id=case_id)
                    logs_df = events_to_dataframe(events)
            except Exception:
                events = parser.parse_lines(raw_text.splitlines(), case_id=case_id)
                logs_df = events_to_dataframe(events)
        else:
            fmt_hint = "jsonl" if ext == ".jsonl" else None
            events = parser.parse_lines(raw_text.splitlines(), case_id=case_id, format_hint=fmt_hint)
            logs_df = events_to_dataframe(events)

        if logs_df.empty:
            raise APIError(
                status_code=400,
                code="UNPARSEABLE_UPLOAD",
                message="No log events could be parsed from uploaded content.",
            )

        windows_df = build_telemetry_windows_df(logs_df)
        services = sorted(windows_df["service"].unique().tolist()) if not windows_df.empty else []
        total_windows = int(windows_df["window_index"].nunique()) if not windows_df.empty else 0

        summary = CaseSummary(
            case_id=case_id,
            title=title.strip() or f"Uploaded Log ({filename})",
            kind="upload",
            dataset_source=f"upload:{filename}",
            description=f"User-uploaded log file '{filename}' ({len(logs_df)} parsed events across {len(services)} service(s)).",
            total_windows=total_windows,
            services=services,
            failure_window_index=None,
        )

        self.store.replace_case_data(summary, logs_df, windows_df, edges_df=None)
        self.orchestrator.invalidate_case(case_id)
        with self._lock:
            self._uploaded_cases[case_id] = summary
        return summary
