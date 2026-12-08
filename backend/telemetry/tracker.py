"""Runtime telemetry tracker: rolling p50/p95 latency, cross-platform RSS memory, and safety counters."""

from __future__ import annotations

import ctypes
import os
import threading
import time
from collections import defaultdict, deque
from typing import Any

import httpx
import numpy as np

from backend.config import Settings, get_settings
from backend.schemas import AgentTraceStep, SystemTelemetry


def get_process_rss_mb() -> float:
    """Measure current process resident set size (RSS) in MB cleanly across Windows and POSIX."""
    if os.name == "nt":
        try:
            from ctypes import wintypes

            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            get_current_process = ctypes.windll.kernel32.GetCurrentProcess
            get_current_process.restype = wintypes.HANDLE

            get_mem_info = ctypes.windll.psapi.GetProcessMemoryInfo
            get_mem_info.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESS_MEMORY_COUNTERS), wintypes.DWORD]
            get_mem_info.restype = wintypes.BOOL

            counters = PROCESS_MEMORY_COUNTERS()
            counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
            handle = get_current_process()
            if get_mem_info(handle, ctypes.byref(counters), counters.cb):
                return round(counters.WorkingSetSize / (1024.0 * 1024.0), 2)
        except Exception:
            return 0.0
    else:
        try:
            import resource

            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            # macOS returns bytes; Linux returns kilobytes
            divisor = (1024.0 * 1024.0) if os.uname().sysname == "Darwin" else 1024.0
            return round(rss / divisor, 2)
        except Exception:
            return 0.0
    return 0.0


class TelemetryTracker:
    """Thread-safe runtime telemetry collector for LogPulse API and pipeline instrumentation."""

    def __init__(self, settings: Settings | None = None, window_size: int = 200) -> None:
        self.settings = settings or get_settings()
        self._lock = threading.Lock()
        self._total_latencies: deque[float] = deque(maxlen=window_size)
        self._agent_latencies: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=window_size))
        self._recent_trace: list[AgentTraceStep] = []
        self._safety_clamps_total: int = 0
        self._safety_blocks_total: int = 0
        self._ollama_cache: tuple[float, bool] = (0.0, False)

    def record_pipeline_run(
        self,
        total_latency_ms: float,
        agent_trace: list[AgentTraceStep],
        clamped_count: int = 0,
        blocked_count: int = 0,
    ) -> None:
        with self._lock:
            self._total_latencies.append(float(total_latency_ms))
            for step in agent_trace:
                if step.status != "skipped":
                    self._agent_latencies[step.agent_name].append(float(step.latency_ms))
            self._recent_trace = list(agent_trace)
            self._safety_clamps_total += int(clamped_count)
            self._safety_blocks_total += int(blocked_count)

    def get_recent_trace(self) -> list[AgentTraceStep]:
        with self._lock:
            return list(self._recent_trace)

    def check_ollama_available(
        self,
        air_gap_mode: bool | None = None,
        base_url: str | None = None,
        cache_ttl_sec: float = 15.0,
    ) -> bool:
        use_air_gap = self.settings.air_gap_mode if air_gap_mode is None else air_gap_mode
        if use_air_gap:
            return False

        now = time.monotonic()
        with self._lock:
            last_t, last_ok = self._ollama_cache
            if now - last_t < cache_ttl_sec:
                return last_ok

        url = (base_url or self.settings.ollama_base_url).rstrip("/")
        ok = False
        try:
            resp = httpx.get(f"{url}/api/tags", timeout=0.5)
            ok = resp.status_code == 200
        except Exception:
            ok = False

        with self._lock:
            self._ollama_cache = (now, ok)
        return ok

    def snapshot(
        self,
        cases_loaded: int = 0,
        air_gap_mode: bool | None = None,
        ollama_model: str | None = None,
        probe_ollama: bool = True,
    ) -> SystemTelemetry:
        use_air_gap = self.settings.air_gap_mode if air_gap_mode is None else air_gap_mode
        model_name = ollama_model or self.settings.ollama_model
        ollama_ok = (
            self.check_ollama_available(air_gap_mode=use_air_gap)
            if (probe_ollama and not use_air_gap)
            else False
        )

        with self._lock:
            lats = list(self._total_latencies)
            p50 = round(float(np.percentile(lats, 50)), 2) if lats else 0.0
            p95 = round(float(np.percentile(lats, 95)), 2) if lats else 0.0
            agent_avgs = {
                name: round(float(np.mean(list(buf))), 2)
                for name, buf in self._agent_latencies.items()
                if buf
            }
            clamps = self._safety_clamps_total
            blocks = self._safety_blocks_total

        return SystemTelemetry(
            p50_latency_ms=p50,
            p95_latency_ms=p95,
            process_rss_mb=get_process_rss_mb(),
            air_gap_mode=use_air_gap,
            ollama_available=ollama_ok,
            ollama_model=model_name,
            safety_clamps_total=clamps,
            safety_blocks_total=blocks,
            cases_loaded=cases_loaded,
            agent_latencies_ms=agent_avgs,
        )
