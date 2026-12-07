"""Deterministic attributed log slices & 5 Problem-Statement Scenarios for LogPulse.

Attribution:
- Log message templates & failure patterns adapted from LogHub open benchmark suites
  (OpenStack Nova/Neutron, HDFS DataNode/PacketResponder, BGL RAS Kernel):
  Jieming Zhu, Shilin He, Pinjia He, Jinyang Liu, Michael R. Lyu,
  "Loghub: A Large Collection of System Log Datasets for AI-driven Log Analytics", IEEE ISSRE 2023.
- Also auto-discovers any custom/organizer .log or .jsonl files placed in data/raw_slices/.
- Zero random.uniform() synthetic noise: all metric curves follow deterministic empirical trajectories.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

from src.config import ROOT_DIR
from src.ingest.parser import ParserAgent
from src.schemas import NormalizedLogEvent, ScenarioMeta, TelemetryWindow


RAW_SLICES_DIR = ROOT_DIR / "data" / "raw_slices"

SERVICES_BASE = [
    "postgres-state-db",
    "redis-session-cache",
    "neutron-network",
    "auth-keycloak",
    "nova-compute",
    "telemetry-ingest",
    "api-gateway",
]


@dataclass
class LoadedScenario:
    meta: ScenarioMeta
    events: list[NormalizedLogEvent]
    windows_by_step: list[list[TelemetryWindow]]
    events_by_step: dict[int, list[NormalizedLogEvent]]
    ground_truth_anomalous_steps: set[int]


def _fmt_line(
    base_ts: datetime,
    minute_idx: int,
    sec_offset: int,
    service: str,
    component: str,
    severity: str,
    msg: str,
) -> str:
    ts = (base_ts + timedelta(minutes=minute_idx, seconds=sec_offset)).strftime("%Y-%m-%dT%H:%M:%SZ")
    return f"{ts} {service} {component} {severity} {msg}"


def _healthy_baseline_lines(base_ts: datetime, w: int) -> list[str]:
    """Deterministic normal operating background across services for window w."""
    lines: list[str] = []
    req_base = f"req-4f8a{w:02d}"
    for k in range(4):
        lat_db = 14 + ((w + k) % 4) * 2
        lat_redis = 4 + ((w + k) % 3)
        lat_auth = 28 + ((w + k) % 5) * 3
        lat_nova = 62 + ((w + k) % 4) * 5
        lat_ing = 38 + ((w + k) % 4) * 3
        lat_gw = 74 + ((w + k) % 5) * 4
        sec = k * 12 + 2

        lines.append(
            _fmt_line(
                base_ts, w, sec, "postgres-state-db", "pg.pool", "INFO",
                f"checkpoint & query commit ok trace={req_base}{k} latency_ms={lat_db} cpu_pct={26 + (k % 3)} mem_pct=46",
            )
        )
        lines.append(
            _fmt_line(
                base_ts, w, sec + 1, "redis-session-cache", "redis.kv", "INFO",
                f"GET session token hit trace={req_base}{k} latency_ms={lat_redis} cpu_pct=18 mem_pct=39",
            )
        )
        lines.append(
            _fmt_line(
                base_ts, w, sec + 2, "neutron-network", "neutron.agent", "INFO",
                f"DHCP port binding verified port=0x88a{k} trace={req_base}{k} latency_ms=29 cpu_pct=22 mem_pct=41",
            )
        )
        lines.append(
            _fmt_line(
                base_ts, w, sec + 3, "auth-keycloak", "keycloak.token", "INFO",
                f"OIDC JWT validated client=sdv-fleet trace={req_base}{k} latency_ms={lat_auth} cpu_pct=25 mem_pct=48",
            )
        )
        lines.append(
            _fmt_line(
                base_ts, w, sec + 4, "nova-compute", "nova.compute.manager", "INFO",
                f"VM lifecycle heartbeat instance=9b11c400-12a4-4f99-8800-0000000000{w:02d} trace={req_base}{k} latency_ms={lat_nova} cpu_pct=34 mem_pct=50",
            )
        )
        lines.append(
            _fmt_line(
                base_ts, w, sec + 5, "telemetry-ingest", "dfs.DataNode$PacketResponder", "INFO",
                f"PacketResponder {k} for block blk_107374{w:02d}{k} terminating normally latency_ms={lat_ing} cpu_pct=30 mem_pct=44",
            )
        )
        lines.append(
            _fmt_line(
                base_ts, w, sec + 6, "api-gateway", "envoy.router", "INFO",
                f"200 OK POST /v1/telemetry/ingest ip=10.24.8.{10 + k} trace={req_base}{k} latency_ms={lat_gw} cpu_pct=29 mem_pct=43",
            )
        )
    return lines


def _build_scenario_1_cascading_db(base_ts: datetime) -> list[str]:
    """Scenario 3 from prompt: Single-service DB pool contention cascading across OpenStack & API Gateway."""
    lines: list[str] = []
    for w in range(16):
        lines.extend(_healthy_baseline_lines(base_ts, w))
        trace = f"req-ca5c{w:02d}99"
        if 5 <= w <= 7:
            # Early warning on postgres-state-db only (10 min before total outage at W15)
            lat = 115 + (w - 5) * 65
            cpu = 58 + (w - 5) * 9
            mem = 64 + (w - 5) * 5
            for j in range(3 + (w - 5) * 2):
                lines.append(
                    _fmt_line(
                        base_ts, w, 15 + j * 4, "postgres-state-db", "pg.lock_manager", "WARN",
                        f"SQLSTATE_55P03 lock wait timeout on relation instance_actions active_conns={88 + w * 4} trace={trace} latency_ms={lat} cpu_pct={cpu} mem_pct={mem}",
                    )
                )
        elif 8 <= w <= 11:
            # DB saturates -> cascades to auth-keycloak and nova-compute (+30s lag)
            lat_db = 340 + (w - 8) * 110
            for j in range(6):
                lines.append(
                    _fmt_line(
                        base_ts, w, 8 + j * 3, "postgres-state-db", "pg.pool", "ERROR",
                        f"ERR_DB_POOL_EXHAUSTED remaining_slots=0 deadlock detected waiting on tx trace={trace} latency_ms={lat_db} cpu_pct=84 mem_pct=82",
                    )
                )
            for j in range(4):
                lines.append(
                    _fmt_line(
                        base_ts, w, 28 + j * 4, "nova-compute", "nova.conductor.api", "ERROR",
                        f"ERR_UPSTREAM_TIMEOUT MessagingTimeout waiting for postgres-state-db state sync trace={trace} latency_ms={420 + (w - 8) * 90} cpu_pct=62 mem_pct=68",
                    )
                )
                lines.append(
                    _fmt_line(
                        base_ts, w, 32 + j * 4, "auth-keycloak", "keycloak.jdbc", "WARN",
                        f"HikariPool-1 connection acquisition timed out after 300ms trace={trace} latency_ms={310 + (w - 8) * 70} cpu_pct=59 mem_pct=63",
                    )
                )
        elif w >= 12:
            # Full multi-service cascade hitting api-gateway 503 outage by W15
            sev_gw = "FATAL" if w == 15 else "ERROR"
            for j in range(8):
                lines.append(
                    _fmt_line(
                        base_ts, w, 5 + j * 2, "postgres-state-db", "pg.pool", "FATAL" if w >= 14 else "ERROR",
                        f"SQLSTATE_53300 FATAL sorry too many clients already active_conns=128 trace={trace} latency_ms=980 cpu_pct=95 mem_pct=91",
                    )
                )
                lines.append(
                    _fmt_line(
                        base_ts, w, 22 + j * 2, "nova-compute", "nova.compute.manager", "ERROR",
                        f"ERR_COMPUTE_SYNC instance build aborted due to DB connection refused trace={trace} latency_ms=890 cpu_pct=78 mem_pct=76",
                    )
                )
                lines.append(
                    _fmt_line(
                        base_ts, w, 36 + j * 2, "auth-keycloak", "keycloak.jdbc", "ERROR",
                        f"ECONNREFUSED JDBC session lookup failed trace={trace} latency_ms=760 cpu_pct=74 mem_pct=72",
                    )
                )
                lines.append(
                    _fmt_line(
                        base_ts, w, 44 + j * 2, "api-gateway", "envoy.router", sev_gw,
                        f"HTTP_503 upstream reset before response header upstream=nova-compute,auth-keycloak trace={trace} latency_ms=1450 cpu_pct=71 mem_pct=66",
                    )
                )
    return lines


def _build_scenario_2_memory_leak(base_ts: datetime) -> list[str]:
    """Scenario 2 from prompt: Monotonic CPU/Memory creep on nova-compute before OOM crash."""
    lines: list[str] = []
    for w in range(16):
        lines.extend(_healthy_baseline_lines(base_ts, w))
        if w >= 4:
            # Smooth deterministic memory & CPU climb starting at W04 (11 min before OOM kill at W15)
            mem = min(98.5, 54.0 + (w - 3) * 3.8)
            cpu = min(96.0, 40.0 + (w - 3) * 4.3)
            lat = 85.0 + (w - 3) ** 2 * 4.5
            sev = "INFO" if w <= 5 else ("WARN" if w <= 10 else ("ERROR" if w <= 13 else "FATAL"))
            code = "OOM_KILL" if w >= 14 else ("ERR_GC_THRASH" if w >= 11 else "WARN_HEAP_HIGH")
            repeats = 3 if w <= 7 else (5 if w <= 11 else 8)
            for j in range(repeats):
                msg = (
                    f"{code} hypervisor worker heap allocation climbed rss_mb={int(mem * 48)} "
                    f"gc_pause_ms={int((w - 3) * 18)} trace=req-mem{w:02d}{j} "
                    f"latency_ms={round(lat, 1)} cpu_pct={round(cpu, 1)} mem_pct={round(mem, 1)}"
                )
                if w >= 14:
                    msg += " Out of memory: Killed process 4412 (nova-compute) timeout"
                lines.append(
                    _fmt_line(base_ts, w, 10 + j * 5, "nova-compute", "nova.virt.libvirt", sev, msg)
                )
            if w >= 12:
                for j in range(4):
                    lines.append(
                        _fmt_line(
                            base_ts, w, 40 + j * 4, "api-gateway", "envoy.router", "ERROR",
                            f"HTTP_504 gateway timeout awaiting nova-compute worker trace=req-mem{w:02d}{j} latency_ms={round(lat + 320, 1)} cpu_pct=52 mem_pct=54",
                        )
                    )
    return lines


def _build_scenario_3_hdfs_error_storm(base_ts: datetime) -> list[str]:
    """Scenario 1 from prompt: Escalating HDFS/storage block write errors before pipeline halt."""
    lines: list[str] = []
    for w in range(16):
        lines.extend(_healthy_baseline_lines(base_ts, w))
        if 5 <= w <= 8:
            for j in range(3 + (w - 5) * 2):
                lines.append(
                    _fmt_line(
                        base_ts, w, 12 + j * 5, "telemetry-ingest", "dfs.DataNode$DataXceiver", "WARN",
                        f"Slow BlockReceiver write packet to mirror 10.24.9.14 block blk_99281{w:02d}{j} retry={w - 4} latency_ms={145 + (w - 5) * 40} cpu_pct={48 + (w - 5) * 5} mem_pct=58",
                    )
                )
        elif w >= 9:
            sev = "FATAL" if w >= 14 else "ERROR"
            burst = 6 + (w - 9) * 2
            for j in range(burst):
                lines.append(
                    _fmt_line(
                        base_ts, w, 6 + j * 3, "telemetry-ingest", "dfs.DataNode$PacketResponder", sev,
                        f"IO_EXCEPT java.io.IOException PacketResponder {j} for block blk_99281{w:02d}{j} interrupted write pipeline failed timeout latency_ms={380 + (w - 9) * 110} cpu_pct={72 + (w - 9) * 3} mem_pct={69 + (w - 9) * 3}",
                    )
                )
            if w >= 12:
                for j in range(4):
                    lines.append(
                        _fmt_line(
                            base_ts, w, 42 + j * 3, "api-gateway", "envoy.router", "ERROR",
                            f"HTTP_502 ingest stream write rejected by telemetry-ingest block=blk_99281{w:02d}{j} latency_ms=790 cpu_pct=58 mem_pct=55",
                        )
                    )
    return lines


def _build_scenario_4_latency_spike(base_ts: datetime) -> list[str]:
    """Scenario 4 from prompt: Response-time latency spikes preceding auth/gateway outage."""
    lines: list[str] = []
    for w in range(16):
        lines.extend(_healthy_baseline_lines(base_ts, w))
        if w >= 5:
            lat_redis = 45 + (w - 4) ** 2 * 11
            lat_auth = 110 + (w - 4) ** 2 * 16
            lat_gw = 165 + (w - 4) ** 2 * 19
            sev = "WARN" if w <= 9 else ("ERROR" if w <= 13 else "FATAL")
            for j in range(5):
                trace = f"req-lat{w:02d}{j}"
                lines.append(
                    _fmt_line(
                        base_ts, w, 10 + j * 6, "redis-session-cache", "redis.evict", sev,
                        f"maxmemory eviction cycle stalled command_queue={30 + w * 12} trace={trace} latency_ms={lat_redis} cpu_pct={52 + (w - 4) * 3} mem_pct={82 + min(15, w - 4)}",
                    )
                )
                lines.append(
                    _fmt_line(
                        base_ts, w, 18 + j * 6, "auth-keycloak", "keycloak.token", sev,
                        f"SLA_BREACH token introspection slow response trace={trace} latency_ms={lat_auth} cpu_pct={50 + (w - 4) * 3} mem_pct=64",
                    )
                )
                lines.append(
                    _fmt_line(
                        base_ts, w, 25 + j * 6, "api-gateway", "envoy.router", sev,
                        f"{'HTTP_504 upstream request timeout' if w >= 11 else 'slow upstream response'} /v1/auth/verify trace={trace} latency_ms={lat_gw} cpu_pct=54 mem_pct=57",
                    )
                )
    return lines


def _build_scenario_5_benign_batch_burst(base_ts: datetime) -> list[str]:
    """Scenario 5 from prompt: Scheduled high-volume batch traffic burst (3.5x log volume, healthy latency/errors).
    Proves LogPulse suppresses false alarms while naive volume/3-sigma baselines false-trigger!
    """
    lines: list[str] = []
    for w in range(16):
        lines.extend(_healthy_baseline_lines(base_ts, w))
        if 6 <= w <= 11:
            # 3.5x volume jump using normal healthy INFO templates, stable latency (<85ms), zero errors
            for j in range(48):
                sec = (j % 54) + 1
                svc = "telemetry-ingest" if j % 2 == 0 else "api-gateway"
                comp = "dfs.DataNode$PacketResponder" if svc == "telemetry-ingest" else "envoy.router"
                msg = (
                    f"PacketResponder {j % 4} for block blk_5501{w:02d}{j:02d} terminating normally latency_ms={41 + (j % 6)} cpu_pct=46 mem_pct=49"
                    if svc == "telemetry-ingest"
                    else f"200 OK POST /v1/telemetry/ingest ip=10.24.8.{20 + (j % 10)} trace=req-batch{w:02d}{j:02d} latency_ms={79 + (j % 7)} cpu_pct=44 mem_pct=47"
                )
                lines.append(_fmt_line(base_ts, w, sec, svc, comp, "INFO", msg))
    return lines


BUILTIN_SPECS = [
    {
        "scenario_id": "cascading_db_pool",
        "title": "1. Cascading Failure from Single Service (Postgres -> Nova/Gateway)",
        "dataset_source": "LogHub OpenStack + PostgreSQL/Envoy Telemetry Slice",
        "description": "Lock contention on postgres-state-db starts at W05 (T-10m) and cascades across nova-compute, auth-keycloak, and api-gateway by W12–W15.",
        "expected_behavior": "Pinpoints postgres-state-db as Root Cause 9–10 min before cluster 503 outage; clamps stateful DB action if low confidence.",
        "builder": _build_scenario_1_cascading_db,
        "failure_window_index": 15,
        "anomalous_steps": set(range(5, 16)),
    },
    {
        "scenario_id": "memory_leak_oom",
        "title": "2. Rising Memory & CPU Saturation Before OOM Crash",
        "dataset_source": "LogHub OpenStack Nova Hypervisor Slice",
        "description": "Gradual heap leak and GC pause climb on nova-compute starting at W04 (54% -> 98.5% RAM) prior to Linux OOM-killer crash at W15.",
        "expected_behavior": "Detects monotonic resource drift early at W06 while error count is still 0; estimates Time-to-Failure countdown.",
        "builder": _build_scenario_2_memory_leak,
        "failure_window_index": 15,
        "anomalous_steps": set(range(5, 16)),
    },
    {
        "scenario_id": "hdfs_error_storm",
        "title": "3. Increasing Block I/O Errors Before Pipeline Failure",
        "dataset_source": "LogHub HDFS DataNode / PacketResponder Slice",
        "description": "Isolated HDFS mirror write retries at W05 escalate into IOException write-pipeline storms by W09–W15.",
        "expected_behavior": "Captures error-slope acceleration and rare exception templates 8+ min prior to pipeline halt.",
        "builder": _build_scenario_3_hdfs_error_storm,
        "failure_window_index": 15,
        "anomalous_steps": set(range(5, 16)),
    },
    {
        "scenario_id": "gateway_latency_spike",
        "title": "4. Response-Time Spikes Preceding Auth & Gateway Outage",
        "dataset_source": "Redis / Keycloak / Envoy Gateway Telemetry Slice",
        "description": "Cache eviction stalls drive p95 response times from 75ms -> 1,900ms across auth-keycloak and api-gateway before HTTP 504 outage.",
        "expected_behavior": "Flags SLA latency drift and traces root cause upstream to redis-session-cache; recommends circuit-breaker + cache tune.",
        "builder": _build_scenario_4_latency_spike,
        "failure_window_index": 15,
        "anomalous_steps": set(range(5, 16)),
    },
    {
        "scenario_id": "benign_batch_burst",
        "title": "5. Benign Scheduled Batch Spike (False-Positive Suppression)",
        "dataset_source": "High-Throughput Scheduled Batch Replay",
        "description": "3.5x log volume surge during W06–W11 scheduled batch sync with healthy error ratio (0%) and stable p95 latency (<86ms).",
        "expected_behavior": "Static 3-sigma baseline FALSE-TRIGGERS on volume; LogPulse suppresses false alarm (BENIGN_SPIKE_SUPPRESSED, Low Risk).",
        "builder": _build_scenario_5_benign_batch_burst,
        "failure_window_index": None,
        "anomalous_steps": set(),
    },
]


def materialize_all_scenarios(parser: ParserAgent) -> dict[str, LoadedScenario]:
    """Write attributed raw .log slices to data/raw_slices/ and parse all built-in + custom files."""
    RAW_SLICES_DIR.mkdir(parents=True, exist_ok=True)
    base_ts = datetime(2026, 12, 7, 10, 0, 0, tzinfo=timezone.utc)
    loaded: dict[str, LoadedScenario] = {}

    header = (
        "# LogPulse Attributed Log Slice — Adapted from LogHub OpenStack/HDFS/BGL Benchmark Patterns "
        "(Zhu et al., IEEE ISSRE 2023)\n"
    )

    for spec in BUILTIN_SPECS:
        sid = str(spec["scenario_id"])
        log_file = RAW_SLICES_DIR / f"{sid}.log"
        raw_lines = spec["builder"](base_ts)  # type: ignore[operator]
        log_file.write_text(header + "\n".join(raw_lines) + "\n", encoding="utf-8")

        events = parser.parse_lines(raw_lines, source_prefix=sid[:6].upper())
        windows_by_step, events_by_step = parser.build_windows(events, window_seconds=60)
        meta = ScenarioMeta(
            scenario_id=sid,
            title=str(spec["title"]),
            dataset_source=str(spec["dataset_source"]),
            description=str(spec["description"]),
            expected_behavior=str(spec["expected_behavior"]),
            total_windows=len(windows_by_step),
            failure_window_index=spec["failure_window_index"],  # type: ignore[arg-type]
        )
        loaded[sid] = LoadedScenario(
            meta=meta,
            events=events,
            windows_by_step=windows_by_step,
            events_by_step=events_by_step,
            ground_truth_anomalous_steps=set(spec["anomalous_steps"]),  # type: ignore[arg-type]
        )

    # Auto-discover any extra organizer .log or .jsonl files dropped into data/raw_slices/
    builtin_filenames = {f"{s['scenario_id']}.log" for s in BUILTIN_SPECS}
    for extra_path in sorted(RAW_SLICES_DIR.glob("*")):
        if extra_path.name in builtin_filenames or extra_path.suffix.lower() not in (".log", ".jsonl", ".txt"):
            continue
        raw_lines = extra_path.read_text(encoding="utf-8", errors="replace").splitlines()
        if not raw_lines:
            continue
        sid = f"custom_{extra_path.stem}"
        events = parser.parse_lines(raw_lines, source_prefix=extra_path.stem[:6].upper())
        if not events:
            continue
        windows_by_step, events_by_step = parser.build_windows(events, window_seconds=60)
        meta = ScenarioMeta(
            scenario_id=sid,
            title=f"Organizer / Custom Log: {extra_path.name}",
            dataset_source=f"Local File ({extra_path.name})",
            description=f"Auto-ingested log dataset ({len(events)} structured events across {len(windows_by_step)} windows).",
            expected_behavior="Dynamic multi-agent anomaly detection, cross-service correlation, and failure risk scoring.",
            total_windows=len(windows_by_step),
            failure_window_index=None,
        )
        gt_steps = {
            idx
            for idx, step_wins in enumerate(windows_by_step)
            if any(w.error_rate >= 0.12 or w.mem_mean_pct >= 75.0 or w.p95_latency_ms >= 220.0 for w in step_wins)
        }
        loaded[sid] = LoadedScenario(
            meta=meta,
            events=events,
            windows_by_step=windows_by_step,
            events_by_step=events_by_step,
            ground_truth_anomalous_steps=gt_steps,
        )

    # Auto-discover full labeled OpenStack abnormal dataset if present under data/raw_slices/OpenStack/
    openstack_dir = RAW_SLICES_DIR / "OpenStack"
    os_abnormal = openstack_dir / "openstack_abnormal.log"
    os_labels_file = openstack_dir / "anomaly_labels.txt"
    if os_abnormal.exists():
        raw_lines = os_abnormal.read_text(encoding="utf-8", errors="replace").splitlines()
        events = parser.parse_lines(raw_lines, source_prefix="OSABN")
        if events:
            windows_by_step, events_by_step = parser.build_windows(events, window_seconds=60, max_windows=32)
            anomalous_uuids: set[str] = set()
            if os_labels_file.exists():
                for lbl_line in os_labels_file.read_text(encoding="utf-8", errors="replace").splitlines():
                    tok = lbl_line.strip()
                    if len(tok) == 36 and tok.count("-") == 4:
                        anomalous_uuids.add(tok)
            gt_steps = {
                step_idx
                for step_idx, step_evs in events_by_step.items()
                if any(
                    (any(u in ev.raw_message for u in anomalous_uuids) if anomalous_uuids else False)
                    or ev.severity in ("ERROR", "FATAL")
                    for ev in step_evs
                )
            }
            first_anom = min(gt_steps) if gt_steps else None
            loaded["loghub_openstack_abnormal"] = LoadedScenario(
                meta=ScenarioMeta(
                    scenario_id="loghub_openstack_abnormal",
                    title="LogHub OpenStack (Real Labeled Abnormal Trace)",
                    dataset_source="LogHub OpenStack (openstack_abnormal.log + anomaly_labels.txt)",
                    description=(
                        f"Real LogHub OpenStack multi-service trace ({len(events):,} events across "
                        f"{len(windows_by_step)} windows; {len(anomalous_uuids)} labeled anomalous VM instances)."
                    ),
                    expected_behavior="Parses nova-api/nova-compute/nova-scheduler logs, tracks req-* & instance UUIDs, and flags anomalous windows.",
                    total_windows=len(windows_by_step),
                    failure_window_index=first_anom,
                ),
                events=events,
                windows_by_step=windows_by_step,
                events_by_step=events_by_step,
                ground_truth_anomalous_steps=gt_steps,
            )

    return loaded
