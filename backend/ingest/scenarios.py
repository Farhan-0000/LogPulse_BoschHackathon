"""5 deterministic multi-service validation scenarios for LogPulse.

Generates realistic multi-service log trajectories in-memory (with optional Parquet export),
exercising the exact same Drain3 parser and dense feature grid builder used for real datasets.
Zero import-time side effects; never modifies raw files on disk.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import pandas as pd

from backend.ingest.features import build_entity_sessions_df, build_telemetry_windows_df, events_to_dataframe
from backend.ingest.parsers import LogParserAgent
from backend.schemas import CaseSummary

BASE_START = datetime(2026, 12, 7, 10, 0, 0, tzinfo=timezone.utc)


@dataclass(frozen=True)
class ScenarioBundle:
    """Complete parsed bundle for a deterministic validation scenario."""

    summary: CaseSummary
    logs_df: pd.DataFrame
    windows_df: pd.DataFrame
    edges_df: pd.DataFrame
    entity_sessions_df: pd.DataFrame


def _fmt_iso(ts: datetime) -> str:
    return ts.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def _make_edges(case_id: str, pairs: list[tuple[str, str, int, int, float]]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "case_id": case_id,
                "source_service": src,
                "target_service": dst,
                "call_count": calls,
                "error_count": errs,
                "mean_latency_ms": lat,
                "edge_source": "trace",
            }
            for src, dst, calls, errs, lat in pairs
        ]
    )


def _build_bundle(
    case_id: str,
    title: str,
    description: str,
    lines: list[str],
    services: list[str],
    failure_window_index: int | None,
    edges: list[tuple[str, str, int, int, float]],
    format_hint: str = "iso",
) -> ScenarioBundle:
    parser = LogParserAgent()
    events = parser.parse_lines(lines, case_id=case_id, format_hint=format_hint)
    logs_df = events_to_dataframe(events)
    min_min = pd.Timestamp(BASE_START)
    max_min = pd.Timestamp(BASE_START + timedelta(minutes=29))
    windows_df = build_telemetry_windows_df(
        logs_df,
        all_services=services,
        min_minute=min_min,
        max_minute=max_min,
    )
    sessions_df = build_entity_sessions_df(logs_df, case_start_minute=min_min)
    edges_df = _make_edges(case_id, edges)
    summary = CaseSummary(
        case_id=case_id,
        title=title,
        kind="scenario",
        dataset_source="deterministic_validation_scenario",
        description=description,
        total_windows=int(windows_df["window_index"].nunique()) if not windows_df.empty else 0,
        services=sorted(services),
        failure_window_index=failure_window_index,
    )
    return ScenarioBundle(
        summary=summary,
        logs_df=logs_df,
        windows_df=windows_df,
        edges_df=edges_df,
        entity_sessions_df=sessions_df,
    )


def build_scenario_1_db_pool_cascade() -> ScenarioBundle:
    """Scenario 1: Cascading DB connection pool failure (postgres-state-db -> nova-compute/auth -> api-gateway)."""
    rng = random.Random(101)
    services = ["postgres-state-db", "nova-compute", "auth-keycloak", "api-gateway"]
    lines: list[str] = []

    for w in range(30):
        w_start = BASE_START + timedelta(minutes=w)
        for i in range(10):
            ts = w_start + timedelta(seconds=i * 5 + 1)
            tid = f"req-db-{w:02d}-{i:02d}"

            # 1. postgres-state-db (root cause begins early at w=12, saturates by w=18, fails w=24)
            db_cpu = 28.0 + max(0, w - 11) * 3.6 + rng.uniform(-1.5, 1.5)
            db_mem = 48.0 + max(0, w - 11) * 1.4 + rng.uniform(-1.0, 1.0)
            db_lat = 14.0 + (max(0, w - 11) ** 1.6) * 4.5 + rng.uniform(-2.0, 2.0)
            if w >= 24:
                sev, msg = "ERROR", f"SQLSTATE[53300] connection pool exhausted active=120/120 deadlock detected"
                if i % 3 == 0:
                    sev = "FATAL"
            elif w >= 18 and i % 2 == 0:
                sev, msg = "ERROR", "SQLSTATE[53300] timeout acquiring connection pool slot wait_queue=48"
            elif w >= 12 and i % 3 == 0:
                sev, msg = "WARN", "idle_in_transaction lock contention rising pool_utilization=82%"
            else:
                sev, msg = "INFO", "query executed on state_sessions rows=14"
            lines.append(
                f"{_fmt_iso(ts)} [{sev}] service=postgres-state-db trace_id={tid} "
                f"latency_ms={db_lat:.1f} cpu_pct={min(db_cpu, 99.0):.1f} mem_pct={min(db_mem, 96.0):.1f} {msg}"
            )

            # 2. nova-compute (downstream impact with +2m propagation lag)
            nc_lat = 32.0 + (max(0, w - 14) ** 1.6) * 6.0 + rng.uniform(-2.0, 2.0)
            nc_cpu = 34.0 + max(0, w - 14) * 2.1 + rng.uniform(-1.2, 1.2)
            nc_mem = 52.0 + rng.uniform(-1.0, 1.0)
            if w >= 24 and i % 2 == 0:
                sev, msg = "ERROR", "TimeoutError acquiring DB connection from postgres-state-db HTTP_503"
            elif w >= 20 and i % 3 == 0:
                sev, msg = "WARN", "retry attempt failed waiting on postgres-state-db pool"
            else:
                sev, msg = "INFO", "instance heartbeat synced host=cp-node-1"
            lines.append(
                f"{_fmt_iso(ts + timedelta(milliseconds=120))} [{sev}] service=nova-compute trace_id={tid} "
                f"latency_ms={nc_lat:.1f} cpu_pct={min(nc_cpu, 95.0):.1f} mem_pct={nc_mem:.1f} {msg}"
            )

            # 3. auth-keycloak (downstream impact with +2m lag)
            ak_lat = 22.0 + (max(0, w - 15) ** 1.55) * 5.0 + rng.uniform(-1.5, 1.5)
            ak_cpu = 26.0 + max(0, w - 15) * 1.8 + rng.uniform(-1.0, 1.0)
            ak_mem = 44.0 + rng.uniform(-1.0, 1.0)
            if w >= 24 and i % 2 == 0:
                sev, msg = "ERROR", "token validation failed upstream postgres-state-db timeout HTTP_503"
            elif w >= 20 and i % 4 == 0:
                sev, msg = "WARN", "slow session lookup against postgres-state-db"
            else:
                sev, msg = "INFO", "oauth2 token issued realm=bosch-edge"
            lines.append(
                f"{_fmt_iso(ts + timedelta(milliseconds=210))} [{sev}] service=auth-keycloak trace_id={tid} "
                f"latency_ms={ak_lat:.1f} cpu_pct={min(ak_cpu, 92.0):.1f} mem_pct={ak_mem:.1f} {msg}"
            )

            # 4. api-gateway (edge ingress, +3m lag)
            gw_lat = 48.0 + (max(0, w - 16) ** 1.65) * 8.0 + rng.uniform(-3.0, 3.0)
            gw_cpu = 30.0 + max(0, w - 16) * 2.2 + rng.uniform(-1.0, 1.0)
            gw_mem = 40.0 + rng.uniform(-1.0, 1.0)
            if w >= 24 and i % 2 == 0:
                sev, msg = "ERROR", "upstream cascading 503 from nova-compute and auth-keycloak HTTP_503"
            elif w >= 21 and i % 3 == 0:
                sev, msg = "WARN", "gateway request queue depth elevated upstream slow"
            else:
                sev, msg = "INFO", "GET /api/v2/fleet/status status=200"
            lines.append(
                f"{_fmt_iso(ts + timedelta(milliseconds=350))} [{sev}] service=api-gateway trace_id={tid} "
                f"latency_ms={gw_lat:.1f} cpu_pct={min(gw_cpu, 94.0):.1f} mem_pct={gw_mem:.1f} {msg}"
            )

    return _build_bundle(
        case_id="scenario_db_pool_cascade",
        title="Scenario 1: Cascading DB Pool Failure",
        description="Lock contention and connection pool exhaustion on postgres-state-db cascading to nova-compute, auth-keycloak, and api-gateway.",
        lines=lines,
        services=services,
        failure_window_index=24,
        edges=[
            ("api-gateway", "nova-compute", 300, 35, 185.0),
            ("api-gateway", "auth-keycloak", 300, 30, 140.0),
            ("nova-compute", "postgres-state-db", 300, 62, 110.0),
            ("auth-keycloak", "postgres-state-db", 300, 48, 95.0),
        ],
    )


def build_scenario_2_memory_leak_oom() -> ScenarioBundle:
    """Scenario 2: Monotonic memory/CPU OOM leak on telemetry-ingest with crash silence."""
    rng = random.Random(202)
    services = ["telemetry-ingest", "redis-session-cache", "api-gateway"]
    lines: list[str] = []

    for w in range(30):
        w_start = BASE_START + timedelta(minutes=w)
        # Simulate pod OOM crash heartbeat silence on telemetry-ingest at w=26..27
        ingest_silent = w in (26, 27)
        for i in range(10):
            ts = w_start + timedelta(seconds=i * 5 + 2)
            tid = f"req-oom-{w:02d}-{i:02d}"

            if not ingest_silent:
                if w < 10:
                    mem = 41.0 + rng.uniform(-1.0, 1.0)
                    cpu = 26.0 + rng.uniform(-1.5, 1.5)
                    lat = 22.0 + rng.uniform(-2.0, 2.0)
                    sev, msg = "INFO", "ingested telemetry batch frames=256"
                elif w < 25:
                    step = w - 9
                    mem = min(98.5, 42.0 + step * 3.6 + rng.uniform(-0.6, 0.6))
                    cpu = min(96.0, 28.0 + step * 4.2 + rng.uniform(-1.2, 1.2))
                    lat = 24.0 + (step ** 1.7) * 4.2 + rng.uniform(-3.0, 3.0)
                    if w >= 20 and i % 2 == 0:
                        sev, msg = "WARN", f"GC pause exceeded 320ms RSS creep heap allocation pressure mem={mem:.1f}%"
                    elif w >= 15 and i % 3 == 0:
                        sev, msg = "WARN", f"heap allocation pressure growing retained_buffers={100 + step * 40}"
                    else:
                        sev, msg = "INFO", "ingested telemetry batch frames=256"
                elif w == 25:
                    mem, cpu, lat = 99.4, 98.2, 1850.0
                    sev = "FATAL" if i >= 5 else "ERROR"
                    msg = "Out of memory: Linux OOM-killer terminated worker process telemetry-ingest"
                else:
                    # Post-restart recovery attempt w=28..29
                    mem, cpu, lat = 58.0 + rng.uniform(-1.0, 1.0), 45.0, 95.0
                    sev, msg = "WARN", "worker restarted after OOM kill warming telemetry ring buffer"

                lines.append(
                    f"{_fmt_iso(ts)} [{sev}] service=telemetry-ingest trace_id={tid} "
                    f"latency_ms={lat:.1f} cpu_pct={cpu:.1f} mem_pct={mem:.1f} {msg}"
                )

            # redis-session-cache stays mostly healthy
            lines.append(
                f"{_fmt_iso(ts + timedelta(milliseconds=60))} [INFO] service=redis-session-cache trace_id={tid} "
                f"latency_ms={4.5 + rng.uniform(-0.5, 0.8):.1f} cpu_pct={18.0 + rng.uniform(-1.0, 1.0):.1f} "
                f"mem_pct={39.0 + rng.uniform(-0.5, 0.5):.1f} cache hit key=device_state"
            )

            # api-gateway experiences upstream timeouts when telemetry-ingest degrades/crashes
            gw_lat = 35.0 + (max(0, w - 18) ** 1.8) * 11.0 + rng.uniform(-2.0, 2.0)
            if w in (25, 26, 27):
                gw_sev = "ERROR" if i % 2 == 0 else "WARN"
                gw_msg = "upstream telemetry-ingest connection refused HTTP_502"
                gw_lat = 1400.0 + rng.uniform(-80.0, 120.0)
            elif w >= 21 and i % 3 == 0:
                gw_sev, gw_msg = "WARN", "slow response from telemetry-ingest retry queued"
            else:
                gw_sev, gw_msg = "INFO", "POST /api/v2/telemetry/ingest status=200"
            lines.append(
                f"{_fmt_iso(ts + timedelta(milliseconds=150))} [{gw_sev}] service=api-gateway trace_id={tid} "
                f"latency_ms={gw_lat:.1f} cpu_pct={28.0 + rng.uniform(-1.5, 1.5):.1f} "
                f"mem_pct={41.0 + rng.uniform(-0.8, 0.8):.1f} {gw_msg}"
            )

    return _build_bundle(
        case_id="scenario_memory_leak_oom",
        title="Scenario 2: Rising Memory/CPU OOM Leak",
        description="Monotonic heap/RSS leak and GC CPU thrashing on telemetry-ingest culminating in Linux OOM-killer termination and 2-minute heartbeat silence.",
        lines=lines,
        services=services,
        failure_window_index=25,
        edges=[
            ("api-gateway", "telemetry-ingest", 300, 44, 210.0),
            ("telemetry-ingest", "redis-session-cache", 280, 0, 5.2),
        ],
    )


def build_scenario_3_hdfs_io_storm() -> ScenarioBundle:
    """Scenario 3: Escalating HDFS block I/O error storm across datanode, namenode, and ingest."""
    rng = random.Random(303)
    services = ["hdfs-datanode", "hdfs-namenode", "telemetry-ingest"]
    lines: list[str] = []

    for w in range(30):
        w_start = BASE_START + timedelta(minutes=w)
        for i in range(10):
            ts = w_start + timedelta(seconds=i * 5 + 1)
            blk = f"blk_{6952295868487650000 + w * 100 + i}"
            tid = f"req-hdfs-{w:02d}-{i:02d}"

            # hdfs-datanode: escalating IOException storm
            dn_lat = 18.0 + (max(0, w - 11) ** 1.6) * 5.0 + rng.uniform(-1.5, 1.5)
            dn_cpu = 24.0 + max(0, w - 11) * 2.3 + rng.uniform(-1.0, 1.0)
            dn_mem = 46.0 + rng.uniform(-1.0, 1.0)
            if w >= 22:
                sev = "FATAL" if i % 4 == 0 else "ERROR"
                msg = f"PacketResponder IOException write pipeline failed for block {blk} disk sector read error"
            elif w >= 14 and (i % max(1, 5 - (w - 14) // 2) == 0):
                sev, msg = "ERROR", f"Exception in receiveBlock for block {blk} IOException connection reset"
            elif w >= 12 and i % 3 == 0:
                sev, msg = "WARN", f"PacketResponder slow ack for block {blk} retrying replica transfer"
            else:
                sev, msg = "INFO", f"PacketResponder 1 for block {blk} terminating"
            lines.append(
                f"{_fmt_iso(ts)} [{sev}] service=hdfs-datanode entity_id={blk} trace_id={tid} "
                f"latency_ms={dn_lat:.1f} cpu_pct={min(dn_cpu, 92.0):.1f} mem_pct={dn_mem:.1f} {msg}"
            )

            # hdfs-namenode: under-replicated warnings (+2m lag)
            nn_lat = 12.0 + max(0, w - 14) * 3.5 + rng.uniform(-1.0, 1.0)
            if w >= 23 and i % 2 == 0:
                sev, msg = "ERROR", f"BLOCK* NameSystem.addStoredBlock failed quorum lost for {blk}"
            elif w >= 16 and i % 3 == 0:
                sev, msg = "WARN", f"BLOCK* NameSystem under-replicated block {blk} scheduling re-replication"
            else:
                sev, msg = "INFO", f"BLOCK* NameSystem.addStoredBlock blockMap updated for {blk} size=67108864"
            lines.append(
                f"{_fmt_iso(ts + timedelta(milliseconds=90))} [{sev}] service=hdfs-namenode entity_id={blk} trace_id={tid} "
                f"latency_ms={nn_lat:.1f} cpu_pct={22.0 + max(0, w - 14) * 1.4:.1f} mem_pct=50.0 {msg}"
            )

            # telemetry-ingest: downstream retry pressure
            ti_lat = 30.0 + (max(0, w - 16) ** 1.5) * 6.5 + rng.uniform(-2.0, 2.0)
            if w >= 23 and i % 2 == 0:
                sev, msg = "ERROR", f"storage sink flush failed retry storm persisting {blk}"
            elif w >= 18 and i % 3 == 0:
                sev, msg = "WARN", f"hdfs write retry queued for block {blk}"
            else:
                sev, msg = "INFO", f"archived telemetry chunk to {blk}"
            lines.append(
                f"{_fmt_iso(ts + timedelta(milliseconds=180))} [{sev}] service=telemetry-ingest entity_id={blk} trace_id={tid} "
                f"latency_ms={ti_lat:.1f} cpu_pct={31.0 + max(0, w - 16) * 1.6:.1f} mem_pct=48.0 {msg}"
            )

    return _build_bundle(
        case_id="scenario_hdfs_io_storm",
        title="Scenario 3: Escalating HDFS Block I/O Error Storm",
        description="PacketResponder IOExceptions and write pipeline collapses on hdfs-datanode propagating to hdfs-namenode quorum loss and telemetry-ingest retry storms.",
        lines=lines,
        services=services,
        failure_window_index=22,
        edges=[
            ("telemetry-ingest", "hdfs-namenode", 300, 28, 65.0),
            ("telemetry-ingest", "hdfs-datanode", 300, 74, 150.0),
            ("hdfs-namenode", "hdfs-datanode", 300, 52, 85.0),
        ],
    )


def build_scenario_4_gateway_cache_latency() -> ScenarioBundle:
    """Scenario 4: Redis cache eviction latency drift cascading into auth-keycloak and api-gateway timeouts."""
    rng = random.Random(404)
    services = ["redis-session-cache", "auth-keycloak", "api-gateway"]
    lines: list[str] = []

    for w in range(30):
        w_start = BASE_START + timedelta(minutes=w)
        for i in range(10):
            ts = w_start + timedelta(seconds=i * 5 + 1)
            tid = f"req-lat-{w:02d}-{i:02d}"

            # redis-session-cache: memory pressure + tail latency spike from w=12
            r_step = max(0, w - 11)
            r_lat = 4.2 + (r_step ** 1.8) * 2.1 + rng.uniform(-0.5, 1.0)
            r_mem = min(97.0, 54.0 + r_step * 2.6 + rng.uniform(-0.6, 0.6))
            r_cpu = min(90.0, 20.0 + r_step * 3.1 + rng.uniform(-1.0, 1.0))
            if w >= 23 and i % 2 == 0:
                sev, msg = "ERROR", "maxmemory eviction storm slow command HGETALL timeout"
            elif w >= 15 and i % 3 == 0:
                sev, msg = "WARN", f"latency_drift cache eviction pressure latency={r_lat:.1f}ms"
            else:
                sev, msg = "INFO", "session cache read hit key=jwt_session"
            lines.append(
                f"{_fmt_iso(ts)} [{sev}] service=redis-session-cache trace_id={tid} "
                f"latency_ms={r_lat:.1f} cpu_pct={r_cpu:.1f} mem_pct={r_mem:.1f} {msg}"
            )

            # auth-keycloak (+1.5m lag)
            a_step = max(0, w - 13)
            a_lat = 26.0 + (a_step ** 1.85) * 3.8 + rng.uniform(-2.0, 2.0)
            if w >= 23 and i % 2 == 0:
                sev, msg = "ERROR", "auth session cache timeout upstream redis-session-cache HTTP_504"
            elif w >= 17 and i % 3 == 0:
                sev, msg = "WARN", f"SLA breach response time spike waiting on redis-session-cache"
            else:
                sev, msg = "INFO", "verified bearer token subject=operator"
            lines.append(
                f"{_fmt_iso(ts + timedelta(milliseconds=80))} [{sev}] service=auth-keycloak trace_id={tid} "
                f"latency_ms={a_lat:.1f} cpu_pct={28.0 + a_step * 1.9:.1f} mem_pct=47.0 {msg}"
            )

            # api-gateway (+2m lag)
            g_step = max(0, w - 14)
            g_lat = 42.0 + (g_step ** 1.9) * 6.2 + rng.uniform(-3.0, 3.0)
            if w >= 23 and i % 2 == 0:
                sev, msg = "ERROR", "gateway timeout upstream auth-keycloak SLA breach HTTP_504"
            elif w >= 18 and i % 3 == 0:
                sev, msg = "WARN", "upstream latency degradation p95 exceeding 180ms SLA"
            else:
                sev, msg = "INFO", "GET /api/v2/vehicles/telemetry status=200"
            lines.append(
                f"{_fmt_iso(ts + timedelta(milliseconds=160))} [{sev}] service=api-gateway trace_id={tid} "
                f"latency_ms={g_lat:.1f} cpu_pct={30.0 + g_step * 2.0:.1f} mem_pct=42.0 {msg}"
            )

    return _build_bundle(
        case_id="scenario_gateway_cache_latency",
        title="Scenario 4: Gateway & Cache Latency Spike",
        description="Cache eviction latency drift on redis-session-cache propagating through auth-keycloak into api-gateway SLA breaches and HTTP 504 timeouts.",
        lines=lines,
        services=services,
        failure_window_index=23,
        edges=[
            ("api-gateway", "auth-keycloak", 300, 40, 320.0),
            ("auth-keycloak", "redis-session-cache", 300, 42, 115.0),
        ],
    )


def build_scenario_5_benign_batch_burst() -> ScenarioBundle:
    """Scenario 5: Benign 3.5x scheduled batch traffic burst (healthy INFO volume, stable latency/errors)."""
    rng = random.Random(505)
    services = ["telemetry-ingest", "nova-compute", "api-gateway"]
    lines: list[str] = []

    for w in range(30):
        w_start = BASE_START + timedelta(minutes=w)
        in_burst = 12 <= w <= 21
        count_burst = 42 if in_burst else 12

        for i in range(count_burst):
            ts = w_start + timedelta(milliseconds=int(i * (55_000 / count_burst)))
            tid = f"req-batch-{w:02d}-{i:02d}"
            # Same healthy templates, stable latency, 0 errors, modest healthy CPU increase
            ti_cpu = (44.0 if in_burst else 31.0) + rng.uniform(-1.5, 1.5)
            ti_lat = (31.0 if in_burst else 28.0) + rng.uniform(-2.0, 2.0)
            lines.append(
                f"{_fmt_iso(ts)} [INFO] service=telemetry-ingest trace_id={tid} "
                f"latency_ms={ti_lat:.1f} cpu_pct={ti_cpu:.1f} mem_pct={48.5 + rng.uniform(-0.8, 0.8):.1f} "
                f"scheduled batch record processed partition={i % 4}"
            )

            gw_cpu = (40.0 if in_burst else 27.0) + rng.uniform(-1.2, 1.2)
            gw_lat = (36.0 if in_burst else 33.0) + rng.uniform(-2.0, 2.0)
            lines.append(
                f"{_fmt_iso(ts + timedelta(milliseconds=25))} [INFO] service=api-gateway trace_id={tid} "
                f"latency_ms={gw_lat:.1f} cpu_pct={gw_cpu:.1f} mem_pct={41.0 + rng.uniform(-0.7, 0.7):.1f} "
                f"POST /api/v2/batch/ingest status=200"
            )

        # Steady healthy nova-compute background traffic
        for j in range(10):
            ts = w_start + timedelta(seconds=j * 5 + 1)
            lines.append(
                f"{_fmt_iso(ts)} [INFO] service=nova-compute trace_id=req-nc-{w:02d}-{j:02d} "
                f"latency_ms={25.0 + rng.uniform(-1.5, 1.5):.1f} cpu_pct={29.0 + rng.uniform(-1.0, 1.0):.1f} "
                f"mem_pct={50.0 + rng.uniform(-0.6, 0.6):.1f} instance health check ok"
            )

    return _build_bundle(
        case_id="scenario_benign_batch_burst",
        title="Scenario 5: Benign Scheduled Batch Burst",
        description="Healthy 3.5x scheduled batch INFO log volume surge with stable latency, zero errors, and unchanged template entropy — must suppress false alarms.",
        lines=lines,
        services=services,
        failure_window_index=None,
        edges=[
            ("api-gateway", "telemetry-ingest", 720, 0, 32.0),
            ("api-gateway", "nova-compute", 300, 0, 25.0),
        ],
    )


SCENARIO_BUILDERS = {
    "scenario_db_pool_cascade": build_scenario_1_db_pool_cascade,
    "scenario_memory_leak_oom": build_scenario_2_memory_leak_oom,
    "scenario_hdfs_io_storm": build_scenario_3_hdfs_io_storm,
    "scenario_gateway_cache_latency": build_scenario_4_gateway_cache_latency,
    "scenario_benign_batch_burst": build_scenario_5_benign_batch_burst,
}


def generate_all_scenarios() -> list[ScenarioBundle]:
    """Generate all 5 deterministic multi-service validation scenarios in canonical order."""
    return [builder() for builder in SCENARIO_BUILDERS.values()]
