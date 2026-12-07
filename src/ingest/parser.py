"""Agent 1 (ParserAgent): Multi-format log normalization, Drain-style regex template mining,
and sliding-window metric aggregation.

Dataset format compatibility:
- Organizer / OpenStack / Microservice structured logs
- LogHub HDFS & BGL benchmark formats (Zhu et al., IEEE ISSRE 2023)
- JSON Lines (.jsonl)
"""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
import csv
import hashlib
from itertools import chain
import json
import math
import re
from typing import Iterable

from src.schemas import NormalizedLogEvent, SeverityLevel, TelemetryWindow


# Drain-style deterministic token masking rules (ordered specific -> general)
_MASK_RULES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bblk_-?\d+\b"), "<BLK>"),
    (re.compile(r"\breq-[0-9a-fA-F-]{6,}\b"), "<TRACE>"),
    (re.compile(r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"), "<UUID>"),
    (re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?\b"), "<IP>"),
    (re.compile(r"\b0x[0-9a-fA-F]+\b"), "<HEX>"),
    (re.compile(r"(?<==)\d+(?:\.\d+)?(?:ms|s|%)?"), "<VAL>"),
    (re.compile(r"\b\d+(?:\.\d+)?\b"), "<NUM>"),
]

# Format 1: ISO timestamp + service + component + severity + message
_ISO_LOG_RE = re.compile(
    r"^(?P<ts>\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?Z?)\s+"
    r"(?P<service>[a-zA-Z0-9_.-]+)\s+"
    r"(?P<component>[a-zA-Z0-9_.$:-]+)\s+"
    r"(?P<severity>DEBUG|INFO|WARN|WARNING|ERROR|FATAL|CRITICAL)\s+"
    r"(?P<msg>.+)$"
)

# Format 2: LogHub HDFS (e.g., "081109 203615 148 INFO dfs.DataNode$PacketResponder: ...")
_HDFS_LOG_RE = re.compile(
    r"^(?P<date>\d{6})\s+(?P<time>\d{6})\s+\d+\s+"
    r"(?P<severity>DEBUG|INFO|WARN|WARNING|ERROR|FATAL)\s+"
    r"(?P<component>[a-zA-Z0-9_.$]+):\s+(?P<msg>.+)$"
)

# Format 3: LogHub BGL (e.g., "- 1131566405 2005.11.09 R02-M1-N0 ... RAS KERNEL INFO ...")
_BGL_LOG_RE = re.compile(
    r"^(?P<alert>\S+)\s+(?P<epoch>\d{9,10})\s+\S+\s+(?P<node>\S+)\s+(?:\S+\s+){2,3}"
    r"(?P<component>\S+)\s+(?P<severity>INFO|WARN|WARNING|ERROR|FATAL|SEVERE)\s+(?P<msg>.+)$"
)

# Format 4: LogHub OpenStack (e.g., "nova-api.log.1.2017-05-16_13:53:08 2017-05-16 00:00:00.008 25746 INFO nova.osapi_compute.wsgi.server ...")
_OPENSTACK_LOG_RE = re.compile(
    r"^(?P<service>[a-zA-Z0-9_-]+)\.log\.\S+\s+"
    r"(?P<date>\d{4}-\d{2}-\d{2})\s+(?P<time>\d{2}:\d{2}:\d{2}(?:\.\d+)?)\s+"
    r"\d+\s+(?P<severity>DEBUG|INFO|WARN|WARNING|ERROR|FATAL|CRITICAL)\s+"
    r"(?P<component>[a-zA-Z0-9_.-]+)\s+(?P<msg>.+)$"
)

# Common Nova request context and API response fields in LogHub OpenStack messages.
_OPENSTACK_CONTEXT_RE = re.compile(
    r"\[(?P<context>req-[0-9a-fA-F-]+)\s+(?P<tenant>[0-9a-fA-F-]{32,36})\s+"
    r"(?P<user>[0-9a-fA-F-]{32,36})\b[^]]*\]"
)
_OPENSTACK_RESPONSE_RE = re.compile(
    r'"(?P<method>[A-Z]+)\s+(?P<path>\S+)\s+HTTP/(?P<http_version>[0-9.]+)"'
    r"\s+status:\s*(?P<status>\d{3})\s+len:\s*(?P<bytes>\d+)\s+time:\s*(?P<seconds>\d+(?:\.\d+)?)"
)

_KV_LATENCY_RE = re.compile(r"(?:latency_ms| latency|duration_ms|rt_ms)=(\d+(?:\.\d+)?)")
_OPENSTACK_TIME_SEC_RE = re.compile(r"\btime:\s*(\d+(?:\.\d+)?)\b")
_HTTP_STATUS_ERR_RE = re.compile(r"\bstatus:\s*(4\d\d|5\d\d)\b")
_KV_CPU_RE = re.compile(r"cpu(?:_pct)?=(\d+(?:\.\d+)?)")
_KV_MEM_RE = re.compile(r"mem(?:_pct)?=(\d+(?:\.\d+)?)")
_TRACE_RE = re.compile(r"\b(req-[0-9a-fA-F-]{6,}|trace-[0-9a-fA-F-]{6,}|blk_-?\d+)\b")
_ERR_CODE_RE = re.compile(r"\b(ERR_[A-Z0-9_]+|SQLSTATE_[0-9A-Z]+|HTTP_5\d\d|ECONN[A-Z]+|OOM_KILL|IO_EXCEPT)\b")
_RESTART_TIMEOUT_RE = re.compile(r"\b(timeout|timed out|restart|restarting|oom|connection refused|deadlock|exhausted)\b", re.IGNORECASE)


def _normalize_severity(raw: str) -> SeverityLevel:
    upper = raw.upper()
    if upper in ("WARNING", "WARN"):
        return "WARN"
    if upper in ("CRITICAL", "SEVERE", "FATAL"):
        return "FATAL"
    if upper in ("DEBUG", "INFO", "ERROR"):
        return upper  # type: ignore[return-value]
    return "INFO"


def mine_template(message: str) -> tuple[str, str]:
    """Deterministically mask dynamic tokens into a Drain-style log template."""
    masked = message.strip()
    for pattern, token in _MASK_RULES:
        masked = pattern.sub(token, masked)
    masked = re.sub(r"\s+", " ", masked)
    digest = hashlib.blake2s(masked.encode("utf-8"), digest_size=3).hexdigest()
    return f"TPL-{digest}", masked


class ParserAgent:
    """Agent 1: Understands, cleans, normalizes, and structures raw logs into events and windows."""

    agent_id = "agent_1_parser"
    agent_name = "ParserAgent (Drain Template & Window Miner)"

    def parse_lines(self, lines: Iterable[str], source_prefix: str = "L") -> list[NormalizedLogEvent]:
        events: list[NormalizedLogEvent] = []
        fallback_ts = datetime(2026, 12, 7, 10, 0, 0, tzinfo=timezone.utc)

        # Small CSV log exports (including AIOpsArena's timestamp/cmdb_id/message
        # schema) are supported alongside line-oriented formats. Raw CSV remains
        # untouched; this only creates normalized in-memory events.
        iterator = iter(lines)
        first_line = next(iterator, None)
        first_content = first_line or ""
        if first_content and "," in first_content:
            try:
                headers = next(csv.reader([first_content.lstrip("\ufeff")]))
            except csv.Error:
                headers = []
            normalized_headers = {header.strip().lower() for header in headers}
            if {"timestamp", "cmdb_id", "message"}.issubset(normalized_headers):
                reader = csv.DictReader(chain((first_content.lstrip("\ufeff"),), iterator))
                for idx, row in enumerate(reader):
                    row = {str(key).strip().lower(): (value or "") for key, value in row.items() if key}
                    msg = row.get("message", "").strip()
                    if not msg:
                        continue
                    cmdb_id = row.get("cmdb_id", "unknown-service").strip()
                    service = re.sub(r"-\d+$", "", cmdb_id) or "unknown-service"
                    timestamp_raw = row.get("date") or row.get("timestamp") or ""
                    try:
                        if timestamp_raw and not timestamp_raw.replace(".", "", 1).isdigit():
                            ts = datetime.fromisoformat(timestamp_raw.replace("Z", "+00:00"))
                            if ts.tzinfo is None:
                                ts = ts.replace(tzinfo=timezone.utc)
                        else:
                            epoch = float(timestamp_raw)
                            if epoch > 1e14:
                                epoch /= 1e6
                            elif epoch > 1e11:
                                epoch /= 1e3
                            ts = datetime.fromtimestamp(epoch, tz=timezone.utc)
                    except (ValueError, OverflowError, OSError):
                        ts = fallback_ts + timedelta(seconds=idx * 2)
                    severity: SeverityLevel = "INFO"
                    if re.search(r"\b(error|exception|failed|failure|timeout|timed out|unavailable)\b", msg, re.I):
                        severity = "ERROR"
                    elif re.search(r"\b(warn|warning|retry|slow)\b", msg, re.I):
                        severity = "WARN"
                    tpl_id, tpl_text = mine_template(msg)
                    events.append(NormalizedLogEvent(
                        log_id=row.get("log_id") or f"{source_prefix}-{idx + 1:05d}",
                        timestamp=ts,
                        service=service,
                        component=cmdb_id or service,
                        severity=severity,
                        error_code=None,
                        template_id=tpl_id,
                        template_text=tpl_text,
                        raw_message=msg,
                        trace_id=(row.get("trace_id") or None),
                    ))
                return events

        for idx, raw_line in enumerate(chain((first_line,), iterator) if first_line is not None else ()):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue

            log_id = f"{source_prefix}-{idx + 1:05d}"
            event = self._parse_single_line(line, log_id, fallback_ts + timedelta(seconds=idx * 2))
            events.append(event)
        return events

    def _parse_single_line(self, line: str, log_id: str, default_ts: datetime) -> NormalizedLogEvent:
        if line.startswith("{") and line.endswith("}"):
            try:
                payload = json.loads(line)
                raw_msg = str(payload.get("message", line))
                tpl_id, tpl_text = mine_template(raw_msg)
                ts_raw = payload.get("timestamp")
                ts = (
                    datetime.fromisoformat(str(ts_raw).replace("Z", "+00:00"))
                    if ts_raw
                    else default_ts
                )
                return NormalizedLogEvent(
                    log_id=str(payload.get("log_id", log_id)),
                    timestamp=ts,
                    service=str(payload.get("service", "unknown-service")),
                    component=str(payload.get("component", "core")),
                    severity=_normalize_severity(str(payload.get("severity", "INFO"))),
                    error_code=payload.get("error_code"),
                    template_id=tpl_id,
                    template_text=tpl_text,
                    raw_message=raw_msg,
                    trace_id=payload.get("trace_id"),
                    latency_ms=float(payload["latency_ms"]) if payload.get("latency_ms") is not None else None,
                    cpu_pct=float(payload["cpu_pct"]) if payload.get("cpu_pct") is not None else None,
                    mem_pct=float(payload["mem_pct"]) if payload.get("mem_pct") is not None else None,
                )
            except Exception:
                pass

        m_iso = _ISO_LOG_RE.match(line)
        if m_iso:
            ts_str = m_iso.group("ts").replace("Z", "+00:00")
            if "+" not in ts_str and ts_str.count("-") == 2:
                ts_str += "+00:00"
            ts = datetime.fromisoformat(ts_str)
            msg = m_iso.group("msg")
            tpl_id, tpl_text = mine_template(msg)
            return self._enrich_event(
                log_id=log_id,
                timestamp=ts,
                service=m_iso.group("service"),
                component=m_iso.group("component"),
                severity=_normalize_severity(m_iso.group("severity")),
                msg=msg,
                tpl_id=tpl_id,
                tpl_text=tpl_text,
            )

        m_hdfs = _HDFS_LOG_RE.match(line)
        if m_hdfs:
            dt = datetime.strptime(
                f"20{m_hdfs.group('date')}{m_hdfs.group('time')}", "%Y%m%d%H%M%S"
            ).replace(tzinfo=timezone.utc)
            msg = m_hdfs.group("msg")
            tpl_id, tpl_text = mine_template(msg)
            return self._enrich_event(
                log_id=log_id,
                timestamp=dt,
                service="hdfs-datanode",
                component=m_hdfs.group("component"),
                severity=_normalize_severity(m_hdfs.group("severity")),
                msg=msg,
                tpl_id=tpl_id,
                tpl_text=tpl_text,
            )

        m_os = _OPENSTACK_LOG_RE.match(line)
        if m_os:
            ts = datetime.fromisoformat(f"{m_os.group('date')}T{m_os.group('time')}+00:00")
            msg = m_os.group("msg")
            tpl_id, tpl_text = mine_template(msg)
            event = self._enrich_event(
                log_id=log_id,
                timestamp=ts,
                service=m_os.group("service").lower(),
                component=m_os.group("component"),
                severity=_normalize_severity(m_os.group("severity")),
                msg=msg,
                tpl_id=tpl_id,
                tpl_text=tpl_text,
            )
            # Preserve Nova's request ID as the correlation trace ID when available.
            context = _OPENSTACK_CONTEXT_RE.search(msg)
            response = _OPENSTACK_RESPONSE_RE.search(msg)
            if context:
                event.trace_id = context.group("context")
            if response:
                status = int(response.group("status"))
                event.latency_ms = round(float(response.group("seconds")) * 1000.0, 3)
                if status >= 500:
                    # Nova often logs failed API responses at INFO. Normalize HTTP
                    # failures into severity so window features and the detector see them.
                    event.severity = "ERROR"
                elif status >= 400 and event.severity == "INFO":
                    event.severity = "WARN"
                if status >= 400 and not event.error_code:
                    event.error_code = f"HTTP_{status}"
            return event

        m_bgl = _BGL_LOG_RE.match(line)
        if m_bgl:
            dt = datetime.fromtimestamp(int(m_bgl.group("epoch")), tz=timezone.utc)
            msg = m_bgl.group("msg")
            alert = m_bgl.group("alert")
            tpl_id, tpl_text = mine_template(msg)
            ev = self._enrich_event(
                log_id=log_id,
                timestamp=dt,
                service=f"bgl-{m_bgl.group('component').lower()}",
                component=m_bgl.group("node"),
                severity=_normalize_severity(m_bgl.group("severity")),
                msg=msg,
                tpl_id=tpl_id,
                tpl_text=tpl_text,
            )
            if alert != "-" and not ev.error_code:
                ev.error_code = f"BGL_{alert}"
            return ev

        tpl_id, tpl_text = mine_template(line)
        return self._enrich_event(
            log_id=log_id,
            timestamp=default_ts,
            service="app-service",
            component="default",
            severity="ERROR" if "error" in line.lower() else "INFO",
            msg=line,
            tpl_id=tpl_id,
            tpl_text=tpl_text,
        )

    def _enrich_event(
        self,
        log_id: str,
        timestamp: datetime,
        service: str,
        component: str,
        severity: SeverityLevel,
        msg: str,
        tpl_id: str,
        tpl_text: str,
    ) -> NormalizedLogEvent:
        lat_m = _KV_LATENCY_RE.search(msg)
        os_time_m = _OPENSTACK_TIME_SEC_RE.search(msg) if not lat_m else None
        cpu_m = _KV_CPU_RE.search(msg)
        mem_m = _KV_MEM_RE.search(msg)
        trace_m = _TRACE_RE.search(msg)
        err_m = _ERR_CODE_RE.search(msg)
        http_err_m = _HTTP_STATUS_ERR_RE.search(msg) if not err_m else None

        latency_ms: float | None = None
        if lat_m:
            latency_ms = float(lat_m.group(1))
        elif os_time_m:
            latency_ms = round(float(os_time_m.group(1)) * 1000.0, 2)

        error_code = err_m.group(1) if err_m else (f"HTTP_{http_err_m.group(1)}" if http_err_m else None)

        return NormalizedLogEvent(
            log_id=log_id,
            timestamp=timestamp,
            service=service,
            component=component,
            severity=severity,
            error_code=error_code,
            template_id=tpl_id,
            template_text=tpl_text,
            raw_message=msg,
            trace_id=trace_m.group(1) if trace_m else None,
            latency_ms=latency_ms,
            cpu_pct=float(cpu_m.group(1)) if cpu_m else None,
            mem_pct=float(mem_m.group(1)) if mem_m else None,
        )

    def build_windows(
        self,
        events: list[NormalizedLogEvent],
        window_seconds: int = 60,
        baseline_window_count: int = 4,
        max_windows: int = 60,
        baseline_events: list[NormalizedLogEvent] | None = None,
    ) -> tuple[list[list[TelemetryWindow]], dict[int, list[NormalizedLogEvent]]]:
        """Group events into aligned time-step buckets across services and compute slopes.

        For sparse or multi-day/multi-month log slices (e.g., BGL_2k.log, HDFS_2k.log),
        automatically adapts bucket width and compacts empty gaps so total steps stay <= max_windows.
        """
        if not events:
            return [], {}

        sorted_events = sorted(events, key=lambda e: e.timestamp)
        t0 = sorted_events[0].timestamp
        t_end = sorted_events[-1].timestamp
        span_seconds = max(0.0, (t_end - t0).total_seconds())
        raw_total_steps = max(1, int(span_seconds // window_seconds) + 1)

        services = sorted({e.service for e in sorted_events})
        step_service_events: dict[tuple[int, str], list[NormalizedLogEvent]] = defaultdict(list)
        step_all_events: dict[int, list[NormalizedLogEvent]] = defaultdict(list)
        step_bounds: list[tuple[datetime, datetime]] = []

        if raw_total_steps <= max_windows:
            effective_window_seconds = window_seconds
            total_steps = raw_total_steps
            for ev in sorted_events:
                w_idx = int((ev.timestamp - t0).total_seconds() // effective_window_seconds)
                step_service_events[(w_idx, ev.service)].append(ev)
                step_all_events[w_idx].append(ev)
            for w_idx in range(total_steps):
                ws = t0 + timedelta(seconds=w_idx * effective_window_seconds)
                step_bounds.append((ws, ws + timedelta(seconds=effective_window_seconds)))
        else:
            effective_window_seconds = max(window_seconds, int(math.ceil(span_seconds / max_windows)))
            raw_buckets: dict[int, list[NormalizedLogEvent]] = defaultdict(list)
            for ev in sorted_events:
                b_idx = int((ev.timestamp - t0).total_seconds() // effective_window_seconds)
                raw_buckets[b_idx].append(ev)
            populated_keys = sorted(raw_buckets.keys())
            total_steps = len(populated_keys)
            for compact_idx, raw_key in enumerate(populated_keys):
                ws = t0 + timedelta(seconds=raw_key * effective_window_seconds)
                step_bounds.append((ws, ws + timedelta(seconds=effective_window_seconds)))
                for ev in raw_buckets[raw_key]:
                    step_service_events[(compact_idx, ev.service)].append(ev)
                    step_all_events[compact_idx].append(ev)

        # Learn common baseline templates from initial calm windows per service
        baseline_templates: dict[str, set[str]] = defaultdict(set)
        if baseline_events is not None:
            for ev in baseline_events:
                if ev.severity in ("DEBUG", "INFO"):
                    baseline_templates[ev.service].add(ev.template_id)
        else:
            for w_idx in range(min(baseline_window_count, total_steps)):
                for svc in services:
                    for ev in step_service_events[(w_idx, svc)]:
                        if ev.severity in ("DEBUG", "INFO"):
                            baseline_templates[svc].add(ev.template_id)

        history_by_svc: dict[str, list[TelemetryWindow]] = defaultdict(list)
        windows_by_step: list[list[TelemetryWindow]] = []

        for w_idx in range(total_steps):
            w_start, w_end = step_bounds[w_idx]
            step_windows: list[TelemetryWindow] = []

            for svc in services:
                bucket = step_service_events[(w_idx, svc)]
                vol = len(bucket)
                err_cnt = sum(1 for e in bucket if e.severity in ("ERROR", "FATAL"))
                warn_cnt = sum(1 for e in bucket if e.severity == "WARN")
                rt_cnt = sum(1 for e in bucket if _RESTART_TIMEOUT_RE.search(e.raw_message))

                err_rate = err_cnt / vol if vol > 0 else 0.0
                warn_rate = warn_cnt / vol if vol > 0 else 0.0

                latencies = sorted(e.latency_ms for e in bucket if e.latency_ms is not None)
                if latencies:
                    p95_idx = min(len(latencies) - 1, int(math.ceil(0.95 * len(latencies))) - 1)
                    p95_lat = latencies[max(0, p95_idx)]
                else:
                    prev_lat = history_by_svc[svc][-1].p95_latency_ms if history_by_svc[svc] else 35.0
                    p95_lat = prev_lat

                cpus = [e.cpu_pct for e in bucket if e.cpu_pct is not None]
                mems = [e.mem_pct for e in bucket if e.mem_pct is not None]
                prev_cpu = history_by_svc[svc][-1].cpu_mean_pct if history_by_svc[svc] else 28.0
                prev_mem = history_by_svc[svc][-1].mem_mean_pct if history_by_svc[svc] else 42.0
                cpu_mean = sum(cpus) / len(cpus) if cpus else prev_cpu
                mem_mean = sum(mems) / len(mems) if mems else prev_mem

                tpl_counts = Counter(e.template_id for e in bucket)
                entropy = 0.0
                if vol > 0:
                    for cnt in tpl_counts.values():
                        p = cnt / vol
                        entropy -= p * math.log2(p)

                known_tpls = baseline_templates[svc]
                rare_burst = sum(
                    1
                    for e in bucket
                    if e.template_id not in known_tpls or e.severity in ("ERROR", "FATAL")
                )

                prev_list = history_by_svc[svc]
                if prev_list:
                    anchor = prev_list[-min(2, len(prev_list))]
                    err_slope = round(err_rate - anchor.error_rate, 4)
                    mem_slope = round(mem_mean - anchor.mem_mean_pct, 3)
                    lat_slope = round(p95_lat - anchor.p95_latency_ms, 3)
                else:
                    err_slope = 0.0
                    mem_slope = 0.0
                    lat_slope = 0.0

                priority_logs = [
                    e.log_id for e in bucket if e.severity in ("ERROR", "FATAL", "WARN")
                ]
                if not priority_logs:
                    priority_logs = [e.log_id for e in bucket if e.template_id not in known_tpls]
                if not priority_logs:
                    priority_logs = [e.log_id for e in bucket[:3]]

                tw = TelemetryWindow(
                    window_index=w_idx,
                    window_id=f"W{w_idx:02d}-{svc}",
                    start_time=w_start,
                    end_time=w_end,
                    service=svc,
                    log_volume=vol,
                    error_count=err_cnt,
                    warn_count=warn_cnt,
                    restart_or_timeout_count=rt_cnt,
                    error_rate=round(err_rate, 4),
                    warn_rate=round(warn_rate, 4),
                    p95_latency_ms=round(p95_lat, 2),
                    cpu_mean_pct=round(cpu_mean, 2),
                    mem_mean_pct=round(mem_mean, 2),
                    template_entropy=round(entropy, 3),
                    rare_template_burst=rare_burst,
                    error_slope=err_slope,
                    mem_slope=mem_slope,
                    latency_slope=lat_slope,
                    sample_log_ids=priority_logs[:6],
                )
                history_by_svc[svc].append(tw)
                step_windows.append(tw)

            windows_by_step.append(step_windows)

        return windows_by_step, step_all_events
