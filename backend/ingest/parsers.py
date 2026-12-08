"""Agent 1: Multi-format log parsers + Drain3 template miner.

Attributions:
- LogHub open benchmark log formats (OpenStack, HDFS, BGL, Hadoop):
  Zhu et al., "Loghub: A Large Collection of System Log Datasets for AI-driven Log Analytics", IEEE ISSRE 2023.
- AIOpsArena microservice telemetry format (log.csv / metric / trace).
- Drain3 log template mining library (Apache-2.0).
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator

import pandas as pd
from drain3 import TemplateMiner
from drain3.masking import MaskingInstruction
from drain3.template_miner_config import TemplateMinerConfig

from backend.schemas import NormalizedLogEvent, SeverityLevel

logger = logging.getLogger(__name__)

# Pre-compiled regexes for log formats and field extraction
OPENSTACK_RE = re.compile(
    r"^(?P<logfile>\S+)\s+"
    r"(?P<ts>\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}(?:\.\d+)?)\s+"
    r"(?P<pid>\d+)\s+"
    r"(?P<level>[A-Z]+)\s+"
    r"(?P<component>\S+)\s+"
    r"(?:\[(?P<req_ctx>[^\]]*)\]\s*)?"
    r"(?P<message>.*)$"
)
OPENSTACK_REQ_RE = re.compile(r"\b(req-[0-9a-fA-F-]+)\b")
OPENSTACK_INSTANCE_RE = re.compile(
    r"(?:\[instance:\s*|instance\s+)([0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12})"
)
OPENSTACK_STATUS_RE = re.compile(r"\bstatus:\s*(\d{3})\b")
OPENSTACK_TIME_RE = re.compile(r"\btime:\s*(\d+(?:\.\d+)?)\b")

HDFS_RE = re.compile(
    r"^(?P<date>\d{6})\s+(?P<time>\d{6})\s+(?P<pid>\d+)\s+"
    r"(?P<level>[A-Z]+)\s+(?P<component>[^:\s]+):\s*(?P<message>.*)$"
)
HDFS_BLOCK_RE = re.compile(r"\b(blk_-?\d+)\b")

BGL_RE = re.compile(
    r"^(?P<alert>\S+)\s+"
    r"(?P<epoch>\d+)\s+"
    r"(?P<date>\d{4}\.\d{2}\.\d{2})\s+"
    r"(?P<node>\S+)\s+"
    r"(?P<ts>\d{4}-\d{2}-\d{2}-\d{2}\.\d{2}\.\d{2}\.\d+)\s+"
    r"(?P<node2>\S+)\s+"
    r"(?P<subsystem>\S+)\s+"
    r"(?P<component>\S+)\s+"
    r"(?P<level>[A-Z]+)\s+"
    r"(?P<message>.*)$"
)

HADOOP_RE = re.compile(
    r"^(?P<ts>\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2},\d{3})\s+"
    r"(?P<level>[A-Z]+)\s+"
    r"\[(?P<thread>[^\]]+)\]\s+"
    r"(?P<component>[^:\s]+):\s*(?P<message>.*)$"
)
HADOOP_APP_RE = re.compile(r"\b(application_\d+_\d+)\b")
HADOOP_JOB_OR_ATTEMPT_RE = re.compile(r"\b(?:appattempt|attempt|job|container)_(\d+_\d+)(?:_\d+)?\b")
HADOOP_APPMASTER_CONTAINER_RE = re.compile(r"container_.*_000001(?:\.log)?$", re.IGNORECASE)
JAVA_STACKTRACE_RE = re.compile(
    r"^(?:at\s+[a-zA-Z0-9_.$<>]+\(|Caused by:|\.\.\.\s*\d+\s+more|[a-zA-Z0-9_.$]+(?:Exception|Error)(?::|$|\s))"
)

# Pre-compiled fast masking regexes mirroring Drain3 MaskingInstruction order
_MASK_BLK = re.compile(r"\bblk_-?\d+\b")
_MASK_TRACE_REQ = re.compile(r"\breq-[0-9a-zA-Z-]{6,}\b")
_MASK_TRACE_EQ = re.compile(r"(?<=trace_id=)[0-9a-zA-Z-]{6,}\b")
_MASK_TRACE_HY = re.compile(r"(?<=trace-id=)[0-9a-zA-Z-]{6,}\b")
_MASK_UUID = re.compile(r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b")
_MASK_IP = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?\b")
_MASK_HEX_0X = re.compile(r"\b0x[0-9a-fA-F]+\b")
_MASK_HEX_16 = re.compile(r"\b[0-9a-fA-F]{16,}\b")
_MASK_NUM = re.compile(r"\b-?\d+(?:\.\d+)?\b")

ISO_LOG_RE = re.compile(
    r"^(?P<ts>\d{4}-\d{2}-\d{2}[T\s]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?)\s+"
    r"(?:\[?(?P<level>DEBUG|INFO|WARN|WARNING|ERROR|ERR|FATAL|CRITICAL)\]?)\s+"
    r"(?P<rest>.*)$",
    re.IGNORECASE,
)

KV_PAIR_RE = re.compile(r"\b([a-zA-Z_][a-zA-Z0-9_]*)=([^\s,\]]+)")
AIOPS_SEVERITY_RE = re.compile(r"\b(?:severity|level)\s*[:=]\s*['\"]?([a-zA-Z]+)['\"]?", re.IGNORECASE)
ERROR_CODE_RE = re.compile(
    r"\b(?:"
    r"HTTP[_\s]?(\d{3})"
    r"|SQLSTATE\[?([A-Z0-9]+)\]?"
    r"|StatusCode\.([A-Z][A-Z0-9_]+)"
    r"|(?:rpc\s+error:\s*)?code\s*=\s*([A-Z][a-zA-Z0-9_]+)"
    r"|code[=:]\s*(\d{3,4})"
    r"|status[=:]\s*(\d{3})"
    r"|([A-Z][a-zA-Z]+(?:Error|Exception))"
    r"|error=([a-zA-Z0-9_-]+(?:\s+[a-zA-Z0-9_-]+)?)(?=\s+[a-zA-Z0-9_-]+=|$)"
    r")\b"
)
FATAL_KW_RE = re.compile(r"\b(?:fatal|panic|oom[- ]?killer|out of memory|segfault|kernel panic)\b", re.IGNORECASE)
ERROR_KW_RE = re.compile(
    r"\b(?:error|exception|failed|failure|deadlock|connection refused|pool exhausted|ioexception|timeout|timed out|unavailable|503|500|502|504)\b",
    re.IGNORECASE,
)
WARN_KW_RE = re.compile(r"\b(?:warn|warning|retry|retrying|degraded|slow|throttl|high latency)\b", re.IGNORECASE)
POD_ORDINAL_RE = re.compile(r"-\d+$")


def normalize_severity(raw: str | None) -> SeverityLevel:
    """Normalize diverse log level strings into the 5-level canonical SeverityLevel."""
    if not raw:
        return "INFO"
    token = raw.strip().upper()
    if token in {"DEBUG", "TRACE", "FINE"}:
        return "DEBUG"
    if token in {"INFO", "NOTICE"}:
        return "INFO"
    if token in {"WARN", "WARNING"}:
        return "WARN"
    if token in {"ERROR", "ERR", "SEVERE"}:
        return "ERROR"
    if token in {"FATAL", "CRITICAL", "CRIT", "EMERG", "EMERGENCY", "FAILURE", "ALERT"}:
        return "FATAL"
    return "INFO"


def infer_severity_from_message(message: str, default: SeverityLevel = "INFO") -> SeverityLevel:
    """Infer severity from structured tags or strong failure keywords when explicit level is missing."""
    sev_match = AIOPS_SEVERITY_RE.search(message)
    if sev_match:
        return normalize_severity(sev_match.group(1))
    if FATAL_KW_RE.search(message):
        return "FATAL"
    if ERROR_KW_RE.search(message):
        return "ERROR"
    if WARN_KW_RE.search(message):
        return "WARN"
    return default


def extract_error_code(message: str) -> str | None:
    """Extract canonical error code token (HTTP, SQLSTATE, gRPC StatusCode, exception class) if present."""
    match = ERROR_CODE_RE.search(message)
    if not match:
        return None
    if match.group(1):
        code = int(match.group(1))
        return f"HTTP_{code}" if code >= 400 else None
    if match.group(2):
        return f"SQLSTATE_{match.group(2)}"
    if match.group(3):
        val = match.group(3).upper()
        return None if val == "OK" else f"GRPC_{val}"
    if match.group(4):
        val = match.group(4).upper()
        return None if val == "OK" else f"GRPC_{val}"
    if match.group(5):
        code = int(match.group(5))
        return f"CODE_{code}" if code >= 400 else None
    if match.group(6):
        code = int(match.group(6))
        return f"HTTP_{code}" if code >= 400 else None
    if match.group(7):
        return match.group(7)
    if match.group(8):
        cleaned = re.sub(r"[^A-Za-z0-9]+", "_", match.group(8).strip()).strip("_").upper()
        return f"ERR_{cleaned}" if cleaned else None
    return None


def normalize_aiops_cmdb_id(cmdb_id: str) -> tuple[str, str]:
    """Map AIOpsArena cmdb_id strings to canonical `(service, pod_or_component)`.

    Handles:
    - `observe.cartservice-0` -> `("cartservice", "cartservice-0")`
    - `cartservice-0.destination.checkoutservice.cartservice` -> `("cartservice", "cartservice-0")`
    - `cartservice-0` -> `("cartservice", "cartservice-0")`
    - `cartservice` -> `("cartservice", "cartservice")`
    """
    cleaned = str(cmdb_id).strip()
    if not cleaned:
        return "unknown-service", "unknown"
    if cleaned.startswith("observe."):
        cleaned = cleaned[len("observe.") :]
    pod = cleaned.split(".", 1)[0]
    service = POD_ORDINAL_RE.sub("", pod)
    return service or pod, pod


def _parse_iso_timestamp(ts_str: str) -> datetime:
    """Parse ISO-8601 or space-delimited timestamp strings into UTC-aware datetime."""
    cleaned = ts_str.strip().replace("Z", "+00:00")
    dt = datetime.fromisoformat(cleaned)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _safe_float(val: Any) -> float | None:
    """Convert numeric string/scalar to float, returning None if absent or invalid."""
    if val is None or val == "":
        return None
    try:
        num = float(val)
        if num != num:  # NaN check
            return None
        return num
    except (TypeError, ValueError):
        return None


def _make_log_id(case_id: str, line_num: int, raw_hint: str = "") -> str:
    """Create a deterministic, collision-resistant log_id."""
    if raw_hint:
        return f"{case_id}:{raw_hint}"
    digest = hashlib.blake2b(f"{case_id}:{line_num}".encode("utf-8"), digest_size=4).hexdigest()
    return f"{case_id}-L{line_num:06d}-{digest}"


def resolve_hadoop_context(source_path: Path | None) -> tuple[str | None, str | None, str | None]:
    """Derive `(service, component, entity_id)` from a Hadoop container log path.

    - `service`: `mr-appmaster` for `container_*_000001` else `mr-task-worker`
    - `component`: container filename (e.g. `container_1445062781478_0011_01_000001.log`)
    - `entity_id`: parent folder `application_*` (or derived from container filename)
    """
    if source_path is None:
        return None, None, None
    container_name = source_path.name
    service = "mr-appmaster" if HADOOP_APPMASTER_CONTAINER_RE.search(container_name) else "mr-task-worker"
    parent_name = source_path.parent.name if source_path.parent else ""
    entity_id: str | None = None
    if parent_name.startswith("application_"):
        entity_id = parent_name
    else:
        m = HADOOP_JOB_OR_ATTEMPT_RE.search(container_name)
        if m:
            entity_id = f"application_{m.group(1)}"
    return service, container_name, entity_id


def _parse_hadoop_timestamp(ts_str: str) -> datetime:
    """Fast parser for Hadoop Log4j timestamps (`YYYY-MM-DD HH:MM:SS,fff`) in UTC."""
    return datetime(
        year=int(ts_str[0:4]),
        month=int(ts_str[5:7]),
        day=int(ts_str[8:10]),
        hour=int(ts_str[11:13]),
        minute=int(ts_str[14:16]),
        second=int(ts_str[17:19]),
        microsecond=int(ts_str[20:23]) * 1000,
        tzinfo=timezone.utc,
    )


def _fast_mask_text(text: str) -> str:
    """Fast C-level substring-guarded equivalent of Drain3's masking instructions."""
    s = text
    if "blk_" in s:
        s = _MASK_BLK.sub("<BLK>", s)
    if "req-" in s:
        s = _MASK_TRACE_REQ.sub("<TRACE>", s)
    if "trace_id=" in s:
        s = _MASK_TRACE_EQ.sub("<TRACE>", s)
    if "trace-id=" in s:
        s = _MASK_TRACE_HY.sub("<TRACE>", s)
    if "-" in s and len(s) >= 36:
        s = _MASK_UUID.sub("<UUID>", s)
    if "." in s:
        s = _MASK_IP.sub("<IP>", s)
    if "0x" in s:
        s = _MASK_HEX_0X.sub("<HEX>", s)
    if len(s) >= 16:
        s = _MASK_HEX_16.sub("<HEX>", s)
    return _MASK_NUM.sub("<NUM>", s)


class DrainTemplateMiner:
    """Drain3 template miner with domain-specific regex masking and fast masked-string cache."""

    def __init__(
        self,
        depth: int = 4,
        sim_th: float = 0.4,
        max_children: int = 100,
        max_clusters: int = 1024,
        use_mask_cache: bool = True,
        max_cache_size: int = 250_000,
    ) -> None:
        cfg = TemplateMinerConfig()
        cfg.drain_depth = depth
        cfg.drain_sim_th = sim_th
        cfg.drain_max_children = max_children
        cfg.drain_max_clusters = max_clusters
        cfg.profiling_enabled = False
        cfg.masking_instructions = [
            MaskingInstruction(r"\bblk_-?\d+\b", "BLK"),
            MaskingInstruction(r"\breq-[0-9a-zA-Z-]{6,}\b", "TRACE"),
            MaskingInstruction(r"(?<=trace_id=)[0-9a-zA-Z-]{6,}\b", "TRACE"),
            MaskingInstruction(r"(?<=trace-id=)[0-9a-zA-Z-]{6,}\b", "TRACE"),
            MaskingInstruction(
                r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b",
                "UUID",
            ),
            MaskingInstruction(r"\b(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?\b", "IP"),
            MaskingInstruction(r"\b(?:0x[0-9a-fA-F]+|[0-9a-fA-F]{16,})\b", "HEX"),
            MaskingInstruction(r"\b-?\d+(?:\.\d+)?\b", "NUM"),
        ]
        self.miner = TemplateMiner(config=cfg)
        self.use_mask_cache = use_mask_cache
        self.max_cache_size = max_cache_size
        self._masked_to_cluster_id: dict[str, int] = {}
        self._cluster_id_to_pair: dict[int, tuple[str, str]] = {0: ("T0000", "<EMPTY>")}

    def mine_id(self, message: str) -> int:
        """Mine a log message and return its integer Drain3 `cluster_id` (0 for empty)."""
        text = message.strip() if message else ""
        if not text:
            return 0

        if self.use_mask_cache:
            masked = _fast_mask_text(text)
            cached_cid = self._masked_to_cluster_id.get(masked)
            if cached_cid is not None:
                return cached_cid
            result = self.miner.add_log_message(text)
            cid = int(result["cluster_id"])
            self._cluster_id_to_pair[cid] = (f"T{cid:04d}", str(result["template_mined"]))
            if len(self._masked_to_cluster_id) < self.max_cache_size:
                self._masked_to_cluster_id[masked] = cid
            return cid

        result = self.miner.add_log_message(text)
        cid = int(result["cluster_id"])
        self._cluster_id_to_pair[cid] = (f"T{cid:04d}", str(result["template_mined"]))
        return cid

    def get_template_pair(self, cid: int) -> tuple[str, str]:
        """Return cached `(template_id, template_text)` for an integer `cluster_id`."""
        pair = self._cluster_id_to_pair.get(cid)
        if pair is not None:
            return pair
        cluster = self.miner.drain.id_to_cluster.get(cid)
        if cluster is not None:
            pair = (f"T{cid:04d}", cluster.get_template())
            self._cluster_id_to_pair[cid] = pair
            return pair
        return f"T{cid:04d}", "<UNKNOWN>"

    def mine(self, message: str) -> tuple[str, str]:
        """Mine a log message and return `(template_id, template_text)`."""
        cid = self.mine_id(message)
        return self.get_template_pair(cid)

    @property
    def cluster_count(self) -> int:
        return len(self.miner.drain.clusters)


class LogParserAgent:
    """Agent 1: Normalizes multi-format raw logs into typed `NormalizedLogEvent` records."""

    def __init__(self, template_miner: DrainTemplateMiner | None = None) -> None:
        self.template_miner = template_miner or DrainTemplateMiner()
        self._last_timestamp: datetime | None = None
        self._last_severity: SeverityLevel = "INFO"
        self._last_service: str | None = None
        self._last_component: str | None = None
        self._last_entity_id: str | None = None

    def reset_stream_state(self) -> None:
        """Reset multiline continuation state between independent log files."""
        self._last_timestamp = None
        self._last_severity = "INFO"
        self._last_service = None
        self._last_component = None
        self._last_entity_id = None

    def _record_stream_state(self, event: NormalizedLogEvent) -> NormalizedLogEvent:
        if event.timestamp.year > 1970:
            self._last_timestamp = event.timestamp
        self._last_severity = event.severity
        self._last_service = event.service
        self._last_component = event.component
        self._last_entity_id = event.entity_id
        return event

    def parse_line(
        self,
        line: str,
        case_id: str,
        line_num: int,
        format_hint: str | None = None,
        source_path: Path | None = None,
    ) -> NormalizedLogEvent | None:
        """Parse a single raw log line across JSONL, OpenStack, HDFS, BGL, Hadoop, or ISO formats."""
        stripped = line.strip()
        if not stripped:
            return None

        if format_hint == "jsonl" or stripped.startswith("{"):
            parsed = self._parse_jsonl(stripped, case_id, line_num)
            if parsed is not None:
                return self._record_stream_state(parsed)

        if format_hint in {None, "openstack"}:
            parsed = self._parse_openstack(stripped, case_id, line_num)
            if parsed is not None:
                return self._record_stream_state(parsed)

        if format_hint in {None, "hadoop"}:
            parsed = self._parse_hadoop(stripped, case_id, line_num, source_path=source_path)
            if parsed is not None:
                return self._record_stream_state(parsed)
            if format_hint == "hadoop":
                return self._parse_hadoop_continuation(stripped, case_id, line_num, source_path=source_path)

        if format_hint in {None, "hdfs"}:
            parsed = self._parse_hdfs(stripped, case_id, line_num)
            if parsed is not None:
                return self._record_stream_state(parsed)

        if format_hint in {None, "bgl"}:
            parsed = self._parse_bgl(stripped, case_id, line_num)
            if parsed is not None:
                return self._record_stream_state(parsed)

        if format_hint in {None, "iso"}:
            parsed = self._parse_iso(stripped, case_id, line_num)
            if parsed is not None:
                return self._record_stream_state(parsed)

        return self._parse_fallback(stripped, case_id, line_num)

    def parse_lines(
        self,
        lines: Iterable[str],
        case_id: str,
        format_hint: str | None = None,
        max_lines: int | None = None,
        source_path: Path | None = None,
    ) -> list[NormalizedLogEvent]:
        """Parse an iterable of raw log lines into normalized events."""
        self.reset_stream_state()
        events: list[NormalizedLogEvent] = []
        for idx, line in enumerate(lines):
            if max_lines is not None and idx >= max_lines:
                break
            event = self.parse_line(
                line,
                case_id=case_id,
                line_num=idx,
                format_hint=format_hint,
                source_path=source_path,
            )
            if event is not None:
                events.append(event)
        return events

    def parse_file(
        self,
        path: Path,
        case_id: str,
        format_hint: str | None = None,
        max_lines: int | None = None,
    ) -> list[NormalizedLogEvent]:
        """Parse a text/JSONL log file from disk."""
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            return self.parse_lines(
                handle,
                case_id=case_id,
                format_hint=format_hint,
                max_lines=max_lines,
                source_path=path,
            )

    def parse_aiops_log_csv_chunks(
        self,
        csv_path: Path,
        case_id: str,
        max_rows: int | None = None,
        chunksize: int = 100_000,
    ) -> Iterator[pd.DataFrame]:
        """Stream and normalize AIOpsArena `log.csv` in memory-efficient chunks."""
        usecols = ["log_id", "timestamp", "date", "cmdb_id", "message"]
        effective_chunk = min(chunksize, max_rows) if max_rows is not None else chunksize
        cmdb_cache: dict[str, tuple[str, str]] = {}
        rows_emitted = 0

        reader = pd.read_csv(
            csv_path,
            usecols=lambda c: c in usecols,
            chunksize=effective_chunk,
            dtype={"log_id": "string", "date": "string", "cmdb_id": "string", "message": "string"},
            low_memory=True,
        )

        for chunk_idx, chunk in enumerate(reader):
            if max_rows is not None and rows_emitted >= max_rows:
                break
            if max_rows is not None and rows_emitted + len(chunk) > max_rows:
                chunk = chunk.iloc[: max_rows - rows_emitted]

            n = len(chunk)
            if n == 0:
                continue

            # Resolve timestamps cleanly in UTC
            if "timestamp" in chunk.columns:
                ts_series = pd.to_datetime(chunk["timestamp"], unit="s", utc=True, errors="coerce")
            else:
                ts_series = pd.Series(pd.NaT, index=chunk.index, dtype="datetime64[ns, UTC]")
            if "date" in chunk.columns and ts_series.isna().any():
                fallback_ts = pd.to_datetime(chunk["date"], utc=True, errors="coerce")
                ts_series = ts_series.fillna(fallback_ts)

            valid_mask = ts_series.notna()
            if not valid_mask.all():
                chunk = chunk.loc[valid_mask].copy()
                ts_series = ts_series.loc[valid_mask]
                n = len(chunk)
                if n == 0:
                    continue

            # Map cmdb_id -> (service, component) using a tiny 27-entry cache
            raw_cmdbs = chunk["cmdb_id"].fillna("unknown-service").astype(str).tolist()
            services: list[str] = []
            components: list[str] = []
            for raw_c in raw_cmdbs:
                mapped = cmdb_cache.get(raw_c)
                if mapped is None:
                    mapped = normalize_aiops_cmdb_id(raw_c)
                    cmdb_cache[raw_c] = mapped
                services.append(mapped[0])
                components.append(mapped[1])

            raw_ids = (
                chunk["log_id"].fillna("").astype(str).tolist()
                if "log_id" in chunk.columns
                else [""] * n
            )
            messages = chunk["message"].fillna("").astype(str).tolist()

            log_ids: list[str] = []
            severities: list[str] = []
            error_codes: list[str | None] = []
            template_ids: list[str] = []
            template_texts: list[str] = []

            base_offset = rows_emitted
            mine = self.template_miner.mine
            for i, msg in enumerate(messages):
                raw_id = raw_ids[i]
                log_ids.append(f"{case_id}:{raw_id}" if raw_id else _make_log_id(case_id, base_offset + i))
                severities.append(infer_severity_from_message(msg, default="INFO"))
                error_codes.append(extract_error_code(msg))
                tid, ttext = mine(msg)
                template_ids.append(tid)
                template_texts.append(ttext)

            out = pd.DataFrame(
                {
                    "log_id": log_ids,
                    "case_id": case_id,
                    "timestamp": ts_series.reset_index(drop=True),
                    "service": services,
                    "component": components,
                    "severity": severities,
                    "error_code": error_codes,
                    "template_id": template_ids,
                    "template_text": template_texts,
                    "raw_message": messages,
                    "trace_id": None,
                    "entity_id": None,
                    "latency_ms": float("nan"),
                    "cpu_pct": float("nan"),
                    "mem_pct": float("nan"),
                }
            )
            rows_emitted += n
            logger.debug("Parsed AIOpsArena chunk %d (%d rows, total=%d)", chunk_idx, n, rows_emitted)
            yield out

    def _parse_jsonl(self, line: str, case_id: str, line_num: int) -> NormalizedLogEvent | None:
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            return None
        if not isinstance(obj, dict):
            return None

        raw_ts = obj.get("timestamp") or obj.get("ts") or obj.get("time") or obj.get("date")
        if raw_ts is None:
            return None
        if isinstance(raw_ts, (int, float)):
            ts = datetime.fromtimestamp(float(raw_ts), tz=timezone.utc)
        else:
            try:
                ts = _parse_iso_timestamp(str(raw_ts))
            except ValueError:
                return None

        raw_msg = str(obj.get("message") or obj.get("msg") or obj.get("raw_message") or "")
        service = str(obj.get("service") or obj.get("cmdb_id") or obj.get("app") or "unknown-service").strip()
        component = str(obj.get("component") or obj.get("logger") or service).strip()
        raw_sev = obj.get("severity") or obj.get("level")
        severity = normalize_severity(str(raw_sev)) if raw_sev else infer_severity_from_message(raw_msg)
        error_code = obj.get("error_code") or extract_error_code(raw_msg)
        trace_id = obj.get("trace_id") or obj.get("request_id")
        entity_id = obj.get("entity_id") or obj.get("instance_id") or obj.get("block_id")

        latency_ms = _safe_float(obj.get("latency_ms"))
        if latency_ms is None and "duration_ms" in obj:
            latency_ms = _safe_float(obj.get("duration_ms"))
        cpu_pct = _safe_float(obj.get("cpu_pct"))
        mem_pct = _safe_float(obj.get("mem_pct"))

        template_id, template_text = self.template_miner.mine(raw_msg)
        raw_log_id = str(obj.get("log_id") or "").strip()
        return NormalizedLogEvent(
            log_id=_make_log_id(case_id, line_num, raw_log_id),
            case_id=case_id,
            timestamp=ts,
            service=service,
            component=component,
            severity=severity,
            error_code=str(error_code) if error_code is not None else None,
            template_id=template_id,
            template_text=template_text,
            raw_message=raw_msg,
            trace_id=str(trace_id) if trace_id is not None else None,
            entity_id=str(entity_id) if entity_id is not None else None,
            latency_ms=latency_ms,
            cpu_pct=cpu_pct,
            mem_pct=mem_pct,
        )

    def _parse_openstack(self, line: str, case_id: str, line_num: int) -> NormalizedLogEvent | None:
        m = OPENSTACK_RE.match(line)
        if not m:
            return None

        logfile = m.group("logfile")
        # Derive canonical OpenStack service name from filename prefix (e.g., nova-api.log.* -> nova-api)
        service = logfile.split(".log", 1)[0] if ".log" in logfile else logfile
        ts = _parse_iso_timestamp(m.group("ts"))
        severity = normalize_severity(m.group("level"))
        component = m.group("component")
        req_ctx = m.group("req_ctx") or ""
        message = m.group("message").strip()

        req_match = OPENSTACK_REQ_RE.search(req_ctx) or OPENSTACK_REQ_RE.search(message)
        trace_id = req_match.group(1) if req_match else None

        inst_match = OPENSTACK_INSTANCE_RE.search(message)
        entity_id = inst_match.group(1) if inst_match else None

        error_code: str | None = None
        status_match = OPENSTACK_STATUS_RE.search(message)
        if status_match:
            status_code = int(status_match.group(1))
            if status_code >= 500:
                severity = "ERROR"
                error_code = f"HTTP_{status_code}"
            elif status_code >= 400:
                if severity in {"DEBUG", "INFO"}:
                    severity = "WARN"
                error_code = f"HTTP_{status_code}"
        if error_code is None:
            error_code = extract_error_code(message)

        latency_ms: float | None = None
        time_match = OPENSTACK_TIME_RE.search(message)
        if time_match:
            # OpenStack WSGI request `time:` is measured in seconds -> convert to ms
            sec = _safe_float(time_match.group(1))
            if sec is not None:
                latency_ms = round(sec * 1000.0, 3)

        template_id, template_text = self.template_miner.mine(message)
        return NormalizedLogEvent(
            log_id=_make_log_id(case_id, line_num),
            case_id=case_id,
            timestamp=ts,
            service=service,
            component=component,
            severity=severity,
            error_code=error_code,
            template_id=template_id,
            template_text=template_text,
            raw_message=message,
            trace_id=trace_id,
            entity_id=entity_id,
            latency_ms=latency_ms,
            cpu_pct=None,
            mem_pct=None,
        )

    def _parse_hdfs(self, line: str, case_id: str, line_num: int) -> NormalizedLogEvent | None:
        m = HDFS_RE.match(line)
        if not m:
            return None

        date_str = m.group("date")
        time_str = m.group("time")
        ts = datetime(
            year=2000 + int(date_str[0:2]),
            month=int(date_str[2:4]),
            day=int(date_str[4:6]),
            hour=int(time_str[0:2]),
            minute=int(time_str[2:4]),
            second=int(time_str[4:6]),
            tzinfo=timezone.utc,
        )
        component = m.group("component")
        comp_lower = component.lower()
        if "datanode" in comp_lower or "fsdataset" in comp_lower or "blockreceiver" in comp_lower:
            service = "hdfs-datanode"
        elif "namesystem" in comp_lower or "namenode" in comp_lower:
            service = "hdfs-namenode"
        else:
            service = "hdfs-core"

        severity = normalize_severity(m.group("level"))
        message = m.group("message").strip()
        blk_match = HDFS_BLOCK_RE.search(message)
        entity_id = blk_match.group(1) if blk_match else None
        error_code = extract_error_code(message)

        template_id, template_text = self.template_miner.mine(message)
        return NormalizedLogEvent(
            log_id=_make_log_id(case_id, line_num),
            case_id=case_id,
            timestamp=ts,
            service=service,
            component=component,
            severity=severity,
            error_code=error_code,
            template_id=template_id,
            template_text=template_text,
            raw_message=message,
            trace_id=None,
            entity_id=entity_id,
            latency_ms=None,
            cpu_pct=None,
            mem_pct=None,
        )

    def _parse_bgl(self, line: str, case_id: str, line_num: int) -> NormalizedLogEvent | None:
        m = BGL_RE.match(line)
        if not m:
            return None

        # Never inspect `alert` flag (group 1) to prevent label leakage.
        epoch = int(m.group("epoch"))
        ts = datetime.fromtimestamp(epoch, tz=timezone.utc)
        subsystem = m.group("subsystem").lower()
        component = m.group("component").lower()
        service = f"bgl-{subsystem}-{component}"
        node = m.group("node")
        severity = normalize_severity(m.group("level"))
        message = m.group("message").strip()
        error_code = extract_error_code(message)

        template_id, template_text = self.template_miner.mine(message)
        return NormalizedLogEvent(
            log_id=_make_log_id(case_id, line_num),
            case_id=case_id,
            timestamp=ts,
            service=service,
            component=component,
            severity=severity,
            error_code=error_code,
            template_id=template_id,
            template_text=template_text,
            raw_message=message,
            trace_id=None,
            entity_id=node,
            latency_ms=None,
            cpu_pct=None,
            mem_pct=None,
        )

    def _parse_iso(self, line: str, case_id: str, line_num: int) -> NormalizedLogEvent | None:
        m = ISO_LOG_RE.match(line)
        if not m:
            return None

        ts = _parse_iso_timestamp(m.group("ts"))
        severity = normalize_severity(m.group("level"))
        rest = m.group("rest").strip()

        kv = dict(KV_PAIR_RE.findall(rest))
        service = kv.get("service") or kv.get("svc") or kv.get("app")
        message = rest
        if not service:
            # Handle format: `2026-12-07T10:00:00Z INFO api-gateway message...`
            parts = rest.split(None, 1)
            if parts and "=" not in parts[0]:
                service = parts[0].strip("[]():")
                message = parts[1].strip() if len(parts) > 1 else rest
            else:
                service = "unknown-service"

        component = kv.get("component") or service
        trace_id = kv.get("trace_id") or kv.get("req_id")
        entity_id = kv.get("entity_id") or kv.get("instance_id") or kv.get("block_id")
        error_code = kv.get("error_code") or extract_error_code(message)

        latency_ms = _safe_float(kv.get("latency_ms") or kv.get("duration_ms"))
        cpu_pct = _safe_float(kv.get("cpu_pct"))
        mem_pct = _safe_float(kv.get("mem_pct"))

        template_id, template_text = self.template_miner.mine(message)
        return NormalizedLogEvent(
            log_id=_make_log_id(case_id, line_num),
            case_id=case_id,
            timestamp=ts,
            service=service,
            component=component,
            severity=severity,
            error_code=error_code,
            template_id=template_id,
            template_text=template_text,
            raw_message=message,
            trace_id=trace_id,
            entity_id=entity_id,
            latency_ms=latency_ms,
            cpu_pct=cpu_pct,
            mem_pct=mem_pct,
        )

    def _parse_hadoop(
        self,
        line: str,
        case_id: str,
        line_num: int,
        source_path: Path | None = None,
    ) -> NormalizedLogEvent | None:
        m = HADOOP_RE.match(line)
        if not m:
            return None

        ts = _parse_hadoop_timestamp(m.group("ts"))
        severity = normalize_severity(m.group("level"))
        logger_component = m.group("component")
        message = m.group("message").strip()

        ctx_svc, ctx_comp, ctx_entity = resolve_hadoop_context(source_path)
        if ctx_svc is not None:
            service = ctx_svc
        elif "mrappmaster" in logger_component.lower() or "mrappmaster" in message.lower():
            service = "mr-appmaster"
        else:
            service = "mr-task-worker"

        component = ctx_comp or logger_component
        entity_id = ctx_entity
        if entity_id is None:
            app_match = HADOOP_APP_RE.search(message)
            if app_match:
                entity_id = app_match.group(1)
            else:
                att_match = HADOOP_JOB_OR_ATTEMPT_RE.search(message)
                if att_match:
                    entity_id = f"application_{att_match.group(1)}"

        error_code = extract_error_code(message)
        template_id, template_text = self.template_miner.mine(message)
        return NormalizedLogEvent(
            log_id=_make_log_id(case_id, line_num),
            case_id=case_id,
            timestamp=ts,
            service=service,
            component=component,
            severity=severity,
            error_code=error_code,
            template_id=template_id,
            template_text=template_text,
            raw_message=message,
            trace_id=None,
            entity_id=entity_id,
            latency_ms=None,
            cpu_pct=None,
            mem_pct=None,
        )

    def _parse_hadoop_continuation(
        self,
        line: str,
        case_id: str,
        line_num: int,
        source_path: Path | None = None,
    ) -> NormalizedLogEvent:
        """Handle multiline Java stack traces following a Hadoop Log4j entry."""
        ctx_svc, ctx_comp, ctx_entity = resolve_hadoop_context(source_path)
        ts = self._last_timestamp or datetime(1970, 1, 1, tzinfo=timezone.utc)
        if self._last_severity in {"ERROR", "FATAL"}:
            severity: SeverityLevel = "ERROR"
        else:
            severity = infer_severity_from_message(line, default=self._last_severity)

        service = ctx_svc or self._last_service or "mr-task-worker"
        component = ctx_comp or self._last_component or "unknown"
        entity_id = ctx_entity or self._last_entity_id
        if entity_id is None:
            app_match = HADOOP_APP_RE.search(line)
            if app_match:
                entity_id = app_match.group(1)

        template_id, template_text = self.template_miner.mine(line)
        return NormalizedLogEvent(
            log_id=_make_log_id(case_id, line_num),
            case_id=case_id,
            timestamp=ts,
            service=service,
            component=component,
            severity=severity,
            error_code=extract_error_code(line),
            template_id=template_id,
            template_text=template_text,
            raw_message=line,
            trace_id=None,
            entity_id=entity_id,
            latency_ms=None,
            cpu_pct=None,
            mem_pct=None,
        )

    def _parse_fallback(self, line: str, case_id: str, line_num: int) -> NormalizedLogEvent:
        if JAVA_STACKTRACE_RE.match(line) and self._last_severity in {"ERROR", "FATAL"}:
            severity: SeverityLevel = "ERROR"
        else:
            severity = infer_severity_from_message(line, default="INFO")
        template_id, template_text = self.template_miner.mine(line)
        ts = self._last_timestamp or datetime(1970, 1, 1, tzinfo=timezone.utc)
        return NormalizedLogEvent(
            log_id=_make_log_id(case_id, line_num),
            case_id=case_id,
            timestamp=ts,
            service=self._last_service if JAVA_STACKTRACE_RE.match(line) and self._last_service else "unknown-service",
            component=self._last_component if JAVA_STACKTRACE_RE.match(line) and self._last_component else "unknown",
            severity=severity,
            error_code=extract_error_code(line),
            template_id=template_id,
            template_text=template_text,
            raw_message=line,
            trace_id=None,
            entity_id=self._last_entity_id if JAVA_STACKTRACE_RE.match(line) else None,
            latency_ms=None,
            cpu_pct=None,
            mem_pct=None,
        )
