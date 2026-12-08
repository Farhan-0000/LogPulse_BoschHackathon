"""SQLite WAL persistence store for LogPulse cases, normalized logs, service edges, and telemetry windows."""

from __future__ import annotations

import json
import math
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator

import pandas as pd

from backend.schemas import CaseSummary, NormalizedLogEvent, TelemetryWindow

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS cases (
    case_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    kind TEXT NOT NULL,
    dataset_source TEXT NOT NULL,
    description TEXT NOT NULL,
    total_windows INTEGER NOT NULL,
    services_json TEXT NOT NULL,
    failure_window_index INTEGER,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS normalized_logs (
    log_id TEXT PRIMARY KEY,
    case_id TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    service TEXT NOT NULL,
    component TEXT NOT NULL,
    severity TEXT NOT NULL,
    error_code TEXT,
    template_id TEXT NOT NULL,
    template_text TEXT NOT NULL,
    raw_message TEXT NOT NULL,
    trace_id TEXT,
    entity_id TEXT,
    latency_ms REAL,
    cpu_pct REAL,
    mem_pct REAL
);

CREATE INDEX IF NOT EXISTS idx_logs_case_svc_sev_ts
    ON normalized_logs (case_id, service, severity, timestamp);

CREATE INDEX IF NOT EXISTS idx_logs_case_template
    ON normalized_logs (case_id, template_id);

CREATE INDEX IF NOT EXISTS idx_logs_case_ts
    ON normalized_logs (case_id, timestamp);

CREATE TABLE IF NOT EXISTS service_edges (
    case_id TEXT NOT NULL,
    source_service TEXT NOT NULL,
    target_service TEXT NOT NULL,
    call_count INTEGER NOT NULL,
    error_count INTEGER NOT NULL,
    mean_latency_ms REAL,
    edge_source TEXT NOT NULL,
    PRIMARY KEY (case_id, source_service, target_service, edge_source)
);

CREATE INDEX IF NOT EXISTS idx_edges_case
    ON service_edges (case_id);

CREATE TABLE IF NOT EXISTS telemetry_windows (
    case_id TEXT NOT NULL,
    window_index INTEGER NOT NULL,
    window_start TEXT NOT NULL,
    window_end TEXT NOT NULL,
    service TEXT NOT NULL,
    log_volume INTEGER NOT NULL,
    error_count INTEGER NOT NULL,
    warn_count INTEGER NOT NULL,
    timeout_or_restart_count INTEGER NOT NULL,
    error_rate REAL NOT NULL,
    warn_rate REAL NOT NULL,
    p95_latency_ms REAL,
    cpu_mean_pct REAL,
    mem_mean_pct REAL,
    template_entropy REAL NOT NULL,
    unseen_template_count INTEGER NOT NULL,
    heartbeat_missing INTEGER NOT NULL,
    consecutive_silent_mins INTEGER NOT NULL,
    sample_log_ids_json TEXT NOT NULL,
    PRIMARY KEY (case_id, window_index, service)
);

CREATE INDEX IF NOT EXISTS idx_windows_case_svc_idx
    ON telemetry_windows (case_id, service, window_index);
"""


def _to_iso_utc(val: Any) -> str:
    if isinstance(val, str):
        return val
    ts = pd.Timestamp(val)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    else:
        ts = ts.tz_convert("UTC")
    return ts.isoformat().replace("+00:00", "Z")


def _clean_float(val: Any) -> float | None:
    if val is None or pd.isna(val):
        return None
    f = float(val)
    return None if math.isnan(f) else f


def _clean_str(val: Any) -> str | None:
    if val is None or pd.isna(val):
        return None
    s = str(val)
    return s if s != "" else None


class LogPulseStore:
    """Thread-safe SQLite WAL store backing API queries, citation checks, and playback."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA temp_store=MEMORY;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self.connect() as conn:
            conn.executescript(SCHEMA_SQL)

    def upsert_case(self, summary: CaseSummary) -> None:
        now_iso = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO cases (
                    case_id, title, kind, dataset_source, description,
                    total_windows, services_json, failure_window_index, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(case_id) DO UPDATE SET
                    title=excluded.title,
                    kind=excluded.kind,
                    dataset_source=excluded.dataset_source,
                    description=excluded.description,
                    total_windows=excluded.total_windows,
                    services_json=excluded.services_json,
                    failure_window_index=excluded.failure_window_index,
                    updated_at=excluded.updated_at
                """,
                (
                    summary.case_id,
                    summary.title,
                    summary.kind,
                    summary.dataset_source,
                    summary.description,
                    summary.total_windows,
                    json.dumps(summary.services),
                    summary.failure_window_index,
                    now_iso,
                ),
            )

    def replace_case_data(
        self,
        summary: CaseSummary,
        logs_df: pd.DataFrame,
        windows_df: pd.DataFrame,
        edges_df: pd.DataFrame | None = None,
    ) -> None:
        """Atomically replace a case's metadata, normalized logs, telemetry windows, and edges."""
        now_iso = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        with self.connect() as conn:
            conn.execute("DELETE FROM normalized_logs WHERE case_id = ?", (summary.case_id,))
            conn.execute("DELETE FROM telemetry_windows WHERE case_id = ?", (summary.case_id,))
            conn.execute("DELETE FROM service_edges WHERE case_id = ?", (summary.case_id,))

            conn.execute(
                """
                INSERT INTO cases (
                    case_id, title, kind, dataset_source, description,
                    total_windows, services_json, failure_window_index, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(case_id) DO UPDATE SET
                    title=excluded.title,
                    kind=excluded.kind,
                    dataset_source=excluded.dataset_source,
                    description=excluded.description,
                    total_windows=excluded.total_windows,
                    services_json=excluded.services_json,
                    failure_window_index=excluded.failure_window_index,
                    updated_at=excluded.updated_at
                """,
                (
                    summary.case_id,
                    summary.title,
                    summary.kind,
                    summary.dataset_source,
                    summary.description,
                    summary.total_windows,
                    json.dumps(summary.services),
                    summary.failure_window_index,
                    now_iso,
                ),
            )

            if not logs_df.empty:
                dedup_logs = logs_df.drop_duplicates(subset=["log_id"], keep="first")
                log_rows = [
                    (
                        str(r.log_id),
                        summary.case_id,
                        _to_iso_utc(r.timestamp),
                        str(r.service),
                        str(r.component),
                        str(r.severity),
                        _clean_str(r.error_code),
                        str(r.template_id),
                        str(r.template_text),
                        str(r.raw_message),
                        _clean_str(r.trace_id),
                        _clean_str(r.entity_id),
                        _clean_float(r.latency_ms),
                        _clean_float(r.cpu_pct),
                        _clean_float(r.mem_pct),
                    )
                    for r in dedup_logs.itertuples(index=False)
                ]
                conn.executemany(
                    """
                    INSERT OR REPLACE INTO normalized_logs (
                        log_id, case_id, timestamp, service, component, severity,
                        error_code, template_id, template_text, raw_message,
                        trace_id, entity_id, latency_ms, cpu_pct, mem_pct
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    log_rows,
                )

            if not windows_df.empty:
                win_rows = []
                for r in windows_df.itertuples(index=False):
                    s_ids = r.sample_log_ids
                    s_ids_json = s_ids if isinstance(s_ids, str) else json.dumps(list(s_ids))
                    win_rows.append(
                        (
                            summary.case_id,
                            int(r.window_index),
                            _to_iso_utc(r.window_start),
                            _to_iso_utc(r.window_end),
                            str(r.service),
                            int(r.log_volume),
                            int(r.error_count),
                            int(r.warn_count),
                            int(r.timeout_or_restart_count),
                            float(r.error_rate),
                            float(r.warn_rate),
                            _clean_float(r.p95_latency_ms),
                            _clean_float(r.cpu_mean_pct),
                            _clean_float(r.mem_mean_pct),
                            float(r.template_entropy),
                            int(r.unseen_template_count),
                            1 if bool(r.heartbeat_missing) else 0,
                            int(r.consecutive_silent_mins),
                            s_ids_json,
                        )
                    )
                conn.executemany(
                    """
                    INSERT OR REPLACE INTO telemetry_windows (
                        case_id, window_index, window_start, window_end, service,
                        log_volume, error_count, warn_count, timeout_or_restart_count,
                        error_rate, warn_rate, p95_latency_ms, cpu_mean_pct, mem_mean_pct,
                        template_entropy, unseen_template_count, heartbeat_missing,
                        consecutive_silent_mins, sample_log_ids_json
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    win_rows,
                )

            if edges_df is not None and not edges_df.empty:
                edge_rows = [
                    (
                        summary.case_id,
                        str(r.source_service),
                        str(r.target_service),
                        int(r.call_count),
                        int(r.error_count),
                        _clean_float(r.mean_latency_ms),
                        str(getattr(r, "edge_source", "trace")),
                    )
                    for r in edges_df.itertuples(index=False)
                ]
                conn.executemany(
                    """
                    INSERT OR REPLACE INTO service_edges (
                        case_id, source_service, target_service,
                        call_count, error_count, mean_latency_ms, edge_source
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    edge_rows,
                )

    def has_case(self, case_id: str) -> bool:
        with self.connect() as conn:
            row = conn.execute("SELECT 1 FROM cases WHERE case_id = ?", (case_id,)).fetchone()
            return row is not None

    def get_case(self, case_id: str) -> CaseSummary | None:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM cases WHERE case_id = ?", (case_id,)).fetchone()
            if row is None:
                return None
            return CaseSummary(
                case_id=row["case_id"],
                title=row["title"],
                kind=row["kind"],
                dataset_source=row["dataset_source"],
                description=row["description"],
                total_windows=int(row["total_windows"]),
                services=json.loads(row["services_json"]),
                failure_window_index=row["failure_window_index"],
            )

    def list_cases(self) -> list[CaseSummary]:
        with self.connect() as conn:
            rows = conn.execute("SELECT * FROM cases ORDER BY kind, case_id").fetchall()
            return [
                CaseSummary(
                    case_id=r["case_id"],
                    title=r["title"],
                    kind=r["kind"],
                    dataset_source=r["dataset_source"],
                    description=r["description"],
                    total_windows=int(r["total_windows"]),
                    services=json.loads(r["services_json"]),
                    failure_window_index=r["failure_window_index"],
                )
                for r in rows
            ]

    def verify_log_ids(self, case_id: str, ids: Iterable[str]) -> set[str]:
        """Return the subset of `ids` that genuinely exist in `normalized_logs` for `case_id`."""
        unique_ids = list({str(i) for i in ids if i})
        if not unique_ids:
            return set()
        found: set[str] = set()
        batch_size = 500
        with self.connect() as conn:
            for start in range(0, len(unique_ids), batch_size):
                batch = unique_ids[start : start + batch_size]
                placeholders = ",".join("?" for _ in batch)
                sql = f"SELECT log_id FROM normalized_logs WHERE case_id = ? AND log_id IN ({placeholders})"
                rows = conn.execute(sql, [case_id, *batch]).fetchall()
                found.update(str(r["log_id"]) for r in rows)
        return found

    def search_logs(
        self,
        case_id: str,
        service: str | None = None,
        severity: str | None = None,
        template_id: str | None = None,
        q: str | None = None,
        window_start: datetime | str | None = None,
        window_end: datetime | str | None = None,
        limit: int = 100,
    ) -> tuple[int, list[NormalizedLogEvent]]:
        """Indexed search across normalized logs returning `(total_matches, matching_events)`."""
        clauses = ["case_id = ?"]
        params: list[Any] = [case_id]

        if service:
            clauses.append("service = ?")
            params.append(service)
        if severity:
            clauses.append("severity = ?")
            params.append(severity.upper())
        if template_id:
            clauses.append("template_id = ?")
            params.append(template_id)
        if window_start is not None:
            clauses.append("timestamp >= ?")
            params.append(_to_iso_utc(window_start))
        if window_end is not None:
            clauses.append("timestamp < ?")
            params.append(_to_iso_utc(window_end))
        if q:
            clauses.append("(raw_message LIKE ? OR template_text LIKE ? OR COALESCE(error_code, '') LIKE ?)")
            pattern = f"%{q}%"
            params.extend([pattern, pattern, pattern])

        where_sql = " AND ".join(clauses)
        with self.connect() as conn:
            total = int(
                conn.execute(f"SELECT COUNT(*) AS cnt FROM normalized_logs WHERE {where_sql}", params).fetchone()["cnt"]
            )
            rows = conn.execute(
                f"SELECT * FROM normalized_logs WHERE {where_sql} ORDER BY timestamp DESC LIMIT ?",
                [*params, int(limit)],
            ).fetchall()

        events = [self._row_to_event(r) for r in rows]
        return total, events

    @staticmethod
    def _row_to_event(r: sqlite3.Row) -> NormalizedLogEvent:
        return NormalizedLogEvent(
            log_id=r["log_id"],
            case_id=r["case_id"],
            timestamp=datetime.fromisoformat(r["timestamp"].replace("Z", "+00:00")),
            service=r["service"],
            component=r["component"],
            severity=r["severity"],
            error_code=r["error_code"],
            template_id=r["template_id"],
            template_text=r["template_text"],
            raw_message=r["raw_message"],
            trace_id=r["trace_id"],
            entity_id=r["entity_id"],
            latency_ms=r["latency_ms"],
            cpu_pct=r["cpu_pct"],
            mem_pct=r["mem_pct"],
        )

    def get_logs_by_ids(self, case_id: str, ids: Iterable[str]) -> list[NormalizedLogEvent]:
        """Fetch exact `NormalizedLogEvent` records for a set of cited `log_id`s."""
        unique_ids = list(dict.fromkeys(str(i).strip() for i in ids if i and str(i).strip()))
        if not unique_ids:
            return []
        found: list[NormalizedLogEvent] = []
        batch_size = 500
        with self.connect() as conn:
            for start in range(0, len(unique_ids), batch_size):
                batch = unique_ids[start : start + batch_size]
                placeholders = ",".join("?" for _ in batch)
                sql = (
                    f"SELECT * FROM normalized_logs WHERE case_id = ? AND log_id IN ({placeholders}) "
                    "ORDER BY timestamp ASC"
                )
                rows = conn.execute(sql, [case_id, *batch]).fetchall()
                found.extend(self._row_to_event(r) for r in rows)
        return found

    def get_top_templates(
        self,
        case_id: str,
        service: str | None = None,
        severity: str | None = None,
        template_id: str | None = None,
        q: str | None = None,
        window_start: datetime | str | None = None,
        window_end: datetime | str | None = None,
        limit: int = 8,
    ) -> list[dict[str, Any]]:
        """Return top Drain3 templates and counts matching the current log search filter."""
        clauses = ["case_id = ?"]
        params: list[Any] = [case_id]
        if service:
            clauses.append("service = ?")
            params.append(service)
        if severity:
            clauses.append("severity = ?")
            params.append(severity.upper())
        if template_id:
            clauses.append("template_id = ?")
            params.append(template_id)
        if window_start is not None:
            clauses.append("timestamp >= ?")
            params.append(_to_iso_utc(window_start))
        if window_end is not None:
            clauses.append("timestamp < ?")
            params.append(_to_iso_utc(window_end))
        if q:
            clauses.append("(raw_message LIKE ? OR template_text LIKE ? OR COALESCE(error_code, '') LIKE ?)")
            pattern = f"%{q}%"
            params.extend([pattern, pattern, pattern])

        where_sql = " AND ".join(clauses)
        with self.connect() as conn:
            rows = conn.execute(
                f"""
                SELECT template_id, MIN(template_text) AS template_text, COUNT(*) AS cnt
                FROM normalized_logs
                WHERE {where_sql}
                GROUP BY template_id
                ORDER BY cnt DESC
                LIMIT ?
                """,
                [*params, int(limit)],
            ).fetchall()
        return [
            {"template_id": r["template_id"], "template_text": r["template_text"], "count": int(r["cnt"])}
            for r in rows
        ]

    def get_telemetry_windows(
        self,
        case_id: str,
        service: str | None = None,
        max_window_index: int | None = None,
    ) -> list[TelemetryWindow]:
        """Fetch telemetry windows for a case ordered by `(window_index, service)`."""
        clauses = ["case_id = ?"]
        params: list[Any] = [case_id]
        if service:
            clauses.append("service = ?")
            params.append(service)
        if max_window_index is not None:
            clauses.append("window_index <= ?")
            params.append(int(max_window_index))

        where_sql = " AND ".join(clauses)
        with self.connect() as conn:
            rows = conn.execute(
                f"SELECT * FROM telemetry_windows WHERE {where_sql} ORDER BY window_index ASC, service ASC",
                params,
            ).fetchall()

        return [
            TelemetryWindow(
                window_index=int(r["window_index"]),
                window_start=datetime.fromisoformat(r["window_start"].replace("Z", "+00:00")),
                window_end=datetime.fromisoformat(r["window_end"].replace("Z", "+00:00")),
                service=r["service"],
                log_volume=int(r["log_volume"]),
                error_count=int(r["error_count"]),
                warn_count=int(r["warn_count"]),
                timeout_or_restart_count=int(r["timeout_or_restart_count"]),
                error_rate=float(r["error_rate"]),
                warn_rate=float(r["warn_rate"]),
                p95_latency_ms=r["p95_latency_ms"],
                cpu_mean_pct=r["cpu_mean_pct"],
                mem_mean_pct=r["mem_mean_pct"],
                template_entropy=float(r["template_entropy"]),
                unseen_template_count=int(r["unseen_template_count"]),
                heartbeat_missing=bool(r["heartbeat_missing"]),
                consecutive_silent_mins=int(r["consecutive_silent_mins"]),
                sample_log_ids=json.loads(r["sample_log_ids_json"]),
            )
            for r in rows
        ]

    def get_service_edges(self, case_id: str) -> list[dict[str, Any]]:
        """Fetch trace/topology service edges for a case."""
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT source_service, target_service, call_count, error_count, mean_latency_ms, edge_source
                FROM service_edges
                WHERE case_id = ?
                ORDER BY call_count DESC
                """,
                (case_id,),
            ).fetchall()
        return [dict(r) for r in rows]
