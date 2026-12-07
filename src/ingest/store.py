"""SQLite WAL + In-Memory indexed event store for zero-daemon persistence and citation checks."""

from __future__ import annotations

from pathlib import Path
import sqlite3
from src.schemas import NormalizedLogEvent


class LogPulseStore:
    """Lightweight dual in-memory + SQLite WAL store supporting instant log_id verification."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._events_by_id: dict[str, NormalizedLogEvent] = {}
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS normalized_logs (
                    scenario_id TEXT NOT NULL,
                    log_id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    service TEXT NOT NULL,
                    component TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    error_code TEXT,
                    template_id TEXT NOT NULL,
                    template_text TEXT NOT NULL,
                    raw_message TEXT NOT NULL,
                    trace_id TEXT,
                    latency_ms REAL,
                    cpu_pct REAL,
                    mem_pct REAL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_logs_scenario_svc ON normalized_logs(scenario_id, service);"
            )

    def index_scenario_events(self, scenario_id: str, events: list[NormalizedLogEvent]) -> None:
        for ev in events:
            self._events_by_id[ev.log_id] = ev

        rows = [
            (
                scenario_id,
                ev.log_id,
                ev.timestamp.isoformat(),
                ev.service,
                ev.component,
                ev.severity,
                ev.error_code,
                ev.template_id,
                ev.template_text,
                ev.raw_message,
                ev.trace_id,
                ev.latency_ms,
                ev.cpu_pct,
                ev.mem_pct,
            )
            for ev in events
        ]
        with self._connect() as conn:
            conn.execute("DELETE FROM normalized_logs WHERE scenario_id = ?", (scenario_id,))
            conn.executemany(
                """
                INSERT OR REPLACE INTO normalized_logs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )

    def verify_log_ids(self, candidate_ids: list[str]) -> list[str]:
        """Return only log_ids verified to exist in the current store (zero hallucinated citations)."""
        return [lid for lid in candidate_ids if lid in self._events_by_id]

    def get_event(self, log_id: str) -> NormalizedLogEvent | None:
        return self._events_by_id.get(log_id)

    def search_logs(self, scenario_id: str, keyword: str, limit: int = 8) -> list[NormalizedLogEvent]:
        pattern = f"%{keyword}%"
        with self._connect() as conn:
            cur = conn.execute(
                """
                SELECT log_id FROM normalized_logs
                WHERE scenario_id = ? AND (raw_message LIKE ? OR service LIKE ? OR severity LIKE ?)
                ORDER BY timestamp DESC LIMIT ?
                """,
                (scenario_id, pattern, pattern, pattern, limit),
            )
            ids = [row[0] for row in cur.fetchall()]
        return [self._events_by_id[i] for i in ids if i in self._events_by_id]
