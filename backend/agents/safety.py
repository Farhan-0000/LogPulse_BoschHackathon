"""Mandatory Deterministic SafetyValidator Guardrail (Post-Advisor Gate).

Enforces four non-negotiable deterministic rules on every `RemediationAction`:
1. 100% SQLite `log_id` citation verification (strips hallucinated IDs; attaches verified fallback).
2. Strict action allowlist & forbidden destructive command blocking (`BLOCKED`).
3. Tier-0 stateful blast-radius, `rollback_version`, and `< safety_confidence_clamp` clamping
   (`CLAMPED_HUMAN_APPROVAL`).
4. Per-`(case_id, service)` restart anti-flapping cooldown (`RESTART_COOLDOWN_MINUTES`).
"""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Iterable

import yaml

from backend.config import Settings, get_settings
from backend.ingest.store import LogPulseStore
from backend.schemas import RemediationAction, SafetyStatus

logger = logging.getLogger(__name__)

ALLOWED_ACTION_TYPES: frozenset[str] = frozenset(
    {
        "graceful_restart",
        "scale_replicas",
        "flush_queue_or_pool",
        "trip_circuit_breaker",
        "rollback_version",
        "cordon_and_drain",
        "inspect_only",
    }
)

FORBIDDEN_COMMAND_TOKENS: tuple[str, ...] = (
    "rm -rf",
    "drop database",
    "drop table",
    "mkfs",
    "kill -9 1",
    "format ",
    "shutdown",
)

DEFAULT_TIER0_SERVICES: frozenset[str] = frozenset(
    {
        "postgres-state-db",
        "redis-session-cache",
        "redis",
    }
)


class SafetyValidator:
    """Deterministic post-Advisor safety and grounding guardrail."""

    def __init__(
        self,
        settings: Settings | None = None,
        store: LogPulseStore | None = None,
        topology_path: Path | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.store = store
        self.tier0_services: frozenset[str] = self._load_tier0_services(
            topology_path or self.settings.topology_path
        )
        # Per-(case_id, service) last approved restart window_index (no cross-case leakage)
        self._restart_history: dict[tuple[str, str], int] = {}
        self._lock = threading.Lock()

    @staticmethod
    def _load_tier0_services(path: Path) -> frozenset[str]:
        tier0 = set(DEFAULT_TIER0_SERVICES)
        if path.exists():
            try:
                raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
                for svc, meta in (raw.get("services", {}) or {}).items():
                    if isinstance(meta, dict) and int(meta.get("tier", 2)) == 0:
                        tier0.add(str(svc))
            except Exception as exc:
                logger.warning("Could not load tier-0 metadata from %s: %s", path, exc)
        return frozenset(tier0)

    def reset_cooldowns(self, case_id: str | None = None) -> None:
        """Clear restart cooldown state (for a specific case or globally)."""
        with self._lock:
            if case_id is None:
                self._restart_history.clear()
            else:
                self._restart_history = {
                    k: v for k, v in self._restart_history.items() if k[0] != case_id
                }

    def validate(
        self,
        case_id: str,
        window_index: int,
        actions: list[RemediationAction],
        fallback_log_ids: Iterable[str] = (),
        confidence_clamp: float | None = None,
        restart_cooldown_minutes: int | None = None,
        record_execution: bool = True,
    ) -> tuple[list[RemediationAction], dict[str, int]]:
        """Validate, verify citations, and clamp/block actions deterministically."""
        clamp_thr = (
            self.settings.safety_confidence_clamp if confidence_clamp is None else float(confidence_clamp)
        )
        cooldown_min = (
            self.settings.restart_cooldown_minutes
            if restart_cooldown_minutes is None
            else int(restart_cooldown_minutes)
        )

        # Pre-verify all candidate log IDs (action citations + window fallback IDs) in one SQLite call
        fallback_list = list(dict.fromkeys(str(i) for i in fallback_log_ids if i))
        all_candidate_ids: set[str] = set(fallback_list)
        for act in actions:
            all_candidate_ids.update(act.cited_log_ids)

        if self.store is not None and all_candidate_ids:
            verified_pool = self.store.verify_log_ids(case_id, all_candidate_ids)
        else:
            verified_pool = all_candidate_ids

        verified_fallbacks = [lid for lid in fallback_list if lid in verified_pool][:4]

        validated: list[RemediationAction] = []
        stats = {"approved": 0, "clamped": 0, "blocked": 0, "stripped_citations": 0}

        for act in actions:
            # Rule 1: 100% SQLite log_id citation verification
            clean_citations = [lid for lid in act.cited_log_ids if lid in verified_pool]
            stripped = len(act.cited_log_ids) - len(clean_citations)
            stats["stripped_citations"] += stripped
            if not clean_citations and verified_fallbacks:
                clean_citations = list(verified_fallbacks)

            status: SafetyStatus = "APPROVED"
            reasons: list[str] = []
            if stripped > 0:
                reasons.append(f"stripped {stripped} unverified log_id citation(s)")

            # Rule 2: Action allowlist + forbidden destructive tokens -> BLOCKED
            cmd_blob = f"{act.command_hint} {act.title} {act.action_type}".lower()
            matched_forbidden = [tok for tok in FORBIDDEN_COMMAND_TOKENS if tok in cmd_blob]
            if matched_forbidden:
                status = "BLOCKED"
                reasons.append(f"forbidden destructive token(s) detected: {', '.join(matched_forbidden)}")
            elif act.action_type not in ALLOWED_ACTION_TYPES:
                status = "BLOCKED"
                reasons.append(f"action_type '{act.action_type}' is not in deterministic allowlist")

            # Rule 3: Tier-0 stateful blast-radius, rollback_version, or low confidence -> CLAMPED
            if status != "BLOCKED":
                is_mutating = act.action_type != "inspect_only"
                if is_mutating and act.target_service in self.tier0_services:
                    status = "CLAMPED_HUMAN_APPROVAL"
                    reasons.append(
                        f"Tier-0 stateful service '{act.target_service}' mutation requires human approval"
                    )
                if act.action_type == "rollback_version":
                    status = "CLAMPED_HUMAN_APPROVAL"
                    reasons.append("version rollback requires human approval")
                if act.confidence < clamp_thr and is_mutating:
                    status = "CLAMPED_HUMAN_APPROVAL"
                    reasons.append(
                        f"confidence {act.confidence:.2f} below safety clamp threshold {clamp_thr:.2f}"
                    )

            # Rule 4: Per-(case_id, service) restart anti-flapping cooldown
            if status != "BLOCKED" and act.action_type == "graceful_restart":
                cooldown_key = (case_id, act.target_service)
                with self._lock:
                    prev_win = self._restart_history.get(cooldown_key)
                    if prev_win is not None and 0 < (window_index - prev_win) < cooldown_min:
                        status = "CLAMPED_HUMAN_APPROVAL"
                        elapsed = window_index - prev_win
                        reasons.append(
                            f"restart cooldown active on '{act.target_service}' "
                            f"({elapsed}m < {cooldown_min}m anti-flapping window)"
                        )
                    elif status == "APPROVED" and record_execution:
                        self._restart_history[cooldown_key] = window_index

            if status == "APPROVED":
                stats["approved"] += 1
                reason_text = (
                    "Passed allowlist, blast-radius, cooldown, and citation checks"
                    if not reasons
                    else f"Approved ({'; '.join(reasons)})"
                )
            elif status == "CLAMPED_HUMAN_APPROVAL":
                stats["clamped"] += 1
                reason_text = "; ".join(reasons)
            else:
                stats["blocked"] += 1
                reason_text = "; ".join(reasons)

            validated.append(
                act.model_copy(
                    update={
                        "cited_log_ids": clean_citations,
                        "safety_status": status,
                        "safety_reason": reason_text,
                    }
                )
            )

        return validated, stats
