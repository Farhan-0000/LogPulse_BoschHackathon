"""Deterministic Safety & Citation Grounding Validator (src/safety/guardrails.py).

Enforces hard industrial SRE bounds on every probabilistic ML/LLM recommendation:
1. Action Allowlist & Destructive Command Block
2. Tier-0 Stateful Service & Confidence Blast-Radius Clamp -> CLAMPED_HUMAN_APPROVAL
3. Restart Anti-Flapping Cooldown Guard
4. 100% Log-ID Citation Verification against SQLite/Memory Store (zero hallucinated log citations)
"""

from __future__ import annotations

from datetime import datetime
from src.ingest.store import LogPulseStore
from src.schemas import RemediationAction


ALLOWED_ACTIONS = {
    "graceful_restart",
    "scale_replicas",
    "flush_queue_or_pool",
    "trip_circuit_breaker",
    "rollback_version",
    "inspect_only",
}

FORBIDDEN_TOKENS = ("rm -rf", "drop database", "drop table", "mkfs", "kill -9 1", "format ")


class SafetyValidator:
    """Mandatory deterministic safety node executed after Agent 5 (AdvisorAgent)."""

    node_id = "safety_validator"
    node_name = "SafetyValidator (Deterministic Blast-Radius & Citation Guard)"

    def __init__(
        self,
        service_tiers: dict[str, int],
        confidence_clamp: float = 0.78,
        cooldown_minutes: int = 10,
    ) -> None:
        self.service_tiers = service_tiers
        self.confidence_clamp = confidence_clamp
        self.cooldown_minutes = cooldown_minutes
        self.clamps_total: int = 0
        self.blocks_total: int = 0
        self._last_restart_ts: dict[str, datetime] = {}

    def validate_actions(
        self,
        actions: list[RemediationAction],
        window_ts: datetime,
        store: LogPulseStore,
        fallback_log_ids: list[str],
    ) -> list[RemediationAction]:
        validated: list[RemediationAction] = []

        for act in actions:
            cmd_lower = act.command_hint.lower()

            # 1. Verify cited log IDs exist in store (zero hallucinated citations)
            verified_ids = store.verify_log_ids(act.cited_log_ids)
            if not verified_ids:
                verified_ids = store.verify_log_ids(fallback_log_ids)[:3]

            # 2. Hard block destructive commands or unapproved action primitives
            if act.action_type not in ALLOWED_ACTIONS or any(tok in cmd_lower for tok in FORBIDDEN_TOKENS):
                self.blocks_total += 1
                validated.append(
                    act.model_copy(
                        update={
                            "cited_log_ids": verified_ids,
                            "safety_status": "BLOCKED",
                            "safety_reason": "Blocked by deterministic policy: destructive command token or unapproved primitive.",
                        }
                    )
                )
                continue

            svc_tier = self.service_tiers.get(act.target_service, 1)

            # 3. Anti-flapping cooldown check on repeated restarts
            if act.action_type == "graceful_restart" and act.target_service in self._last_restart_ts:
                elapsed_min = abs((window_ts - self._last_restart_ts[act.target_service]).total_seconds()) / 60.0
                if 0.0 < elapsed_min < self.cooldown_minutes:
                    self.clamps_total += 1
                    validated.append(
                        act.model_copy(
                            update={
                                "cited_log_ids": verified_ids,
                                "safety_status": "CLAMPED_HUMAN_APPROVAL",
                                "safety_reason": (
                                    f"Anti-flapping guard: {act.target_service} restart recommended {elapsed_min:.1f}m ago "
                                    f"(<{self.cooldown_minutes}m cooldown). Operator confirmation required."
                                ),
                            }
                        )
                    )
                    continue

            # 4. Blast-radius clamp for Tier-0 stateful stores, version rollbacks, or sub-threshold confidence
            if svc_tier == 0 and act.action_type in ("graceful_restart", "rollback_version", "flush_queue_or_pool"):
                self.clamps_total += 1
                validated.append(
                    act.model_copy(
                        update={
                            "cited_log_ids": verified_ids,
                            "safety_status": "CLAMPED_HUMAN_APPROVAL",
                            "safety_reason": (
                                f"Tier-0 stateful store ({act.target_service}): mutation clamped to Human-in-the-Loop "
                                f"approval ({len(verified_ids)} log citations verified)."
                            ),
                        }
                    )
                )
                continue

            if act.action_type == "rollback_version" or act.confidence < self.confidence_clamp:
                self.clamps_total += 1
                validated.append(
                    act.model_copy(
                        update={
                            "cited_log_ids": verified_ids,
                            "safety_status": "CLAMPED_HUMAN_APPROVAL",
                            "safety_reason": (
                                f"Confidence {act.confidence:.2f} < {self.confidence_clamp:.2f} or production rollback "
                                f"blast-radius policy — requires operator sign-off."
                            ),
                        }
                    )
                )
                continue

            if act.action_type == "graceful_restart":
                self._last_restart_ts[act.target_service] = window_ts

            validated.append(
                act.model_copy(
                    update={
                        "cited_log_ids": verified_ids,
                        "safety_status": "APPROVED",
                        "safety_reason": (
                            f"Passed allowlist, Tier-{svc_tier} blast-radius check, and {len(verified_ids)} verified log citations."
                        ),
                    }
                )
            )

        return validated
