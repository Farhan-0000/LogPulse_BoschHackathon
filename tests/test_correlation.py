"""Dataset-free unit tests for Agent 3 (CorrelationAgent): RCA ranking, explainability, edge labels."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from backend.agents.correlation import CorrelationAgent
from backend.schemas import AnomalyFinding

SERVICES = ["postgres-state-db", "nova-compute", "api-gateway", "auth-keycloak"]
T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)


def _windows(n: int = 26) -> pd.DataFrame:
    rows = [
        {
            "window_index": w,
            "service": s,
            "window_start": T0 + timedelta(minutes=w),
            "error_rate": 0.0,
            "p95_latency_ms": 100.0,
            "cpu_mean_pct": 30.0,
            "mem_mean_pct": 40.0,
            "heartbeat_missing": False,
        }
        for w in range(n)
        for s in SERVICES
    ]
    return pd.DataFrame(rows)


def _finding(w: int, svc: str, score: float, cat: str = "ERROR_SPIKE") -> AnomalyFinding:
    return AnomalyFinding(
        window_index=w,
        service=svc,
        anomaly_score=score,
        is_anomalous=score >= 0.5,
        category=cat,  # type: ignore[arg-type]
        summary=f"{svc} {score}",
    )


def _cascade_findings() -> list[AnomalyFinding]:
    """DB fails at w20, nova-compute at w21, api-gateway at w22."""
    base = {(w, s): _finding(w, s, 0.05, "NORMAL") for w in range(26) for s in SERVICES}
    for w, s, sc in [
        (20, "postgres-state-db", 0.90),
        (21, "postgres-state-db", 0.95),
        (21, "nova-compute", 0.80),
        (22, "nova-compute", 0.85),
        (22, "api-gateway", 0.70),
        (23, "api-gateway", 0.75),
        (23, "nova-compute", 0.80),
        (23, "postgres-state-db", 0.95),
    ]:
        base[(w, s)] = _finding(w, s, sc)
    return list(base.values())


@pytest.fixture(scope="module")
def result():
    return CorrelationAgent().correlate(_windows(), _cascade_findings(), current_window_index=23)


def test_root_cause_and_path(result) -> None:
    assert result.root_cause_service == "postgres-state-db"
    assert result.propagation_path == ["postgres-state-db", "nova-compute", "api-gateway"]
    assert 0.55 <= result.root_cause_confidence <= 0.98


def test_candidates_are_ranked_and_explainable(result) -> None:
    cands = result.rca_candidates
    assert 1 <= len(cands) <= 3
    assert cands[0].service == result.root_cause_service
    assert [c.total for c in cands] == sorted((c.total for c in cands), reverse=True)
    for c in cands:
        recomputed = (
            c.onset_bonus + c.propagation_bonus + c.tier_bonus + c.severity_bonus - c.upstream_penalty
        )
        assert recomputed == pytest.approx(c.total, abs=1e-3)
        assert c.reasons, "every candidate must carry human-readable reasons"
    # downstream victims must be penalised for failing after their upstream
    victim = next(c for c in cands if c.service == "api-gateway")
    assert victim.upstream_penalty > 0


def test_nominal_window_has_no_candidates() -> None:
    quiet = [_finding(w, s, 0.05, "NORMAL") for w in range(26) for s in SERVICES]
    res = CorrelationAgent().correlate(_windows(), quiet, current_window_index=10)
    assert res.root_cause_service is None
    assert res.rca_candidates == []


def test_yaml_only_edges_are_not_labelled_hybrid(result) -> None:
    # No trace edges were supplied, so nothing may claim to be trace-confirmed.
    assert result.causal_edges, "YAML topology should still produce edges"
    assert all(e.edge_source != "hybrid" for e in result.causal_edges)


def test_trace_plus_yaml_edge_is_hybrid() -> None:
    # api-gateway calls nova-compute in traces -> fault edge nova-compute -> api-gateway (also in YAML).
    edges = [{"source_service": "api-gateway", "target_service": "nova-compute", "call_count": 400, "error_count": 10}]
    res = CorrelationAgent().correlate(_windows(), _cascade_findings(), current_window_index=23, service_edges=edges)
    edge = next(e for e in res.causal_edges if e.source == "nova-compute" and e.target == "api-gateway")
    assert edge.edge_source == "hybrid"
    assert edge.weight > 1.0


def test_node_metadata_comes_from_topology(result) -> None:
    db = next(n for n in result.nodes if n.service == "postgres-state-db")
    assert db.tier == 0
    assert db.environment != "prod" and db.version != "unknown"
    assert db.is_root_cause
