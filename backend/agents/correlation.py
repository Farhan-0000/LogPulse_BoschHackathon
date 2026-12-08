"""Agent 3: Dynamic trace-inferred + static YAML NetworkX Causal RCA DAG & Timeline builder."""

from __future__ import annotations

import logging
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import networkx as nx
import pandas as pd
import yaml

from backend.agents.baseline import _opt_float
from backend.config import get_settings
from backend.schemas import (
    AnomalyFinding,
    CausalEdge,
    CorrelationResult,
    NormalizedLogEvent,
    RcaCandidate,
    ServiceNodeHealth,
    SeverityLevel,
    TimelineEvent,
)

logger = logging.getLogger(__name__)


class CorrelationAgent:
    """Agent 3: Correlates multi-service anomalies into a Causal RCA DAG and timeline."""

    def __init__(self, topology_path: Path | None = None) -> None:
        self.topology_path = topology_path or get_settings().topology_path
        self.topology_meta: dict[str, dict[str, Any]] = self._load_topology_yaml(self.topology_path)

    @staticmethod
    def _load_topology_yaml(path: Path) -> dict[str, dict[str, Any]]:
        if not path.exists():
            return {}
        try:
            raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            services = raw.get("services", {})
            return services if isinstance(services, dict) else {}
        except Exception as exc:
            logger.warning("Failed to load topology YAML %s: %s", path, exc)
            return {}

    def build_propagation_graph(
        self,
        services: list[str],
        service_edges: list[dict[str, Any]] | None = None,
    ) -> nx.DiGraph:
        """Build a directed causal propagation graph where edge `u -> v` means `u` impacts `v`.

        - Dynamic call edges (`caller -> callee` in `service_edges` from `trace.csv`) reverse into
          fault propagation edges `callee -> caller`.
        - Static YAML `upstream` dependencies (`svc` depends on `up`) add fallback propagation edges
          `up -> svc` whenever both services are present in the active case.
        """
        g = nx.DiGraph()
        service_set = set(services)

        for svc in sorted(service_set):
            meta = self.topology_meta.get(svc, {})
            g.add_node(
                svc,
                tier=int(meta.get("tier", 2)),
                environment=str(meta.get("environment", "prod")),
                version=str(meta.get("version", "unknown")),
                max_latency_sla_ms=float(meta.get("max_latency_sla_ms", 250.0)),
            )

        # 1. Dynamic trace-inferred edges (caller -> callee implies fault propagates callee -> caller)
        for edge in service_edges or []:
            caller = str(edge.get("source_service", ""))
            callee = str(edge.get("target_service", ""))
            if not caller or not callee or caller == callee:
                continue
            if caller not in service_set:
                g.add_node(caller, tier=2, environment="prod", version="unknown", max_latency_sla_ms=250.0)
                service_set.add(caller)
            if callee not in service_set:
                g.add_node(callee, tier=2, environment="prod", version="unknown", max_latency_sla_ms=250.0)
                service_set.add(callee)
            calls = int(edge.get("call_count", 1))
            errs = int(edge.get("error_count", 0))
            edge_src = str(edge.get("edge_source", "trace"))
            g.add_edge(
                callee,
                caller,
                weight=round(min(5.0, 1.0 + (calls / 200.0) + (errs / 20.0)), 3),
                call_count=calls,
                error_count=errs,
                edge_source="trace" if edge_src == "trace" else "topology",
            )

        # 2. Static YAML dependencies (fallback / enrichment when both services exist in case)
        for svc, meta in self.topology_meta.items():
            if svc not in service_set:
                continue
            for up in meta.get("upstream", []) or []:
                if up in service_set and up != svc:
                    if g.has_edge(up, svc):
                        # "hybrid" = confirmed by BOTH a trace and the YAML (not just declared twice in the YAML)
                        if g[up][svc].get("edge_source") == "trace":
                            g[up][svc]["edge_source"] = "hybrid"
                    else:
                        g.add_edge(up, svc, weight=1.0, call_count=0, error_count=0, edge_source="topology")
            for down in meta.get("downstream", []) or []:
                if down in service_set and down != svc:
                    if g.has_edge(svc, down):
                        if g[svc][down].get("edge_source") == "trace":
                            g[svc][down]["edge_source"] = "hybrid"
                    else:
                        g.add_edge(svc, down, weight=1.0, call_count=0, error_count=0, edge_source="topology")

        return g

    def compute_upstream_context(
        self,
        windows_df: pd.DataFrame,
        findings: list[AnomalyFinding],
        service_edges: list[dict[str, Any]] | None = None,
    ) -> dict[tuple[int, str], tuple[float, int]]:
        """Compute `(max_upstream_anomaly, affected_neighbor_count)` per `(window_index, service)`.

        Strictly causal: only uses anomaly scores at `window_index` and up to 2 preceding windows.
        """
        if windows_df.empty:
            return {}
        services = sorted(windows_df["service"].dropna().astype(str).unique().tolist())
        g = self.build_propagation_graph(services, service_edges=service_edges)

        score_map: dict[tuple[int, str], float] = {
            (f.window_index, f.service): float(f.anomaly_score) for f in findings
        }
        anom_map: dict[tuple[int, str], bool] = {
            (f.window_index, f.service): bool(f.is_anomalous or f.early_warning) for f in findings
        }

        context: dict[tuple[int, str], tuple[float, int]] = {}
        for row in windows_df[["window_index", "service"]].drop_duplicates().itertuples(index=False):
            w = int(row.window_index)
            svc = str(row.service)
            preds = list(g.predecessors(svc)) if svc in g else []
            neighbors = set(preds) | (set(g.successors(svc)) if svc in g else set())

            max_up = 0.0
            for up in preds:
                for lag in (0, 1, 2):
                    if w - lag >= 0:
                        s = score_map.get((w - lag, up), 0.0)
                        if s > max_up:
                            max_up = s

            aff_neighbors = 0
            for nb in neighbors:
                if any(anom_map.get((w - lag, nb), False) for lag in (0, 1, 2) if w - lag >= 0):
                    aff_neighbors += 1

            context[(w, svc)] = (round(max_up, 4), aff_neighbors)
        return context

    def correlate(
        self,
        windows_df: pd.DataFrame,
        findings: list[AnomalyFinding],
        current_window_index: int,
        service_edges: list[dict[str, Any]] | None = None,
        recent_logs: list[NormalizedLogEvent] | None = None,
    ) -> CorrelationResult:
        """Correlate anomalies up to `current_window_index` into a Causal RCA DAG and timeline."""
        if windows_df.empty:
            return CorrelationResult(summary="No telemetry windows available for correlation.")

        hist_win = windows_df[windows_df["window_index"] <= current_window_index].copy()
        hist_findings = [f for f in findings if f.window_index <= current_window_index]
        services = sorted(hist_win["service"].dropna().astype(str).unique().tolist())
        g = self.build_propagation_graph(services, service_edges=service_edges)

        # Latest window telemetry per service
        cur_rows: dict[str, Any] = {}
        for r in hist_win.sort_values("window_index").groupby("service", sort=False).tail(1).itertuples(index=False):
            cur_rows[str(r.service)] = r

        # Latest and recent findings per service (look back up to 15 mins for active incident onset)
        lookback_start = max(0, current_window_index - 15)
        recent_findings = [f for f in hist_findings if f.window_index >= lookback_start]
        latest_finding: dict[str, AnomalyFinding] = {}
        first_anom_onset: dict[str, int] = {}
        first_warn_onset: dict[str, int] = {}
        peak_score: dict[str, float] = defaultdict(float)

        for f in sorted(recent_findings, key=lambda x: x.window_index):
            latest_finding[f.service] = f
            if f.anomaly_score > peak_score[f.service]:
                peak_score[f.service] = f.anomaly_score
            if f.is_anomalous and f.service not in first_anom_onset:
                first_anom_onset[f.service] = f.window_index
            if (f.is_anomalous or f.early_warning) and f.service not in first_warn_onset:
                first_warn_onset[f.service] = f.window_index

        # Active anomalous services: prioritize confirmed anomalies over low-score early-warning blips
        confirmed_recent = {
            f.service
            for f in recent_findings
            if f.is_anomalous and f.window_index >= current_window_index - 4
        }
        if confirmed_recent:
            active_anomalous = confirmed_recent
            first_onset = {s: first_anom_onset.get(s, first_warn_onset.get(s, current_window_index)) for s in confirmed_recent}
        else:
            active_anomalous = {
                f.service
                for f in recent_findings
                if f.early_warning and f.window_index >= current_window_index - 4
            }
            first_onset = {s: first_warn_onset.get(s, current_window_index) for s in active_anomalous}

        # Compute shared trace_id / entity_id overlap across services over the last 3 windows
        shared_pair_counts: dict[tuple[str, str], int] = defaultdict(int)
        if recent_logs:
            id_to_services: dict[str, set[str]] = defaultdict(set)
            for ev in recent_logs:
                if ev.trace_id:
                    id_to_services[f"t:{ev.trace_id}"].add(ev.service)
                if ev.entity_id:
                    id_to_services[f"e:{ev.entity_id}"].add(ev.service)
            for svcs in id_to_services.values():
                if len(svcs) >= 2:
                    s_list = sorted(svcs)
                    for i in range(len(s_list)):
                        for j in range(i + 1, len(s_list)):
                            shared_pair_counts[(s_list[i], s_list[j])] += 1
                            shared_pair_counts[(s_list[j], s_list[i])] += 1

        # Rank root cause among active anomalous services
        root_cause: str | None = None
        root_conf = 0.0
        rca_scores: dict[str, float] = {}
        rca_parts: dict[str, dict[str, float]] = {}
        rca_reasons: dict[str, list[str]] = {}
        rca_candidates: list[RcaCandidate] = []

        if active_anomalous:
            min_onset = min(first_onset.get(s, current_window_index) for s in active_anomalous)
            for svc in sorted(active_anomalous):
                onset = first_onset.get(svc, current_window_index)
                onset_bonus = max(0.0, 2.5 - 0.35 * (onset - min_onset))

                # Causal out-degree propagation to other anomalous services (lag >= 0)
                descendants = nx.descendants(g, svc) if svc in g else set()
                affected_desc = [
                    d
                    for d in descendants
                    if d in active_anomalous and first_onset.get(d, current_window_index) >= onset
                ]
                out_prop_bonus = 1.6 * len(affected_desc)

                # In-degree symptom penalty: anomalous upstream dependencies that started <= onset
                preds = list(g.predecessors(svc)) if svc in g else []
                anom_preds = [
                    p
                    for p in preds
                    if p in active_anomalous and first_onset.get(p, current_window_index) <= onset
                ]
                in_penalty = 1.8 * len(anom_preds)

                tier = int(g.nodes[svc].get("tier", 2)) if svc in g else 2
                tier_bonus = 0.8 if tier == 0 else (0.25 if tier == 1 else 0.0)
                severity_bonus = 2.4 * peak_score.get(svc, 0.0)

                rca_scores[svc] = round(onset_bonus + out_prop_bonus + tier_bonus + severity_bonus - in_penalty, 4)
                rca_parts[svc] = {
                    "onset_bonus": round(onset_bonus, 4),
                    "propagation_bonus": round(out_prop_bonus, 4),
                    "tier_bonus": round(tier_bonus, 4),
                    "severity_bonus": round(severity_bonus, 4),
                    "upstream_penalty": round(in_penalty, 4),
                }
                reasons: list[str] = []
                if onset == min_onset:
                    reasons.append(f"first to fail (window {onset})")
                else:
                    reasons.append(f"failed {onset - min_onset} min after the earliest service")
                if affected_desc:
                    reasons.append(f"{len(affected_desc)} downstream service(s) failed after it")
                if anom_preds:
                    reasons.append(f"likely a victim: {', '.join(sorted(anom_preds))} failed first")
                if tier <= 1:
                    reasons.append(f"tier-{tier} (critical) service")
                reasons.append(f"peak anomaly score {peak_score.get(svc, 0.0):.2f}")
                rca_reasons[svc] = reasons

            ranked = sorted(rca_scores.items(), key=lambda kv: (-kv[1], first_onset.get(kv[0], 999999), kv[0]))
            root_cause = ranked[0][0]
            top_score = ranked[0][1]
            second_score = ranked[1][1] if len(ranked) > 1 else 0.0
            margin = max(0.0, top_score - second_score)
            root_conf = round(min(0.98, max(0.55, 0.65 + 0.12 * margin + 0.15 * peak_score.get(root_cause, 0.0))), 3)
            rca_candidates = [
                RcaCandidate(
                    service=svc_name,
                    total=score_val,
                    first_onset_window=first_onset.get(svc_name),
                    reasons=rca_reasons.get(svc_name, []),
                    **rca_parts[svc_name],
                )
                for svc_name, score_val in ranked[:3]
            ]

        # Order affected services starting from root cause outward via BFS on causal graph
        affected_ordered: list[str] = []
        propagation_path: list[str] = []
        if root_cause is not None:
            visited = [root_cause]
            queue = [root_cause]
            while queue:
                cur = queue.pop(0)
                for nxt in sorted(g.successors(cur)) if cur in g else []:
                    if nxt in active_anomalous and nxt not in visited:
                        visited.append(nxt)
                        queue.append(nxt)
            for s in sorted(active_anomalous, key=lambda x: (first_onset.get(x, 999999), x)):
                if s not in visited:
                    visited.append(s)
            affected_ordered = visited

            # Longest simple path within active anomalous subgraph starting at root_cause
            sub_g = g.subgraph(active_anomalous)
            best_path = [root_cause]
            for target in affected_ordered[1:]:
                if nx.has_path(sub_g, root_cause, target):
                    for path in nx.all_simple_paths(sub_g, root_cause, target, cutoff=6):
                        if len(path) > len(best_path):
                            best_path = list(path)
            propagation_path = best_path

        # Build ServiceNodeHealth list
        nodes: list[ServiceNodeHealth] = []
        for svc in services:
            meta = g.nodes[svc] if svc in g else {}
            row = cur_rows.get(svc)
            lf = latest_finding.get(svc)
            score = lf.anomaly_score if lf else 0.0
            hb_missing = bool(getattr(row, "heartbeat_missing", False)) if row is not None else False
            err_rate = float(getattr(row, "error_rate", 0.0)) if row is not None else 0.0

            if hb_missing and lf is not None and lf.category == "HEARTBEAT_SILENCE":
                status = "SILENT"
            elif lf is not None and lf.is_anomalous:
                status = "CRITICAL" if score >= 0.72 or svc == root_cause else "DEGRADED"
            elif lf is not None and lf.early_warning:
                status = "DEGRADED"
            else:
                status = "HEALTHY"

            nodes.append(
                ServiceNodeHealth(
                    service=svc,
                    status=status,
                    tier=int(meta.get("tier", 2)),
                    environment=str(meta.get("environment", "prod")),
                    version=str(meta.get("version", "unknown")),
                    anomaly_score=round(score, 4),
                    is_root_cause=(svc == root_cause),
                    error_rate=round(err_rate, 4),
                    p95_latency_ms=_opt_float(getattr(row, "p95_latency_ms", None)) if row is not None else None,
                    cpu_mean_pct=_opt_float(getattr(row, "cpu_mean_pct", None)) if row is not None else None,
                    mem_mean_pct=_opt_float(getattr(row, "mem_mean_pct", None)) if row is not None else None,
                    heartbeat_missing=hb_missing,
                    first_anomaly_window=first_onset.get(svc),
                )
            )

        # Build CausalEdge list (including temporal edges between co-failing services when no static edge exists)
        causal_edges: list[CausalEdge] = []
        existing_edge_pairs: set[tuple[str, str]] = set()
        for u, v, data in g.edges(data=True):
            existing_edge_pairs.add((u, v))
            shared = shared_pair_counts.get((u, v), 0)
            lag = 0.0
            if u in first_onset and v in first_onset:
                lag = float(first_onset[v] - first_onset[u])
            base_w = float(data.get("weight", 1.0))
            active_boost = 1.5 if (u in active_anomalous and v in active_anomalous and lag >= 0) else 0.0
            weight = round(base_w + active_boost + min(2.0, shared * 0.25), 3)
            edge_source = str(data.get("edge_source", "topology"))
            ev_parts = [f"source={edge_source}"]
            if int(data.get("call_count", 0)) > 0:
                ev_parts.append(f"calls={int(data['call_count'])}")
            if shared > 0:
                ev_parts.append(f"shared_ids={shared}")
            if u in first_onset and v in first_onset:
                ev_parts.append(f"lag={lag:+.0f}m")
            causal_edges.append(
                CausalEdge(
                    source=u,
                    target=v,
                    weight=weight,
                    lag_minutes=lag,
                    shared_traces=shared,
                    edge_source=edge_source if edge_source in {"trace", "topology", "temporal", "hybrid"} else "topology",
                    evidence=", ".join(ev_parts),
                )
            )

        # Add temporal correlation edge if root_cause and another anomalous service share traces or lag >= 0 with no DAG edge
        if root_cause is not None:
            for other in affected_ordered:
                if other == root_cause or (root_cause, other) in existing_edge_pairs:
                    continue
                shared = shared_pair_counts.get((root_cause, other), 0)
                lag = float(first_onset.get(other, current_window_index) - first_onset.get(root_cause, current_window_index))
                if shared > 0 or lag > 0:
                    causal_edges.append(
                        CausalEdge(
                            source=root_cause,
                            target=other,
                            weight=round(1.0 + min(2.0, shared * 0.3), 3),
                            lag_minutes=max(0.0, lag),
                            shared_traces=shared,
                            edge_source="temporal",
                            evidence=f"temporal precedence lag={lag:+.0f}m, shared_ids={shared}",
                        )
                    )

        # Build chronological TimelineEvent list from anomalous/early-warning findings
        win_ts_map: dict[int, datetime] = {}
        for r in hist_win[["window_index", "window_start"]].drop_duplicates().itertuples(index=False):
            win_ts_map[int(r.window_index)] = pd.Timestamp(r.window_start).to_pydatetime()

        timeline: list[TimelineEvent] = []
        seen_svc_cat: set[tuple[str, str]] = set()
        for f in sorted(recent_findings, key=lambda x: (x.window_index, -x.anomaly_score)):
            if not (f.is_anomalous or f.early_warning or f.category == "BENIGN_SPIKE_SUPPRESSED"):
                continue
            key = (f.service, f.category)
            if key in seen_svc_cat and f.window_index != current_window_index:
                continue
            seen_svc_cat.add(key)
            sev: SeverityLevel = (
                "FATAL"
                if f.category == "HEARTBEAT_SILENCE" or f.anomaly_score >= 0.85
                else ("ERROR" if f.is_anomalous else ("WARN" if f.early_warning else "INFO"))
            )
            timeline.append(
                TimelineEvent(
                    window_index=f.window_index,
                    timestamp=win_ts_map.get(f.window_index, datetime.now(timezone.utc)),
                    service=f.service,
                    event_type=f.category,
                    severity=sev,
                    summary=f.summary,
                    log_ids=f.evidence_log_ids[:4],
                )
            )
        timeline = timeline[-25:]

        if root_cause is None:
            summary = f"All {len(services)} services nominal at window {current_window_index}."
        else:
            path_str = " -> ".join(propagation_path) if len(propagation_path) > 1 else root_cause
            summary = (
                f"Root cause isolated to {root_cause} (confidence={root_conf:.0%}); "
                f"{len(affected_ordered)} service(s) affected along path: {path_str}."
            )

        return CorrelationResult(
            root_cause_service=root_cause,
            root_cause_confidence=root_conf,
            affected_services=affected_ordered,
            propagation_path=propagation_path,
            nodes=nodes,
            causal_edges=causal_edges,
            timeline=timeline,
            rca_candidates=rca_candidates,
            summary=summary,
        )
