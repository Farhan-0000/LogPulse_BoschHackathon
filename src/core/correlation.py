"""Agent 3 (CorrelationAgent): Service Topology Enrichment, Event Timelines & NetworkX Causal RCA DAG."""

from __future__ import annotations

from pathlib import Path
import networkx as nx
import yaml

from src.schemas import (
    AnomalyFinding,
    CausalEdge,
    CorrelationResult,
    NormalizedLogEvent,
    ServiceNodeHealth,
    TelemetryWindow,
    TimelineEvent,
)


class CorrelationAgent:
    """Agent 3: Correlates anomalies across services and time using dependency topology,
    temporal precedence (lead-lag delta), and shared trace/block lineage.
    """

    agent_id = "agent_3_correlation"
    agent_name = "CorrelationAgent (Topology + NetworkX Causal RCA DAG)"

    def __init__(self, topology_path: Path) -> None:
        self.topology_path = topology_path
        self.services_meta: dict[str, dict] = {}
        self.dep_graph = nx.DiGraph()  # Directed edge: upstream_dependency -> downstream_caller
        self._load_topology()

    def _load_topology(self) -> None:
        if not self.topology_path.exists():
            return
        raw = yaml.safe_load(self.topology_path.read_text(encoding="utf-8")) or {}
        svcs = raw.get("services", {})
        self.services_meta = svcs
        for svc_name, cfg in svcs.items():
            self.dep_graph.add_node(svc_name, **cfg)
            # If svc_name depends on `up`, failure propagates FROM `up` -> `svc_name`
            for up in cfg.get("upstream", []):
                self.dep_graph.add_edge(up, svc_name)

    def correlate(
        self,
        current_step: int,
        windows_history: list[list[TelemetryWindow]],
        findings_history: list[list[AnomalyFinding]],
        events_by_step: dict[int, list[NormalizedLogEvent]],
    ) -> CorrelationResult:
        current_windows = {w.service: w for w in windows_history[current_step]}
        current_findings = {f.service: f for f in findings_history[current_step]}

        # Track first anomalous step & earliest anomalous timestamp per service up to current_step
        first_anom_step: dict[str, int] = {}
        first_anom_ts: dict[str, float] = {}
        timeline: list[TimelineEvent] = []

        for step_idx in range(current_step + 1):
            step_evs = events_by_step.get(step_idx, [])
            for f in findings_history[step_idx]:
                if f.is_anomalous or f.category == "BENIGN_SPIKE_SUPPRESSED":
                    svc_bad_evs = [
                        e for e in step_evs if e.service == f.service and e.severity in ("WARN", "ERROR", "FATAL")
                    ]
                    earliest_ts = (
                        min(e.timestamp for e in svc_bad_evs)
                        if svc_bad_evs
                        else windows_history[step_idx][0].start_time
                    )
                    if f.is_anomalous and f.service not in first_anom_step:
                        first_anom_step[f.service] = step_idx
                        first_anom_ts[f.service] = earliest_ts.timestamp()

                    timeline.append(
                        TimelineEvent(
                            timestamp=earliest_ts,
                            window_index=step_idx,
                            service=f.service,
                            severity="INFO" if f.category == "BENIGN_SPIKE_SUPPRESSED" else ("WARN" if f.early_warning else "ERROR"),
                            category=f.category,
                            headline=f.summary,
                            evidence_log_id=f.evidence_log_ids[0] if f.evidence_log_ids else None,
                        )
                    )

        anomalous_now = {svc for svc, f in current_findings.items() if f.is_anomalous}
        ever_anomalous = set(first_anom_step.keys())
        active_candidates = anomalous_now or ever_anomalous

        # Collect trace IDs seen in WARN/ERROR/FATAL logs in recent 3 windows per service
        traces_by_svc: dict[str, set[str]] = {}
        for s_idx in range(max(0, current_step - 2), current_step + 1):
            for ev in events_by_step.get(s_idx, []):
                if ev.trace_id and ev.severity in ("WARN", "ERROR", "FATAL"):
                    traces_by_svc.setdefault(ev.service, set()).add(ev.trace_id)

        evidence_dag = nx.DiGraph()
        causal_edges: list[CausalEdge] = []

        if anomalous_now:
            for src in active_candidates:
                for dst in active_candidates:
                    if src == dst:
                        continue
                    has_topo_edge = self.dep_graph.has_edge(src, dst) or (
                        src in self.dep_graph and dst in self.dep_graph and nx.has_path(self.dep_graph, src, dst)
                    )
                    if not has_topo_edge:
                        continue
                    # Direct dependency edge preferred over transitive
                    if not self.dep_graph.has_edge(src, dst):
                        # Only add transitive edge if intermediate node is healthy
                        shortest = nx.shortest_path(self.dep_graph, src, dst)
                        if any(mid in active_candidates for mid in shortest[1:-1]):
                            continue

                    lag_sec = max(0.0, first_anom_ts.get(dst, 0.0) - first_anom_ts.get(src, 0.0))
                    if first_anom_step.get(src, 999) <= first_anom_step.get(dst, 999):
                        shared_traces = sorted(traces_by_svc.get(src, set()) & traces_by_svc.get(dst, set()))
                        shared_key = shared_traces[0] if shared_traces else None
                        weight = min(
                            0.98,
                            0.65
                            + (0.18 if first_anom_step[src] < first_anom_step[dst] else 0.05)
                            + (0.14 if shared_key else 0.0),
                        )
                        rationale = (
                            f"{src} degraded at W{first_anom_step[src]:02d} prior to downstream {dst} "
                            f"(+{lag_sec:.0f}s lag"
                            + (f", shared trace {shared_key})" if shared_key else ")")
                        )
                        evidence_dag.add_edge(src, dst, weight=weight)
                        causal_edges.append(
                            CausalEdge(
                                source_service=src,
                                target_service=dst,
                                lag_seconds=round(lag_sec, 1),
                                correlation_weight=round(weight, 2),
                                shared_key=shared_key,
                                rationale=rationale,
                            )
                        )

        # Rank Root Cause: earliest onset + out-degree propagation in evidence DAG - in-degree symptom penalty
        root_cause_svc: str | None = None
        root_score = 0.0
        if anomalous_now:
            scored: list[tuple[float, str]] = []
            min_step = min(first_anom_step.get(s, current_step) for s in anomalous_now)
            for s in active_candidates:
                f_obj = current_findings.get(s)
                anom_mag = f_obj.anomaly_score if f_obj else 0.4
                onset_bonus = 0.30 if first_anom_step.get(s, current_step) == min_step else 0.0
                out_deg = evidence_dag.out_degree(s) if s in evidence_dag else 0
                in_deg = evidence_dag.in_degree(s) if s in evidence_dag else 0
                out_bonus = 0.22 * out_deg
                in_penalty = 0.28 * in_deg
                tier_bonus = 0.08 if self.services_meta.get(s, {}).get("tier", 1) == 0 else 0.0
                total_rc = max(0.05, min(0.99, anom_mag * 0.55 + onset_bonus + out_bonus + tier_bonus - in_penalty))
                scored.append((total_rc, s))
            scored.sort(reverse=True)
            root_score, root_cause_svc = scored[0]

        all_known_svcs = list(self.services_meta.keys()) or sorted(current_windows.keys())
        for dyn_svc in current_windows:
            if dyn_svc not in all_known_svcs:
                all_known_svcs.append(dyn_svc)

        service_nodes: list[ServiceNodeHealth] = []
        for svc in all_known_svcs:
            meta = self.services_meta.get(svc, {})
            w = current_windows.get(svc)
            f = current_findings.get(svc)
            if f and f.category == "BENIGN_SPIKE_SUPPRESSED":
                st = "benign_spike"
            elif f and f.is_anomalous:
                st = "critical" if f.anomaly_score >= 0.72 or not f.early_warning else "degraded"
            else:
                st = "healthy"

            service_nodes.append(
                ServiceNodeHealth(
                    service=svc,
                    environment=str(meta.get("environment", "prod-local")),
                    version=str(meta.get("version", "v1.0.0")),
                    tier=int(meta.get("tier", 1)),
                    status=st,  # type: ignore[arg-type]
                    anomaly_score=f.anomaly_score if f else 0.0,
                    error_rate=w.error_rate if w else 0.0,
                    p95_latency_ms=w.p95_latency_ms if w else 25.0,
                    cpu_pct=w.cpu_mean_pct if w else 20.0,
                    mem_pct=w.mem_mean_pct if w else 40.0,
                    is_root_cause=(svc == root_cause_svc and bool(anomalous_now)),
                    upstream=list(meta.get("upstream", [])),
                    downstream=list(meta.get("downstream", [])),
                )
            )

        return CorrelationResult(
            active_incident=bool(anomalous_now),
            root_cause_service=root_cause_svc,
            root_cause_score=round(root_score, 3),
            affected_services=sorted(anomalous_now),
            causal_edges=causal_edges,
            timeline=timeline[-14:],
            service_nodes=service_nodes,
        )
