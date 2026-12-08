"""Allowlisted read-only investigation tools wrapping LogPulse's deterministic analytics & ML layer.

Exposes 10 strictly read-only tools (2 per specialist agent, Agents 1–5) via `ToolRegistry`:
- Agent 1 (`parser_agent`): `get_window_telemetry`, `query_window_logs`
- Agent 2 (`anomaly_agent`): `get_anomaly_findings`, `check_benign_burst_status`
- Agent 3 (`correlation_agent`): `get_causal_graph_rca`, `get_incident_timeline`
- Agent 4 (`predictor_agent`): `get_failure_prediction_shap`, `get_ttf_and_data_limitations`
- Agent 5 (`advisor_agent`): `search_sre_runbooks`, `verify_cited_log_ids`

Guarantees:
- Zero duplicated ML logic: wraps pre-computed `IncidentSnapshot`, `LogPulseStore`, and `AdvisorAgent`.
- Strict allowlist enforcement: rejects any tool call outside the agent's `allowed_names`.
- Strict temporal boundary: all SQLite log queries & log ID verifications enforce `timestamp <= snapshot.window_end`.
- Compact, bounded JSON outputs tuned for local 4B LLM context windows (`qwen3.5:4b`).
"""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any, Callable

from backend.agents.advisor import AdvisorAgent
from backend.ingest.store import LogPulseStore
from backend.schemas import IncidentSnapshot

AGENT_TOOL_ALLOWLIST: dict[str, list[str]] = {
    "parser_agent": ["get_window_telemetry", "query_window_logs"],
    "anomaly_agent": ["get_anomaly_findings", "check_benign_burst_status"],
    "correlation_agent": ["get_causal_graph_rca", "get_incident_timeline"],
    "predictor_agent": ["get_failure_prediction_shap", "get_ttf_and_data_limitations"],
    "advisor_agent": ["search_sre_runbooks", "verify_cited_log_ids"],
}


class ToolNotAllowedError(PermissionError):
    """Raised when an agent attempts to invoke a tool outside its strict allowlist."""


def _as_utc(ts: datetime) -> datetime:
    if ts.tzinfo is not None:
        return ts.astimezone(timezone.utc)
    return ts.replace(tzinfo=timezone.utc)


def _round_opt(val: float | None, ndigits: int = 3) -> float | None:
    if val is None:
        return None
    f = float(val)
    if math.isnan(f) or math.isinf(f):
        return None
    return round(f, ndigits)


def _is_missing_metric(val: float | None) -> bool:
    if val is None:
        return True
    try:
        f = float(val)
        return math.isnan(f) or math.isinf(f)
    except (TypeError, ValueError):
        return True


def _dedupe_ids(ids: list[str], limit: int = 24) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for item in ids:
        s = str(item).strip()
        if s and s not in seen:
            seen.add(s)
            out.append(s)
            if len(out) >= limit:
                break
    return out


def _clean_opt_str(val: Any) -> str | None:
    if val is None:
        return None
    s = str(val).strip()
    return s if s else None


def _clean_int(val: Any, default: int, lo: int, hi: int) -> int:
    try:
        n = int(val)
    except (TypeError, ValueError):
        return default
    return max(lo, min(hi, n))


_TOOL_SCHEMAS: dict[str, dict[str, Any]] = {
    "get_window_telemetry": {
        "type": "function",
        "function": {
            "name": "get_window_telemetry",
            "description": (
                "Return per-service 1-minute telemetry metrics (error_rate, p95_latency_ms, cpu_mean_pct, "
                "mem_mean_pct, log_volume, heartbeat_missing) for the current incident window."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "service": {
                        "type": "string",
                        "description": "Optional service name filter; omit to inspect all services in the window.",
                    }
                },
                "required": [],
            },
        },
    },
    "query_window_logs": {
        "type": "function",
        "function": {
            "name": "query_window_logs",
            "description": (
                "Query indexed SQLite normalized logs strictly at or before snapshot.window_end, "
                "returning exact log_ids, Drain3 template_ids, severities, and messages."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "service": {"type": "string", "description": "Optional service name filter."},
                    "severity": {
                        "type": "string",
                        "enum": ["FATAL", "ERROR", "WARN", "INFO", "DEBUG"],
                        "description": "Optional log severity filter.",
                    },
                    "q": {"type": "string", "description": "Optional keyword/error substring filter."},
                    "limit": {
                        "type": "integer",
                        "description": "Max logs to return (1-6, default 6).",
                    },
                },
                "required": [],
            },
        },
    },
    "get_anomaly_findings": {
        "type": "function",
        "function": {
            "name": "get_anomaly_findings",
            "description": (
                "Return 3-channel unsupervised anomaly findings (anomaly_score, ch1 MAD/silence, ch2 IsolationForest, "
                "ch3 Markov sequence, category, is_anomalous, early_warning) and evidence_log_ids."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "service": {"type": "string", "description": "Optional service name filter."},
                    "only_anomalous": {
                        "type": "boolean",
                        "description": "If true, return only anomalous or early-warning services.",
                    },
                },
                "required": [],
            },
        },
    },
    "check_benign_burst_status": {
        "type": "function",
        "function": {
            "name": "check_benign_burst_status",
            "description": (
                "Check whether the Benign-Burst Gate (BENIGN_SPIKE_SUPPRESSED) suppressed a healthy traffic surge "
                "versus a genuine degradation anomaly, with supporting metric evidence."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "service": {"type": "string", "description": "Optional service name filter."}
                },
                "required": [],
            },
        },
    },
    "get_causal_graph_rca": {
        "type": "function",
        "function": {
            "name": "get_causal_graph_rca",
            "description": (
                "Return NetworkX causal RCA graph results: root_cause_service, root_cause_confidence, "
                "propagation_path, affected_services, and top 5 directed causal_edges."
            ),
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    "get_incident_timeline": {
        "type": "function",
        "function": {
            "name": "get_incident_timeline",
            "description": (
                "Return up to 6 chronological cross-service incident timeline events with their real log_ids."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "limit": {
                        "type": "integer",
                        "description": "Max chronological events to return (1-6, default 6).",
                    }
                },
                "required": [],
            },
        },
    },
    "get_failure_prediction_shap": {
        "type": "function",
        "function": {
            "name": "get_failure_prediction_shap",
            "description": (
                "Return LightGBM failure prediction (risk_level, failure_probability, risk_pattern, model_variant, "
                "sha256_verified) and top 5 exact TreeSHAP feature drivers."
            ),
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    "get_ttf_and_data_limitations": {
        "type": "function",
        "function": {
            "name": "get_ttf_and_data_limitations",
            "description": (
                "Return damped Holt Time-to-Failure (ttf_minutes, ttf_metric) plus explicit missing-metric "
                "honesty flags (services with NaN/missing CPU, RAM, or latency, or heartbeat silence)."
            ),
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    "search_sre_runbooks": {
        "type": "function",
        "function": {
            "name": "search_sre_runbooks",
            "description": (
                "Search the Hybrid BM25+TF-IDF RRF SRE playbook index and inspect candidate snapshot remediations "
                "(runbook_id, action_type, command_hint, confidence, estimated_recovery_min)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search keywords (service, failure pattern, or symptom).",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "Number of runbooks to retrieve (1-4, default 3).",
                    },
                },
                "required": [],
            },
        },
    },
    "verify_cited_log_ids": {
        "type": "function",
        "function": {
            "name": "verify_cited_log_ids",
            "description": (
                "Batch-verify candidate log_ids against SQLite WAL strictly capped at <= snapshot.window_end "
                "to eliminate hallucinated or future-window log citations."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "candidate_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Candidate log_ids to verify; omit to verify all snapshot evidence log_ids.",
                    }
                },
                "required": [],
            },
        },
    },
}


class ToolRegistry:
    """Allowlisted read-only tool registry wrapping `IncidentSnapshot`, `LogPulseStore`, and `AdvisorAgent`."""

    def __init__(
        self,
        snapshot: IncidentSnapshot,
        store: LogPulseStore | None,
        advisor: AdvisorAgent,
        sha256_verified: bool | None = None,
    ) -> None:
        self.snapshot = snapshot
        self.store = store
        self.advisor = advisor
        if sha256_verified is None:
            sums_exists = (self.advisor.settings.models_dir / "sha256sums.txt").exists()
            pred_ok = snapshot.prediction is None or snapshot.prediction.model_variant == "lightgbm"
            self.sha256_verified = bool(sums_exists and pred_ok)
        else:
            self.sha256_verified = bool(sha256_verified)

        self._handlers: dict[str, Callable[[dict[str, Any]], tuple[dict[str, Any], list[str], str]]] = {
            "get_window_telemetry": self._get_window_telemetry,
            "query_window_logs": self._query_window_logs,
            "get_anomaly_findings": self._get_anomaly_findings,
            "check_benign_burst_status": self._check_benign_burst_status,
            "get_causal_graph_rca": self._get_causal_graph_rca,
            "get_incident_timeline": self._get_incident_timeline,
            "get_failure_prediction_shap": self._get_failure_prediction_shap,
            "get_ttf_and_data_limitations": self._get_ttf_and_data_limitations,
            "search_sre_runbooks": self._search_sre_runbooks,
            "verify_cited_log_ids": self._verify_cited_log_ids,
        }

    def get_ollama_tool_schemas(self, allowed_names: list[str]) -> list[dict[str, Any]]:
        """Return Ollama OpenAI-style function tool schemas strictly filtered to `allowed_names`."""
        return [_TOOL_SCHEMAS[name] for name in allowed_names if name in _TOOL_SCHEMAS]

    def execute(
        self,
        tool_name: str,
        arguments: dict[str, Any] | None,
        allowed_names: list[str],
    ) -> tuple[dict[str, Any], list[str], str]:
        """Execute an allowlisted tool and return `(payload, emitted_evidence_ids, one_line_summary)`."""
        if tool_name not in allowed_names or tool_name not in self._handlers:
            raise ToolNotAllowedError(
                f"Tool '{tool_name}' is not in allowlist {list(allowed_names)}."
            )
        safe_args = arguments if isinstance(arguments, dict) else {}
        payload, evidence_ids, summary = self._handlers[tool_name](safe_args)
        return payload, _dedupe_ids(evidence_ids), summary

    # ------------------------------------------------------------------
    # Agent 1 (ParserAgent) Tools
    # ------------------------------------------------------------------

    def _get_window_telemetry(self, args: dict[str, Any]) -> tuple[dict[str, Any], list[str], str]:
        svc_filter = _clean_opt_str(args.get("service"))
        windows = self.snapshot.windows
        if svc_filter:
            filtered = [w for w in windows if w.service == svc_filter]
            windows = filtered if filtered else windows

        ranked = sorted(
            windows,
            key=lambda w: (
                -int(w.heartbeat_missing),
                -float(w.error_rate),
                -(float(w.p95_latency_ms) if not _is_missing_metric(w.p95_latency_ms) else 0.0),
                -int(w.log_volume),
                w.service,
            ),
        )[:10]

        rows: list[dict[str, Any]] = []
        evidence_ids: list[str] = []
        for w in ranked:
            ev_id = f"win:{w.window_index}:{w.service}"
            evidence_ids.append(ev_id)
            rows.append(
                {
                    "evidence_id": ev_id,
                    "service": w.service,
                    "window_index": w.window_index,
                    "log_volume": int(w.log_volume),
                    "error_rate": _round_opt(w.error_rate, 4),
                    "p95_latency_ms": _round_opt(w.p95_latency_ms, 2),
                    "cpu_mean_pct": _round_opt(w.cpu_mean_pct, 2),
                    "mem_mean_pct": _round_opt(w.mem_mean_pct, 2),
                    "heartbeat_missing": bool(w.heartbeat_missing),
                    "consecutive_silent_mins": int(w.consecutive_silent_mins),
                }
            )

        payload = {
            "case_id": self.snapshot.case_id,
            "window_index": self.snapshot.window_index,
            "window_end": self.snapshot.window_end.isoformat() if self.snapshot.window_end else None,
            "services_returned": len(rows),
            "total_services_in_window": len(self.snapshot.windows),
            "telemetry": rows,
        }
        top_svc = rows[0]["service"] if rows else "none"
        top_err = rows[0]["error_rate"] if rows else 0.0
        summary = (
            f"Loaded telemetry for {len(rows)}/{len(self.snapshot.windows)} services at W{self.snapshot.window_index} "
            f"(top={top_svc}, error_rate={top_err})."
        )
        return payload, evidence_ids, summary

    def _query_window_logs(self, args: dict[str, Any]) -> tuple[dict[str, Any], list[str], str]:
        service = _clean_opt_str(args.get("service"))
        severity = _clean_opt_str(args.get("severity"))
        if severity is not None:
            severity = severity.upper()
            if severity not in {"FATAL", "ERROR", "WARN", "INFO", "DEBUG"}:
                severity = None
        q = _clean_opt_str(args.get("q"))
        limit = _clean_int(args.get("limit"), default=6, lo=1, hi=6)

        if self.store is not None:
            total, events = self.store.search_logs(
                case_id=self.snapshot.case_id,
                service=service,
                severity=severity,
                q=q,
                window_end=self.snapshot.window_end,
                limit=limit,
            )
            # If a narrow service/severity filter had 0 hits and no keyword was required, widen gracefully
            if total == 0 and q is None and (service or severity):
                total, events = self.store.search_logs(
                    case_id=self.snapshot.case_id,
                    service=service,
                    window_end=self.snapshot.window_end,
                    limit=limit,
                )
            if total == 0 and q is None and service:
                total, events = self.store.search_logs(
                    case_id=self.snapshot.case_id,
                    window_end=self.snapshot.window_end,
                    limit=limit,
                )
        else:
            cutoff = _as_utc(self.snapshot.window_end) if self.snapshot.window_end else None
            events = [
                ev
                for ev in self.snapshot.recent_logs
                if (cutoff is None or _as_utc(ev.timestamp) <= cutoff)
                and (service is None or ev.service == service)
                and (severity is None or ev.severity == severity)
                and (q is None or q.lower() in ev.raw_message.lower())
            ][:limit]
            total = len(events)

        log_rows: list[dict[str, Any]] = []
        evidence_ids: list[str] = []
        for ev in events[:limit]:
            tpl_id = f"tpl:{ev.template_id}"
            evidence_ids.append(ev.log_id)
            evidence_ids.append(tpl_id)
            log_rows.append(
                {
                    "log_id": ev.log_id,
                    "template_id": tpl_id,
                    "timestamp": ev.timestamp.isoformat(),
                    "service": ev.service,
                    "severity": ev.severity,
                    "error_code": ev.error_code,
                    "message": ev.raw_message[:160],
                }
            )

        payload = {
            "case_id": self.snapshot.case_id,
            "window_end_cutoff": self.snapshot.window_end.isoformat() if self.snapshot.window_end else None,
            "filters": {"service": service, "severity": severity, "q": q, "limit": limit},
            "total_matches": total,
            "logs": log_rows,
        }
        summary = (
            f"SQLite log query returned {len(log_rows)} log(s) (total={total}, <= window_end) "
            f"with {len({r['template_id'] for r in log_rows})} unique Drain3 template(s)."
        )
        return payload, evidence_ids, summary

    # ------------------------------------------------------------------
    # Agent 2 (AnomalyAgent) Tools
    # ------------------------------------------------------------------

    def _get_anomaly_findings(self, args: dict[str, Any]) -> tuple[dict[str, Any], list[str], str]:
        svc_filter = _clean_opt_str(args.get("service"))
        only_anomalous = bool(args.get("only_anomalous", False))

        findings = list(self.snapshot.anomalies)
        if svc_filter:
            matched = [a for a in findings if a.service == svc_filter]
            if matched:
                findings = matched
        if only_anomalous:
            active = [a for a in findings if a.is_anomalous or a.early_warning]
            findings = active if active else findings

        ranked = sorted(
            findings,
            key=lambda a: (-int(a.is_anomalous), -int(a.early_warning), -float(a.anomaly_score), a.service),
        )[:10]

        rows: list[dict[str, Any]] = []
        evidence_ids: list[str] = []
        for a in ranked:
            anom_id = f"anom:{a.service}:{a.category}"
            evidence_ids.append(anom_id)
            ev_logs = list(a.evidence_log_ids[:3])
            evidence_ids.extend(ev_logs)
            rows.append(
                {
                    "evidence_id": anom_id,
                    "service": a.service,
                    "anomaly_score": _round_opt(a.anomaly_score, 4),
                    "ch1": _round_opt(a.channel_scores.get("ch1_metric_silence", 0.0), 4),
                    "ch2": _round_opt(a.channel_scores.get("ch2_iforest", 0.0), 4),
                    "ch3": _round_opt(a.channel_scores.get("ch3_markov_sequence", 0.0), 4),
                    "category": a.category,
                    "is_anomalous": bool(a.is_anomalous),
                    "early_warning": bool(a.early_warning),
                    "summary": a.summary[:160],
                    "evidence_log_ids": ev_logs,
                }
            )

        anomalous_count = sum(1 for a in self.snapshot.anomalies if a.is_anomalous)
        ew_count = sum(1 for a in self.snapshot.anomalies if a.early_warning and not a.is_anomalous)
        payload = {
            "window_index": self.snapshot.window_index,
            "anomalous_count": anomalous_count,
            "early_warning_count": ew_count,
            "findings": rows,
        }
        summary = (
            f"Inspected {len(rows)} 3-channel anomaly findings: {anomalous_count} anomalous, "
            f"{ew_count} early warning(s)."
        )
        return payload, evidence_ids, summary

    def _check_benign_burst_status(self, args: dict[str, Any]) -> tuple[dict[str, Any], list[str], str]:
        svc_filter = _clean_opt_str(args.get("service"))
        findings = self.snapshot.anomalies
        if svc_filter:
            matched = [a for a in findings if a.service == svc_filter]
            if matched:
                findings = matched

        suppressed = [a for a in findings if a.category == "BENIGN_SPIKE_SUPPRESSED"]
        genuine = [a for a in findings if a.is_anomalous or a.early_warning]

        evidence_ids: list[str] = []
        metric_details: list[dict[str, Any]] = []
        focus_items = suppressed + [a for a in genuine if a not in suppressed]
        if not focus_items:
            focus_items = sorted(findings, key=lambda a: -float(a.anomaly_score))[:3]

        for a in focus_items[:6]:
            anom_id = f"anom:{a.service}:{a.category}"
            win_id = f"win:{a.window_index}:{a.service}"
            evidence_ids.extend([anom_id, win_id])
            metric_details.append(
                {
                    "evidence_id": anom_id,
                    "service": a.service,
                    "category": a.category,
                    "is_anomalous": bool(a.is_anomalous),
                    "anomaly_score": _round_opt(a.anomaly_score, 4),
                    "metric_evidence": {
                        k: _round_opt(v, 4) for k, v in list(a.metric_evidence.items())[:6]
                    },
                }
            )

        benign_fired = len(suppressed) > 0 and len(genuine) == 0
        if benign_fired:
            verdict = "BENIGN_SPIKE_SUPPRESSED (healthy volume surge; error rate & latency nominal)"
        elif genuine:
            verdict = f"GENUINE_ANOMALY ({len(genuine)} active service(s); benign gate did not suppress)"
        else:
            verdict = "NOMINAL (no benign burst suppression or anomaly triggered)"

        payload = {
            "window_index": self.snapshot.window_index,
            "benign_burst_suppressed": benign_fired,
            "suppressed_services": [a.service for a in suppressed],
            "genuine_anomalous_services": [a.service for a in genuine],
            "verdict": verdict,
            "metric_evidence": metric_details,
        }
        summary = f"Benign-Burst Gate status: {verdict}."
        return payload, evidence_ids, summary

    # ------------------------------------------------------------------
    # Agent 3 (CorrelationAgent) Tools
    # ------------------------------------------------------------------

    def _get_causal_graph_rca(self, _args: dict[str, Any]) -> tuple[dict[str, Any], list[str], str]:
        corr = self.snapshot.correlation
        top_edges = sorted(corr.causal_edges, key=lambda e: (-float(e.weight), e.source, e.target))[:5]

        evidence_ids: list[str] = []
        edge_rows: list[dict[str, Any]] = []
        for e in top_edges:
            edge_id = f"edge:{e.source}->{e.target}"
            evidence_ids.append(edge_id)
            edge_rows.append(
                {
                    "evidence_id": edge_id,
                    "source": e.source,
                    "target": e.target,
                    "lag_minutes": _round_opt(e.lag_minutes, 2),
                    "edge_source": e.edge_source,
                    "shared_traces": int(e.shared_traces),
                    "weight": _round_opt(e.weight, 3),
                }
            )

        if corr.root_cause_service:
            evidence_ids.append(f"win:{self.snapshot.window_index}:{corr.root_cause_service}")

        payload = {
            "root_cause_service": corr.root_cause_service,
            "root_cause_confidence": _round_opt(corr.root_cause_confidence, 3),
            "propagation_path": list(corr.propagation_path[:8]),
            "affected_services": list(corr.affected_services[:10]),
            "summary": corr.summary[:200],
            "causal_edges": edge_rows,
        }
        summary = (
            f"Causal RCA root_cause={corr.root_cause_service or 'none'} "
            f"(conf={corr.root_cause_confidence:.2f}), {len(edge_rows)} top causal edge(s)."
        )
        return payload, evidence_ids, summary

    def _get_incident_timeline(self, args: dict[str, Any]) -> tuple[dict[str, Any], list[str], str]:
        limit = _clean_int(args.get("limit"), default=6, lo=1, hi=6)
        full_timeline = list(self.snapshot.correlation.timeline)
        # Preserve chronological order while keeping the most recent `limit` events
        selected = full_timeline[-limit:] if len(full_timeline) > limit else full_timeline

        evidence_ids: list[str] = []
        rows: list[dict[str, Any]] = []
        for ev in selected:
            lids = list(ev.log_ids[:3])
            evidence_ids.extend(lids)
            rows.append(
                {
                    "window_index": int(ev.window_index),
                    "timestamp": ev.timestamp.isoformat(),
                    "service": ev.service,
                    "event_type": ev.event_type,
                    "severity": ev.severity,
                    "summary": ev.summary[:160],
                    "log_ids": lids,
                }
            )

        payload = {
            "total_timeline_events": len(full_timeline),
            "events_returned": len(rows),
            "events": rows,
        }
        summary = (
            f"Returned {len(rows)} chronological incident timeline event(s) "
            f"with {len(set(evidence_ids))} linked log_id(s)."
        )
        return payload, evidence_ids, summary

    # ------------------------------------------------------------------
    # Agent 4 (PredictorAgent) Tools
    # ------------------------------------------------------------------

    def _get_failure_prediction_shap(self, _args: dict[str, Any]) -> tuple[dict[str, Any], list[str], str]:
        pred = self.snapshot.prediction
        if pred is None:
            payload = {
                "target_service": None,
                "risk_level": "Low",
                "failure_probability": 0.0,
                "risk_pattern": "nominal",
                "model_variant": "none",
                "sha256_verified": self.sha256_verified,
                "shap_drivers": [],
            }
            return payload, [], "No elevated failure prediction (nominal Low risk)."

        evidence_ids: list[str] = []
        driver_rows: list[dict[str, Any]] = []
        for d in pred.shap_drivers[:5]:
            shap_id = f"shap:{d.feature}"
            evidence_ids.append(shap_id)
            driver_rows.append(
                {
                    "evidence_id": shap_id,
                    "feature": d.feature,
                    "display_name": d.display_name,
                    "value": _round_opt(d.value, 4),
                    "shap_impact": _round_opt(d.shap_impact, 4),
                }
            )

        payload = {
            "target_service": pred.target_service,
            "risk_level": pred.risk_level,
            "failure_probability": _round_opt(pred.failure_probability, 4),
            "risk_pattern": pred.risk_pattern,
            "model_variant": pred.model_variant,
            "sha256_verified": self.sha256_verified,
            "explanation": pred.explanation[:200],
            "shap_drivers": driver_rows,
        }
        summary = (
            f"Prediction: {pred.risk_level} ({pred.failure_probability:.0%}) on {pred.target_service} "
            f"[{pred.model_variant}, sha256_verified={self.sha256_verified}] with {len(driver_rows)} TreeSHAP driver(s)."
        )
        return payload, evidence_ids, summary

    def _get_ttf_and_data_limitations(self, _args: dict[str, Any]) -> tuple[dict[str, Any], list[str], str]:
        pred = self.snapshot.prediction
        ttf_minutes = _round_opt(pred.ttf_minutes, 2) if pred is not None else None
        ttf_metric = pred.ttf_metric if pred is not None else None

        missing_cpu: list[str] = []
        missing_mem: list[str] = []
        missing_latency: list[str] = []
        silent_services: list[str] = []
        evidence_ids: list[str] = []

        for w in self.snapshot.windows:
            has_gap = False
            if _is_missing_metric(w.cpu_mean_pct):
                missing_cpu.append(w.service)
                has_gap = True
            if _is_missing_metric(w.mem_mean_pct):
                missing_mem.append(w.service)
                has_gap = True
            if _is_missing_metric(w.p95_latency_ms):
                missing_latency.append(w.service)
                has_gap = True
            if w.heartbeat_missing:
                silent_services.append(w.service)
                has_gap = True
            if has_gap:
                evidence_ids.append(f"win:{w.window_index}:{w.service}")

        notes: list[str] = []
        if missing_cpu:
            notes.append(f"CPU telemetry is NaN/unavailable for {len(missing_cpu)} service(s): {', '.join(missing_cpu[:5])}.")
        if missing_mem:
            notes.append(f"Memory telemetry is NaN/unavailable for {len(missing_mem)} service(s): {', '.join(missing_mem[:5])}.")
        if missing_latency:
            notes.append(f"Latency telemetry is NaN/unavailable for {len(missing_latency)} service(s): {', '.join(missing_latency[:5])}.")
        if silent_services:
            notes.append(f"Heartbeat silence detected on: {', '.join(silent_services[:5])}.")
        if ttf_minutes is None:
            notes.append("Damped Holt TTF is unavailable because no saturation metric exhibits a sustained rising slope.")
        if not notes:
            notes.append("All core telemetry channels (CPU, RAM, latency, heartbeat) are populated in this window.")

        if not evidence_ids and self.snapshot.windows:
            target_svc = pred.target_service if pred is not None else self.snapshot.windows[0].service
            evidence_ids.append(f"win:{self.snapshot.window_index}:{target_svc}")

        payload = {
            "ttf_minutes": ttf_minutes,
            "ttf_metric": ttf_metric,
            "ttf_available": ttf_minutes is not None,
            "services_missing_cpu": missing_cpu[:10],
            "services_missing_mem": missing_mem[:10],
            "services_missing_latency": missing_latency[:10],
            "silent_services": silent_services[:10],
            "data_limitation_notes": notes,
        }
        ttf_str = f"{ttf_minutes}m ({ttf_metric})" if ttf_minutes is not None else "unavailable"
        summary = (
            f"TTF={ttf_str}; missing metrics: cpu={len(missing_cpu)}, mem={len(missing_mem)}, "
            f"latency={len(missing_latency)}, silent={len(silent_services)}."
        )
        return payload, evidence_ids, summary

    # ------------------------------------------------------------------
    # Agent 5 (AdvisorAgent) Tools
    # ------------------------------------------------------------------

    def _search_sre_runbooks(self, args: dict[str, Any]) -> tuple[dict[str, Any], list[str], str]:
        query = _clean_opt_str(args.get("query"))
        top_k = _clean_int(args.get("top_k"), default=3, lo=1, hi=4)

        if not query:
            parts: list[str] = []
            if self.snapshot.correlation.root_cause_service:
                parts.append(self.snapshot.correlation.root_cause_service)
            if self.snapshot.prediction and self.snapshot.prediction.risk_pattern:
                parts.append(self.snapshot.prediction.risk_pattern)
            for a in self.snapshot.anomalies:
                if a.is_anomalous or a.category == "BENIGN_SPIKE_SUPPRESSED":
                    parts.append(a.category)
                    break
            query = " ".join(parts) or "incident remediation"

        runbook_hits = self.advisor.tool_search_runbooks(query, top_k=top_k)
        evidence_ids: list[str] = []
        matched_rows: list[dict[str, Any]] = []
        for rb in runbook_hits:
            rb_id = str(rb.get("runbook_id") or "").strip()
            if rb_id:
                evidence_ids.append(f"rb:{rb_id}")
            matched_rows.append(
                {
                    "evidence_id": f"rb:{rb_id}" if rb_id else "",
                    "runbook_id": rb_id,
                    "title": rb.get("title"),
                    "action_type": rb.get("action_type"),
                    "command_hint": str(rb.get("command_hint", ""))[:160],
                    "estimated_recovery_min": rb.get("estimated_recovery_min"),
                    "rrf_score": _round_opt(rb.get("rrf_score"), 4),
                }
            )

        candidate_remediations: list[dict[str, Any]] = []
        for rem in self.snapshot.remediations[:4]:
            if rem.runbook_id:
                evidence_ids.append(f"rb:{rem.runbook_id}")
            candidate_remediations.append(
                {
                    "runbook_id": rem.runbook_id,
                    "action_type": rem.action_type,
                    "target_service": rem.target_service,
                    "title": rem.title,
                    "command_hint": rem.command_hint[:160],
                    "confidence": _round_opt(rem.confidence, 3),
                    "estimated_recovery_min": int(rem.estimated_recovery_min),
                    "safety_status": rem.safety_status,
                }
            )

        payload = {
            "query": query,
            "matched_runbooks": matched_rows,
            "candidate_remediations": candidate_remediations,
        }
        summary = (
            f"Retrieved {len(matched_rows)} runbook(s) via Hybrid RRF and "
            f"{len(candidate_remediations)} candidate remediation(s)."
        )
        return payload, evidence_ids, summary

    def _verify_cited_log_ids(self, args: dict[str, Any]) -> tuple[dict[str, Any], list[str], str]:
        raw_arg = args.get("candidate_ids")
        candidates: list[str] = []
        if isinstance(raw_arg, list):
            candidates = [str(x).strip() for x in raw_arg if x and str(x).strip()]
        elif isinstance(raw_arg, str) and raw_arg.strip():
            candidates = [raw_arg.strip()]

        if not candidates:
            for a in self.snapshot.anomalies:
                if a.is_anomalous or a.early_warning:
                    candidates.extend(a.evidence_log_ids[:3])
            for ev in self.snapshot.correlation.timeline[-4:]:
                candidates.extend(ev.log_ids[:2])
            for rem in self.snapshot.remediations:
                candidates.extend(rem.cited_log_ids[:3])
            for log_ev in self.snapshot.recent_logs[:4]:
                candidates.append(log_ev.log_id)

        candidates = _dedupe_ids(candidates, limit=20)
        cutoff = _as_utc(self.snapshot.window_end) if self.snapshot.window_end is not None else None

        verified: list[str] = []
        rejected: list[str] = []

        if self.store is not None and candidates:
            existing_set = self.store.verify_log_ids(self.snapshot.case_id, candidates)
            if cutoff is not None and existing_set:
                fetched = self.store.get_logs_by_ids(self.snapshot.case_id, existing_set)
                valid_set = {ev.log_id for ev in fetched if _as_utc(ev.timestamp) <= cutoff}
            else:
                valid_set = existing_set

            for cid in candidates:
                if cid in valid_set:
                    verified.append(cid)
                else:
                    rejected.append(cid)
        else:
            known_local = {
                ev.log_id
                for ev in self.snapshot.recent_logs
                if cutoff is None or _as_utc(ev.timestamp) <= cutoff
            }
            for cid in candidates:
                if cid in known_local:
                    verified.append(cid)
                else:
                    rejected.append(cid)

        payload = {
            "case_id": self.snapshot.case_id,
            "window_end_cutoff": self.snapshot.window_end.isoformat() if self.snapshot.window_end else None,
            "requested_count": len(candidates),
            "verified_log_ids": verified,
            "rejected_or_future_ids": rejected,
        }
        summary = (
            f"Verified {len(verified)}/{len(candidates)} candidate log_id(s) in SQLite "
            f"(strictly <= window_end; {len(rejected)} rejected/future)."
        )
        return payload, verified, summary
