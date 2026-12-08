"""True 5-Agent + SafetyValidator LangGraph Two-Step Crew Runner for LogPulse.

Architecture (Two-Step Agentic Pattern with Deterministic Guardrails):
- Pre-step (<10 ms): Runs deterministic `LogPulseOrchestrator.run_window(...)` to produce the
  grounded `IncidentSnapshot` (Drain3 windows, 3-channel anomalies, NetworkX RCA, LightGBM TreeSHAP,
  damped Holt TTF, and Hybrid RRF candidate remediations).
- Nodes 1–5 (`parser_agent` -> `anomaly_agent` -> `correlation_agent` -> `predictor_agent` -> `advisor_agent`):
  Each specialist agent executes `run_two_step_agent(...)`:
    1. Step 1 (Autonomous LLM Tool Calling): Calls local Ollama (`qwen3.5:4b`, `think=false`) with
       ONLY that agent's allowlisted tools, executes requested tools, and fills any omitted baseline
       tools via a deterministic baseline safety-net (`source="baseline_safety_net"`).
    2. Step 2 (Structured Pydantic Synthesis): Calls Ollama with `format=AgentSynthesisPayload`
       (mutually exclusive from `tools`), separating `observed_facts` vs. `hypotheses`, `evidence_ids`,
       `limitations`, `confidence`, and `handoff_note`.
    3. Deterministic Anti-Hallucination Audit: Verifies 100% of cited `evidence_ids` against
       `verified_evidence_pool` (IDs genuinely emitted by executed tools), stripping hallucinations
       and auto-grounding if the LLM omitted valid IDs.
    4. Cross-Agent Error Isolation & Offline Fallback: Any Ollama timeout, connection error, malformed
       JSON, `force_offline=True`, or single-tool error degrades cleanly to a deterministic grounded
       synthesis without crashing downstream agents.
- Node 6 (`safety_validator`): 100% deterministic Python guardrail (NO LLM, immune to prompt injection)
  validating all remediations via `SafetyValidator.validate(..., record_execution=False)` and auditing
  all upstream evidence & tool counts.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from typing import Any, TypedDict

from backend.agents.graph import LogPulseOrchestrator
from backend.agents.specs import get_agent_manifest
from backend.agents.tools import AGENT_TOOL_ALLOWLIST, ToolRegistry
from backend.llm.ollama_client import (
    OllamaClient,
    OllamaStructuredOutputError,
    OllamaUnavailableError,
)
from backend.schemas import (
    AgentInvestigationStep,
    AgentSynthesisPayload,
    CrewInvestigationRequest,
    CrewInvestigationResponse,
    CrewValidationSummary,
    IncidentSnapshot,
    RemediationAction,
    ToolCallRecord,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CrewAgentConfig:
    """Static definition for one LLM-powered specialist agent in the 5-agent crew."""

    agent_id: str
    agent_name: str
    step_order: int
    allowed_tools: tuple[str, ...]
    baseline_tools: tuple[str, ...]


CREW_AGENT_CONFIGS: tuple[CrewAgentConfig, ...] = (
    CrewAgentConfig(
        agent_id="parser_agent",
        agent_name="Agent 1: Log Analysis Agent",
        step_order=1,
        allowed_tools=tuple(AGENT_TOOL_ALLOWLIST["parser_agent"]),
        baseline_tools=("get_window_telemetry", "query_window_logs"),
    ),
    CrewAgentConfig(
        agent_id="anomaly_agent",
        agent_name="Agent 2: Anomaly Detection Agent",
        step_order=2,
        allowed_tools=tuple(AGENT_TOOL_ALLOWLIST["anomaly_agent"]),
        baseline_tools=("get_anomaly_findings", "check_benign_burst_status"),
    ),
    CrewAgentConfig(
        agent_id="correlation_agent",
        agent_name="Agent 3: Root-Cause Correlation Agent",
        step_order=3,
        allowed_tools=tuple(AGENT_TOOL_ALLOWLIST["correlation_agent"]),
        baseline_tools=("get_causal_graph_rca", "get_incident_timeline"),
    ),
    CrewAgentConfig(
        agent_id="predictor_agent",
        agent_name="Agent 4: Failure Prediction & XAI Agent",
        step_order=4,
        allowed_tools=tuple(AGENT_TOOL_ALLOWLIST["predictor_agent"]),
        baseline_tools=("get_failure_prediction_shap", "get_ttf_and_data_limitations"),
    ),
    CrewAgentConfig(
        agent_id="advisor_agent",
        agent_name="Agent 5: Remediation & SRE Advisor Agent",
        step_order=5,
        allowed_tools=tuple(AGENT_TOOL_ALLOWLIST["advisor_agent"]),
        baseline_tools=("search_sre_runbooks", "verify_cited_log_ids"),
    ),
)

_CONFIG_BY_ID: dict[str, CrewAgentConfig] = {cfg.agent_id: cfg for cfg in CREW_AGENT_CONFIGS}


class CrewGraphState(TypedDict, total=False):
    """Typed LangGraph state passed sequentially across all 6 crew nodes."""

    case_id: str
    window_index: int
    question: str
    ollama_model: str
    ollama_timeout_seconds: float
    force_offline: bool
    air_gap_mode: bool
    safety_confidence_clamp: float
    restart_cooldown_minutes: int
    snapshot: IncidentSnapshot
    tool_registry: ToolRegistry
    verified_evidence_pool: set[str]
    steps: list[AgentInvestigationStep]
    handoff_notes: dict[str, str]
    validated_remediations: list[RemediationAction]
    safety_stats: dict[str, int]


def _dedupe_preserve(items: list[str], limit: int | None = None) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for x in items:
        s = str(x).strip()
        if s and s not in seen:
            seen.add(s)
            out.append(s)
            if limit is not None and len(out) >= limit:
                break
    return out


def _compact_json(obj: Any, max_chars: int = 3200) -> str:
    raw = json.dumps(obj, ensure_ascii=False, separators=(",", ":"), default=str)
    if len(raw) <= max_chars:
        return raw
    return raw[: max_chars - 3] + "..."


def _synthesize_deterministic_payload(
    agent_id: str,
    tool_calls: list[ToolCallRecord],
    step_evidence_ids: list[str],
    snapshot: IncidentSnapshot,
    extra_limitations: list[str],
) -> AgentSynthesisPayload:
    """Build a grounded, structured `AgentSynthesisPayload` deterministically from executed tool outputs."""
    by_tool: dict[str, dict[str, Any]] = {
        tc.tool_name: tc.result_payload for tc in tool_calls if tc.status == "ok"
    }
    observed_facts: list[str] = []
    hypotheses: list[str] = []
    limitations: list[str] = list(extra_limitations)
    confidence = 0.80
    summary = ""
    handoff_note = ""

    if agent_id == "parser_agent":
        tel = by_tool.get("get_window_telemetry", {})
        logs = by_tool.get("query_window_logs", {})
        rows = tel.get("telemetry", [])
        log_rows = logs.get("logs", [])
        if rows:
            top = rows[0]
            observed_facts.append(
                f"Window W{snapshot.window_index} covers {tel.get('total_services_in_window', len(rows))} service(s); "
                f"highest-signal service '{top['service']}' has error_rate={top.get('error_rate')}, "
                f"p95_latency_ms={top.get('p95_latency_ms')}, log_volume={top.get('log_volume')}, "
                f"heartbeat_missing={top.get('heartbeat_missing')}."
            )
            missing_any = [
                r["service"]
                for r in rows
                if r.get("cpu_mean_pct") is None or r.get("mem_mean_pct") is None
            ]
            if missing_any:
                limitations.append(
                    f"CPU/RAM metrics are partially unavailable (NaN) on: {', '.join(missing_any[:4])}."
                )
        observed_facts.append(
            f"SQLite log query (<= window_end) matched {logs.get('total_matches', 0)} log(s); "
            f"sampled {len(log_rows)} event(s) with Drain3 template provenance."
        )
        if log_rows:
            first_log = log_rows[0]
            observed_facts.append(
                f"Recent sample [{first_log['severity']}] on '{first_log['service']}' ({first_log['log_id']}): "
                f"{str(first_log['message'])[:100]}"
            )
        if rows and (rows[0].get("error_rate") or 0) > 0.05:
            hypotheses.append(
                f"Elevated error rate on '{rows[0]['service']}' may indicate active service degradation requiring 3-channel anomaly scoring."
            )
        elif rows and rows[0].get("heartbeat_missing"):
            hypotheses.append(
                f"Missing heartbeat on '{rows[0]['service']}' suggests a silent pod/process stall rather than ordinary load."
            )
        else:
            hypotheses.append(
                "Telemetry appears within baseline bounds unless multivariate IsolationForest or Markov transitions flag a hidden shift."
            )
        summary = (
            f"Parsed W{snapshot.window_index} telemetry across {len(rows)} service(s) and verified "
            f"{len(log_rows)} SQLite log sample(s) strictly at or before window_end."
        )
        top_svc = rows[0]["service"] if rows else "cluster"
        handoff_note = (
            f"Inspect 3-channel anomaly scores and benign-burst gate prioritizing '{top_svc}' at W{snapshot.window_index}."
        )
        confidence = 0.88

    elif agent_id == "anomaly_agent":
        af = by_tool.get("get_anomaly_findings", {})
        bb = by_tool.get("check_benign_burst_status", {})
        findings = af.get("findings", [])
        anom_cnt = int(af.get("anomalous_count", 0))
        ew_cnt = int(af.get("early_warning_count", 0))
        verdict = str(bb.get("verdict", "NOMINAL"))

        observed_facts.append(
            f"3-channel detector reported {anom_cnt} anomalous service(s) and {ew_cnt} early warning(s) at W{snapshot.window_index}."
        )
        if findings:
            top = findings[0]
            observed_facts.append(
                f"Top finding: '{top['service']}' category={top['category']} score={top['anomaly_score']} "
                f"(ch1={top['ch1']}, ch2={top['ch2']}, ch3={top['ch3']})."
            )
        observed_facts.append(f"Benign-Burst Gate verdict: {verdict}.")
        if bb.get("benign_burst_suppressed"):
            hypotheses.append(
                "High traffic volume is likely a scheduled/healthy batch burst because error rate, latency, and unseen templates stayed nominal."
            )
            confidence = 0.90
        elif anom_cnt > 0 or ew_cnt > 0:
            top_svc = findings[0]["service"] if findings else "unknown"
            hypotheses.append(
                f"Genuine operational degradation is underway starting around '{top_svc}'; cross-service correlation is needed to distinguish root cause from downstream victims."
            )
            confidence = 0.86
        else:
            hypotheses.append("No statistically significant anomaly detected; services appear healthy in this window.")
            confidence = 0.85
        if not findings:
            limitations.append("No anomaly findings were populated for this window.")
        summary = f"Anomaly audit at W{snapshot.window_index}: {anom_cnt} anomalous, {ew_cnt} early warning(s); {verdict}."
        handoff_note = (
            f"Correlate anomalous services ({', '.join(bb.get('genuine_anomalous_services', [])[:4]) or 'none'}) "
            "using causal graph edges and chronological timeline."
        )

    elif agent_id == "correlation_agent":
        rca = by_tool.get("get_causal_graph_rca", {})
        tl = by_tool.get("get_incident_timeline", {})
        root = rca.get("root_cause_service")
        root_conf = float(rca.get("root_cause_confidence") or 0.0)
        path = rca.get("propagation_path") or []
        edges = rca.get("causal_edges") or []
        events = tl.get("events") or []

        observed_facts.append(
            f"NetworkX causal DAG identified root_cause_service='{root or 'none'}' (confidence={root_conf:.2f}) "
            f"affecting {len(rca.get('affected_services') or [])} service(s)."
        )
        if path:
            observed_facts.append(f"Observed propagation path: {' -> '.join(path)}.")
        if edges:
            e0 = edges[0]
            observed_facts.append(
                f"Strongest causal edge: {e0['source']} -> {e0['target']} "
                f"(source={e0['edge_source']}, lag={e0['lag_minutes']}m, shared_traces={e0['shared_traces']})."
            )
        observed_facts.append(f"Compiled {len(events)} chronological timeline event(s) for active incident windows.")

        if root:
            hypotheses.append(
                f"Fault likely originated in '{root}' and propagated downstream along {' -> '.join(path) if path else root} due to upstream temporal precedence."
            )
            confidence = max(0.55, min(0.95, root_conf or 0.82))
        else:
            hypotheses.append("No cross-service failure cascade is active in this window.")
            confidence = 0.84
        if not edges:
            limitations.append("No directed trace or topology causal edges were active in this window.")
        summary = (
            f"RCA isolated '{root or 'none'}' (conf={root_conf:.2f}) across "
            f"{len(rca.get('affected_services') or [])} affected service(s) with {len(edges)} top causal edge(s)."
        )
        handoff_note = (
            f"Assess 15-minute failure risk, exact TreeSHAP drivers, and TTF focused on '{root or 'cluster'}'."
        )

    elif agent_id == "predictor_agent":
        pred = by_tool.get("get_failure_prediction_shap", {})
        ttf = by_tool.get("get_ttf_and_data_limitations", {})
        risk = pred.get("risk_level", "Low")
        prob = float(pred.get("failure_probability") or 0.0)
        target = pred.get("target_service") or "cluster"
        drivers = pred.get("shap_drivers") or []
        ttf_min = ttf.get("ttf_minutes")
        ttf_metric = ttf.get("ttf_metric")

        observed_facts.append(
            f"LightGBM ({pred.get('model_variant')}, sha256_verified={pred.get('sha256_verified')}) "
            f"scored '{target}' as {risk} risk (failure_probability={prob:.2%}, pattern={pred.get('risk_pattern')})."
        )
        if drivers:
            drv_txt = ", ".join(
                f"{d['display_name']} (val={d['value']}, shap={d['shap_impact']:+.3f})"
                for d in drivers[:3]
            )
            observed_facts.append(f"Top exact TreeSHAP drivers: {drv_txt}.")
        if ttf_min is not None:
            observed_facts.append(f"Damped Holt TTF estimate: {ttf_min} min via metric '{ttf_metric}'.")
        else:
            observed_facts.append("Damped Holt TTF is currently unavailable (no sustained monotonic saturation slope).")

        for note in ttf.get("data_limitation_notes") or []:
            if note not in limitations:
                limitations.append(str(note))

        if risk in {"High", "Medium"}:
            hypotheses.append(
                f"Without intervention, '{target}' faces elevated probability ({prob:.0%}) of service failure within the 15-minute prediction horizon."
            )
            confidence = max(0.65, min(0.95, prob))
        else:
            hypotheses.append("Current feature attributions indicate low immediate outage probability.")
            confidence = 0.85
        summary = (
            f"Predicted {risk} failure risk ({prob:.0%}) for '{target}' [{pred.get('risk_pattern')}] "
            f"with {len(drivers)} exact TreeSHAP driver(s)."
        )
        handoff_note = (
            f"Retrieve grounded SRE runbooks and verify SQLite log citations for '{target}' ({risk} risk, pattern={pred.get('risk_pattern')})."
        )

    else:  # advisor_agent
        rb = by_tool.get("search_sre_runbooks", {})
        ver = by_tool.get("verify_cited_log_ids", {})
        matched = rb.get("matched_runbooks") or []
        cands = rb.get("candidate_remediations") or []
        ver_ids = ver.get("verified_log_ids") or []
        rej_ids = ver.get("rejected_or_future_ids") or []

        if cands:
            c0 = cands[0]
            observed_facts.append(
                f"Top candidate remediation ({c0.get('runbook_id')}): {c0.get('title')} on '{c0.get('target_service')}' "
                f"— action_type={c0.get('action_type')}, confidence={c0.get('confidence')}, "
                f"est_recovery={c0.get('estimated_recovery_min')}m."
            )
        elif matched:
            m0 = matched[0]
            observed_facts.append(
                f"Top Hybrid RRF runbook match ({m0.get('runbook_id')}): {m0.get('title')} (rrf={m0.get('rrf_score')})."
            )
        else:
            observed_facts.append("No intrusive remediation actions are required for this window.")

        observed_facts.append(
            f"SQLite citation audit verified {len(ver_ids)} log_id(s) strictly <= window_end "
            f"({len(rej_ids)} rejected/future)."
        )
        if rej_ids:
            limitations.append(
                f"Excluded {len(rej_ids)} unverified or future-window log_id(s) from citations."
            )

        if cands:
            c0 = cands[0]
            hypotheses.append(
                f"Executing {c0.get('runbook_id')} ({c0.get('action_type')}) after deterministic SafetyValidator review is expected to stabilize '{c0.get('target_service')}' in ~{c0.get('estimated_recovery_min')}m."
            )
            confidence = max(0.65, min(0.94, float(c0.get("confidence") or 0.80)))
        else:
            hypotheses.append("Passive monitoring is sufficient; triggering restarts could cause unnecessary churn.")
            confidence = 0.88

        root_lbl = snapshot.correlation.root_cause_service or (
            snapshot.prediction.target_service if snapshot.prediction else "cluster"
        )
        risk_lbl = snapshot.prediction.risk_level if snapshot.prediction else "Low"
        top_rb = cands[0].get("runbook_id") if cands else (matched[0].get("runbook_id") if matched else "none")
        summary = (
            f"Executive Assessment (W{snapshot.window_index}): {risk_lbl} risk centered on '{root_lbl}'; "
            f"recommended runbook {top_rb} backed by {len(ver_ids)} SQLite-verified log_id(s) pending SafetyValidator gate."
        )
        handoff_note = (
            "Submit candidate remediations and verified citations to deterministic SafetyValidator for final approval/clamping."
        )

    if not observed_facts:
        observed_facts = [tc.result_summary for tc in tool_calls if tc.result_summary] or [
            f"Completed deterministic tool inspection for {agent_id}."
        ]

    return AgentSynthesisPayload(
        summary=summary,
        observed_facts=observed_facts,
        hypotheses=hypotheses,
        evidence_ids=_dedupe_preserve(step_evidence_ids, limit=8),
        limitations=_dedupe_preserve(limitations, limit=6),
        confidence=round(max(0.0, min(1.0, confidence)), 3),
        handoff_note=handoff_note,
    )


def run_two_step_agent(
    config: CrewAgentConfig,
    state: CrewGraphState,
    ollama_client: OllamaClient,
) -> dict[str, Any]:
    """Execute one CrewAI-style specialist agent using Step 1 (tools) -> Step 2 (structured JSON) -> Python audit."""
    t0 = time.perf_counter()
    snapshot: IncidentSnapshot = state["snapshot"]
    tool_registry: ToolRegistry = state["tool_registry"]
    verified_pool: set[str] = set(state.get("verified_evidence_pool", set()))
    handoff_notes: dict[str, str] = dict(state.get("handoff_notes", {}))
    steps: list[AgentInvestigationStep] = list(state.get("steps", []))

    offline = bool(state.get("force_offline", False) or state.get("air_gap_mode", False))
    ollama_model = str(state.get("ollama_model") or ollama_client.model)
    manifest = get_agent_manifest(
        config.agent_id,
        ollama_model=ollama_model,
        ollama_base_url=ollama_client.base_url,
        ollama_timeout_seconds=ollama_client.timeout_seconds,
        air_gap_mode=offline,
    )

    allowed_tools = list(config.allowed_tools)
    tool_calls: list[ToolCallRecord] = []
    step_evidence_ids: list[str] = []
    called_ok_tools: set[str] = set()
    extra_limitations: list[str] = []
    validation_notes: list[str] = []
    had_tool_error = False
    llm_step1_failed = False
    llm_error_reason: str | None = None

    # ------------------------------------------------------------------
    # Step 1: Autonomous LLM Tool Calling (mutually exclusive from format)
    # ------------------------------------------------------------------
    if not offline:
        tool_schemas = tool_registry.get_ollama_tool_schemas(allowed_tools)
        step1_system = (
            f"ROLE: {manifest.role}\n"
            f"BACKSTORY: {manifest.backstory}\n"
            f"{manifest.system_prompt}\n"
            "STEP 1 INSTRUCTION: Call your allowlisted read-only tools to gather evidence before drawing conclusions. "
            f"Allowed tools: {', '.join(allowed_tools)}."
        )
        prior_notes_txt = (
            _compact_json(handoff_notes, max_chars=900) if handoff_notes else "None (first agent in crew)."
        )
        step1_user = (
            f"Case: {state['case_id']} | Window: W{state['window_index']}\n"
            f"Operator Question: {state['question']}\n"
            f"Prior Agent Handoffs: {prior_notes_txt}\n"
            "Invoke the relevant allowlisted tools now."
        )
        try:
            requested_calls, _ = ollama_client.generate_with_tools(
                system_prompt=step1_system,
                user_prompt=step1_user,
                tools=tool_schemas,
            )
            seen_call_keys: set[str] = set()
            for req_call in requested_calls[:4]:
                t_name = str(req_call.get("name", "")).strip()
                t_args = req_call.get("arguments")
                if not isinstance(t_args, dict):
                    t_args = {}
                call_key = f"{t_name}:{json.dumps(t_args, sort_keys=True, default=str)}"
                if not t_name or call_key in seen_call_keys:
                    continue
                seen_call_keys.add(call_key)

                tc_t0 = time.perf_counter()
                try:
                    payload, emitted_ids, one_line = tool_registry.execute(t_name, t_args, allowed_tools)
                    tc_ms = round((time.perf_counter() - tc_t0) * 1000.0, 2)
                    tool_calls.append(
                        ToolCallRecord(
                            tool_name=t_name,
                            arguments=t_args,
                            source="llm_requested",
                            status="ok",
                            latency_ms=tc_ms,
                            result_summary=one_line,
                            result_payload=payload,
                            emitted_evidence_ids=emitted_ids,
                        )
                    )
                    called_ok_tools.add(t_name)
                    step_evidence_ids.extend(emitted_ids)
                    verified_pool.update(emitted_ids)
                except Exception as exc:
                    tc_ms = round((time.perf_counter() - tc_t0) * 1000.0, 2)
                    had_tool_error = True
                    tool_calls.append(
                        ToolCallRecord(
                            tool_name=t_name,
                            arguments=t_args,
                            source="llm_requested",
                            status="error",
                            latency_ms=tc_ms,
                            result_summary=f"Tool call rejected/failed: {exc}",
                            result_payload={"error": str(exc)},
                            emitted_evidence_ids=[],
                        )
                    )
                    extra_limitations.append(f"Tool '{t_name}' failed or was rejected: {exc}")
                    validation_notes.append(f"Allowlist/execution guard caught error on '{t_name}'.")
        except (OllamaUnavailableError, Exception) as exc:
            llm_step1_failed = True
            llm_error_reason = str(exc)
            validation_notes.append(f"Step 1 Ollama unavailable ({exc}); degraded to deterministic offline fallback.")

    # Baseline Safety-Net: ensure every critical baseline tool runs at least once
    for b_tool in config.baseline_tools:
        if b_tool in called_ok_tools:
            continue
        tc_t0 = time.perf_counter()
        try:
            payload, emitted_ids, one_line = tool_registry.execute(b_tool, {}, allowed_tools)
            tc_ms = round((time.perf_counter() - tc_t0) * 1000.0, 2)
            tool_calls.append(
                ToolCallRecord(
                    tool_name=b_tool,
                    arguments={},
                    source="baseline_safety_net",
                    status="ok",
                    latency_ms=tc_ms,
                    result_summary=one_line,
                    result_payload=payload,
                    emitted_evidence_ids=emitted_ids,
                )
            )
            called_ok_tools.add(b_tool)
            step_evidence_ids.extend(emitted_ids)
            verified_pool.update(emitted_ids)
        except Exception as exc:
            tc_ms = round((time.perf_counter() - tc_t0) * 1000.0, 2)
            had_tool_error = True
            tool_calls.append(
                ToolCallRecord(
                    tool_name=b_tool,
                    arguments={},
                    source="baseline_safety_net",
                    status="error",
                    latency_ms=tc_ms,
                    result_summary=f"Baseline tool error: {exc}",
                    result_payload={"error": str(exc)},
                    emitted_evidence_ids=[],
                )
            )
            extra_limitations.append(f"Baseline tool '{b_tool}' failed: {exc}")
            validation_notes.append(f"Baseline safety-net caught error on '{b_tool}'; continuing crew.")

    step_evidence_ids = _dedupe_preserve(step_evidence_ids)

    # ------------------------------------------------------------------
    # Step 2: Structured Pydantic Synthesis (mutually exclusive from tools)
    # ------------------------------------------------------------------
    synthesis: AgentSynthesisPayload | None = None
    execution_tier: str = "deterministic_offline"
    status: str = "fallback"
    llm_model_label = "deterministic_offline_fallback"

    if not offline and not llm_step1_failed:
        step2_system = (
            f"ROLE: {manifest.role}\n"
            f"BACKSTORY: {manifest.backstory}\n"
            "STEP 2 SYNTHESIS RULES:\n"
            "1. Return ONLY valid JSON matching the requested schema.\n"
            "2. Separate `observed_facts` (strictly verbatim from tool_outputs) from `hypotheses` (inferred reasoning, NOT proven facts).\n"
            "3. In `evidence_ids`, cite ONLY exact IDs from `allowed_evidence_ids`. NEVER invent IDs.\n"
            "4. Explicitly report any missing metrics, NaN fields, or tool failures in `limitations`.\n"
            "5. Provide a concise 1-sentence `handoff_note` for the next specialist agent.\n"
            "6. Keep JSON compact: 2-3 crisp `observed_facts` (<=18 words each), 1-2 `hypotheses`, max 5 `evidence_ids`, and a 1-sentence `summary`."
        )
        compact_outputs = [
            {
                "tool": tc.tool_name,
                "status": tc.status,
                "summary": tc.result_summary,
                "payload": tc.result_payload,
            }
            for tc in tool_calls
        ]
        allowed_ev_for_prompt = _dedupe_preserve(
            step_evidence_ids + sorted(verified_pool)[:12], limit=24
        )
        step2_user = (
            f"Case: {state['case_id']} | Window: W{state['window_index']}\n"
            f"Question: {state['question']}\n"
            f"Prior Handoffs: {_compact_json(handoff_notes, max_chars=700)}\n"
            f"allowed_evidence_ids: {json.dumps(allowed_ev_for_prompt)}\n"
            f"tool_outputs: {_compact_json(compact_outputs, max_chars=3600)}"
        )
        try:
            synthesis = ollama_client.generate_structured(
                system_prompt=step2_system,
                user_prompt=step2_user,
                response_model=AgentSynthesisPayload,
            )
            execution_tier = "local_ollama"
            status = "degraded" if had_tool_error else "ok"
            llm_model_label = f"ollama/{ollama_model}"
        except (OllamaUnavailableError, OllamaStructuredOutputError, Exception) as exc:
            llm_error_reason = str(exc)
            validation_notes.append(
                f"Step 2 structured synthesis failed ({exc}); fell back to deterministic offline synthesizer."
            )

    if synthesis is None:
        synthesis = _synthesize_deterministic_payload(
            agent_id=config.agent_id,
            tool_calls=tool_calls,
            step_evidence_ids=step_evidence_ids,
            snapshot=snapshot,
            extra_limitations=extra_limitations,
        )
        execution_tier = "deterministic_offline"
        status = "degraded" if had_tool_error else "fallback"
        llm_model_label = "deterministic_offline_fallback"
        if offline:
            validation_notes.append("Executed in deterministic offline mode (force_offline or AIR_GAP_MODE).")
        elif llm_error_reason and not any("fallback" in n.lower() for n in validation_notes):
            validation_notes.append(f"Deterministic offline fallback active ({llm_error_reason}).")

    # ------------------------------------------------------------------
    # Deterministic Anti-Hallucination Evidence Audit (Python)
    # ------------------------------------------------------------------
    cited_raw = _dedupe_preserve(list(synthesis.evidence_ids))
    verified_ev = [eid for eid in cited_raw if eid in verified_pool]
    stripped_ev = [eid for eid in cited_raw if eid not in verified_pool]

    if stripped_ev:
        validation_notes.append(
            f"Anti-hallucination audit stripped {len(stripped_ev)} unverified evidence ID(s): {', '.join(stripped_ev[:4])}."
        )
    if not verified_ev and step_evidence_ids:
        verified_ev = step_evidence_ids[:4]
        validation_notes.append(
            f"Auto-attached {len(verified_ev)} verified evidence ID(s) from Step 1 tool outputs (LLM cited 0 valid IDs)."
        )
    elif verified_ev:
        validation_notes.append(
            f"Verified {len(verified_ev)} cited evidence ID(s) against executed tool pool."
        )

    observed_facts = _dedupe_preserve(list(synthesis.observed_facts))
    if not observed_facts:
        observed_facts = [tc.result_summary for tc in tool_calls if tc.status == "ok"][:3] or [
            f"Executed {len(tool_calls)} allowlisted tool(s) for {config.agent_name}."
        ]
        validation_notes.append("Populated observed_facts from tool summaries (LLM returned empty list).")

    limitations = _dedupe_preserve([*synthesis.limitations, *extra_limitations])
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    step = AgentInvestigationStep(
        agent_id=config.agent_id,
        agent_name=config.agent_name,
        step_order=config.step_order,
        role=manifest.role,
        backstory=manifest.backstory,
        system_prompt=manifest.system_prompt,
        llm_model=llm_model_label,
        execution_tier=execution_tier,  # type: ignore[arg-type]
        status=status,  # type: ignore[arg-type]
        latency_ms=elapsed_ms,
        tools_allowed=allowed_tools,
        tool_calls=tool_calls,
        summary=synthesis.summary.strip() or f"{config.agent_name} completed investigation.",
        observed_facts=observed_facts,
        hypotheses=_dedupe_preserve(list(synthesis.hypotheses)),
        verified_evidence_ids=verified_ev,
        stripped_evidence_ids=stripped_ev,
        limitations=limitations,
        confidence=round(max(0.0, min(1.0, float(synthesis.confidence))), 3),
        handoff_note=synthesis.handoff_note.strip() or f"Handoff from {config.agent_name}.",
        validation_notes=validation_notes,
    )

    handoff_notes[config.agent_id] = step.handoff_note
    steps.append(step)
    return {
        "verified_evidence_pool": verified_pool,
        "handoff_notes": handoff_notes,
        "steps": steps,
    }


def safety_validator_node(
    state: CrewGraphState,
    orchestrator: LogPulseOrchestrator,
) -> dict[str, Any]:
    """Node 6: 100% deterministic Python guardrail (NO LLM) auditing remediations & upstream evidence."""
    t0 = time.perf_counter()
    snapshot: IncidentSnapshot = state["snapshot"]
    steps: list[AgentInvestigationStep] = list(state.get("steps", []))
    handoff_notes: dict[str, str] = dict(state.get("handoff_notes", {}))
    verified_pool: set[str] = set(state.get("verified_evidence_pool", set()))

    manifest = get_agent_manifest("safety_validator_agent")

    # Collect real fallback log_ids strictly from snapshot anomalies/logs
    fallback_log_ids: list[str] = []
    for a in snapshot.anomalies:
        if a.is_anomalous or a.early_warning:
            fallback_log_ids.extend(a.evidence_log_ids[:3])
    for ev in snapshot.recent_logs[:4]:
        fallback_log_ids.append(ev.log_id)
    fallback_log_ids = _dedupe_preserve(fallback_log_ids, limit=8)

    validated_actions, safety_stats = orchestrator.safety_validator.validate(
        case_id=state["case_id"],
        window_index=state["window_index"],
        actions=list(snapshot.remediations),
        fallback_log_ids=fallback_log_ids,
        confidence_clamp=state.get("safety_confidence_clamp"),
        restart_cooldown_minutes=state.get("restart_cooldown_minutes"),
        record_execution=False,
    )

    # Audit upstream Agents 1–5 evidence & tool counts
    upstream_verified = sum(len(s.verified_evidence_ids) for s in steps)
    upstream_stripped = sum(len(s.stripped_evidence_ids) for s in steps)
    llm_tools = sum(1 for s in steps for tc in s.tool_calls if tc.source == "llm_requested")
    safety_net_tools = sum(1 for s in steps for tc in s.tool_calls if tc.source == "baseline_safety_net")

    observed_facts: list[str] = [
        (
            f"SafetyValidator policy gate audited {len(validated_actions)} remediation(s): "
            f"approved={safety_stats['approved']}, clamped={safety_stats['clamped']}, "
            f"blocked={safety_stats['blocked']}, stripped_action_citations={safety_stats['stripped_citations']}."
        ),
        (
            f"Cross-crew evidence audit across {len(steps)} upstream agent(s): "
            f"{upstream_verified} verified evidence ID(s), {upstream_stripped} hallucinated ID(s) stripped; "
            f"tools invoked: {llm_tools} LLM-requested, {safety_net_tools} baseline safety-net."
        ),
    ]
    safety_evidence_ids: list[str] = []
    for act in validated_actions:
        observed_facts.append(
            f"[{act.safety_status}] {act.runbook_id or act.action_id} ({act.action_type} on '{act.target_service}'): "
            f"{act.safety_reason}"
        )
        safety_evidence_ids.extend(act.cited_log_ids[:3])
        if act.runbook_id:
            safety_evidence_ids.append(f"rb:{act.runbook_id}")
    if not safety_evidence_ids:
        safety_evidence_ids = sorted(verified_pool)[:4]
    safety_evidence_ids = _dedupe_preserve(safety_evidence_ids, limit=8)

    validation_notes = [
        "100% deterministic Python policy engine (0 LLM calls; immune to prompt injection).",
        f"Remediations audited with record_execution=False: approved={safety_stats['approved']}, clamped={safety_stats['clamped']}, blocked={safety_stats['blocked']}.",
        f"Upstream hallucination audit: {upstream_stripped} unverified ID(s) stripped across Agents 1-5.",
    ]

    summary = (
        f"Deterministic SafetyValidator audited {len(validated_actions)} remediation(s) "
        f"(approved={safety_stats['approved']}, clamped={safety_stats['clamped']}, blocked={safety_stats['blocked']}) "
        f"and verified {upstream_verified} upstream evidence ID(s) ({upstream_stripped} hallucinated stripped)."
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    guardrail_step = AgentInvestigationStep(
        agent_id="safety_validator_agent",
        agent_name="Guardrail: SafetyValidator",
        step_order=6,
        role=manifest.role,
        backstory=manifest.backstory,
        system_prompt=manifest.system_prompt,
        llm_model="none (deterministic Python policy engine)",
        execution_tier="deterministic_guardrail",
        status="ok",
        latency_ms=elapsed_ms,
        tools_allowed=[
            "sqlite_citation_verifier",
            "action_allowlist_and_destructive_blocker",
            "tier0_blast_radius_and_confidence_clamper",
            "restart_antiflapping_cooldown",
        ],
        tool_calls=[],
        summary=summary,
        observed_facts=observed_facts,
        hypotheses=[],
        verified_evidence_ids=safety_evidence_ids,
        stripped_evidence_ids=[],
        limitations=[],
        confidence=1.0,
        handoff_note="Investigation complete; all remediations and citations passed deterministic safety gating.",
        validation_notes=validation_notes,
    )

    handoff_notes["safety_validator_agent"] = guardrail_step.handoff_note
    steps.append(guardrail_step)
    return {
        "steps": steps,
        "handoff_notes": handoff_notes,
        "validated_remediations": validated_actions,
        "safety_stats": safety_stats,
    }


class AgenticCrewRunner:
    """6-node LangGraph `StateGraph` orchestrator running 5 two-step LLM agents + deterministic SafetyValidator."""

    def __init__(self, orchestrator: LogPulseOrchestrator) -> None:
        self.orchestrator = orchestrator
        self._compiled_graph: Any = self._build_langgraph()

    @property
    def orchestrator_label(self) -> str:
        return (
            "langgraph_crew_stategraph"
            if self._compiled_graph is not None
            else "sequential_crew_fallback"
        )

    def _make_ollama_client(self, state: CrewGraphState) -> OllamaClient:
        return OllamaClient(
            base_url=self.orchestrator.settings.ollama_base_url,
            model=str(state.get("ollama_model") or self.orchestrator.settings.ollama_model),
            timeout_seconds=float(
                state.get("ollama_timeout_seconds")
                or self.orchestrator.settings.ollama_agent_timeout_seconds
            ),
        )

    def _make_agent_node(self, agent_id: str) -> Any:
        cfg = _CONFIG_BY_ID[agent_id]

        def _node(state: CrewGraphState) -> dict[str, Any]:
            client = self._make_ollama_client(state)
            return run_two_step_agent(cfg, state, client)

        return _node

    def _node_safety(self, state: CrewGraphState) -> dict[str, Any]:
        return safety_validator_node(state, self.orchestrator)

    def _build_langgraph(self) -> Any:
        try:
            from langgraph.graph import END, START, StateGraph

            graph = StateGraph(CrewGraphState)
            for cfg in CREW_AGENT_CONFIGS:
                graph.add_node(cfg.agent_id, self._make_agent_node(cfg.agent_id))
            graph.add_node("safety_validator", self._node_safety)

            graph.add_edge(START, "parser_agent")
            graph.add_edge("parser_agent", "anomaly_agent")
            graph.add_edge("anomaly_agent", "correlation_agent")
            graph.add_edge("correlation_agent", "predictor_agent")
            graph.add_edge("predictor_agent", "advisor_agent")
            graph.add_edge("advisor_agent", "safety_validator")
            graph.add_edge("safety_validator", END)
            return graph.compile()
        except Exception as exc:
            logger.warning(
                "Failed to compile Crew LangGraph StateGraph (%s); using sequential fallback.", exc
            )
            return None

    def _run_sequential(self, state: CrewGraphState) -> CrewGraphState:
        cur: CrewGraphState = dict(state)
        for cfg in CREW_AGENT_CONFIGS:
            client = self._make_ollama_client(cur)
            cur.update(run_two_step_agent(cfg, cur, client))
        cur.update(safety_validator_node(cur, self.orchestrator))
        return cur

    def investigate(
        self,
        case_id: str,
        request: CrewInvestigationRequest,
        air_gap_mode: bool = False,
        ollama_model: str | None = None,
        ollama_timeout_seconds: float | None = None,
        safety_confidence_clamp: float | None = None,
        restart_cooldown_minutes: int | None = None,
    ) -> CrewInvestigationResponse:
        """Run the end-to-end 5-agent two-step LLM crew + deterministic SafetyValidator on a case window."""
        t0 = time.perf_counter()

        entry = self.orchestrator.get_case_entry(case_id)
        if request.window_index is not None:
            w_idx = request.window_index
        elif entry.summary.failure_window_index is not None:
            w_idx = int(entry.summary.failure_window_index)
        else:
            w_idx = max(entry.summary.total_windows - 1, 0)

        # Deterministic analytics/ML pre-step (<10 ms)
        snapshot = self.orchestrator.run_window(
            case_id=case_id,
            window_index=w_idx,
            air_gap_mode=air_gap_mode,
            safety_confidence_clamp=safety_confidence_clamp,
            restart_cooldown_minutes=restart_cooldown_minutes,
        )

        selected_model = (
            request.ollama_model.strip()
            if request.ollama_model and request.ollama_model.strip()
            else (ollama_model or self.orchestrator.settings.ollama_model)
        )
        timeout_sec = (
            float(ollama_timeout_seconds)
            if ollama_timeout_seconds is not None
            else self.orchestrator.settings.ollama_agent_timeout_seconds
        )
        effective_offline = bool(request.force_offline or air_gap_mode)

        registry = ToolRegistry(
            snapshot=snapshot,
            store=self.orchestrator.store,
            advisor=self.orchestrator.advisor_agent,
        )

        init_state: CrewGraphState = {
            "case_id": snapshot.case_id,
            "window_index": snapshot.window_index,
            "question": request.question,
            "ollama_model": selected_model,
            "ollama_timeout_seconds": timeout_sec,
            "force_offline": effective_offline,
            "air_gap_mode": bool(air_gap_mode),
            "safety_confidence_clamp": (
                self.orchestrator.settings.safety_confidence_clamp
                if safety_confidence_clamp is None
                else float(safety_confidence_clamp)
            ),
            "restart_cooldown_minutes": (
                self.orchestrator.settings.restart_cooldown_minutes
                if restart_cooldown_minutes is None
                else int(restart_cooldown_minutes)
            ),
            "snapshot": snapshot,
            "tool_registry": registry,
            "verified_evidence_pool": set(),
            "steps": [],
            "handoff_notes": {},
            "validated_remediations": [],
            "safety_stats": {"approved": 0, "clamped": 0, "blocked": 0, "stripped_citations": 0},
        }

        if self._compiled_graph is not None:
            try:
                final_state: CrewGraphState = self._compiled_graph.invoke(init_state)
            except Exception as exc:
                logger.warning("Crew LangGraph invoke failed (%s); falling back to sequential.", exc)
                final_state = self._run_sequential(init_state)
        else:
            final_state = self._run_sequential(init_state)

        steps = list(final_state.get("steps", []))
        remediations = list(final_state.get("validated_remediations", []))
        safety_stats = dict(final_state.get("safety_stats", {}))

        # Aggregate CrewValidationSummary across all 6 steps
        llm_agents = [s for s in steps if s.agent_id != "safety_validator_agent"]
        agents_with_llm = sum(1 for s in llm_agents if s.execution_tier == "local_ollama")
        agents_fb_or_deg = sum(
            1 for s in llm_agents if s.status in {"fallback", "degraded", "error"}
        )
        total_verified_ev = sum(len(s.verified_evidence_ids) for s in steps)
        total_stripped_ev = sum(len(s.stripped_evidence_ids) for s in steps)
        tools_by_llm = sum(1 for s in llm_agents for tc in s.tool_calls if tc.source == "llm_requested")
        tools_by_net = sum(
            1 for s in llm_agents for tc in s.tool_calls if tc.source == "baseline_safety_net"
        )

        if agents_with_llm == len(CREW_AGENT_CONFIGS):
            execution_mode = "local_ollama"
        elif agents_with_llm > 0:
            execution_mode = "mixed_fallback"
        else:
            execution_mode = "deterministic_offline"

        advisor_step = next((s for s in steps if s.agent_id == "advisor_agent"), None)
        executive_summary = (
            advisor_step.summary
            if advisor_step is not None
            else (snapshot.correlation.summary or f"Investigation completed for {snapshot.case_id} W{snapshot.window_index}.")
        )

        validation_checks = [
            f"Two-step tool/JSON mutual exclusion enforced across {len(llm_agents)} specialist agents",
            f"Evidence verification: {total_verified_ev} verified, {total_stripped_ev} hallucinated stripped",
            f"Tool execution audit: {tools_by_llm} LLM-requested, {tools_by_net} baseline safety-net",
            (
                f"Deterministic SafetyValidator gate: approved={int(safety_stats.get('approved', 0))}, "
                f"clamped={int(safety_stats.get('clamped', 0))}, blocked={int(safety_stats.get('blocked', 0))}"
            ),
            "Strict temporal boundary enforced (SQLite logs & citations <= snapshot.window_end)",
        ]

        validation_summary = CrewValidationSummary(
            total_evidence_verified=total_verified_ev,
            hallucinated_evidence_stripped=total_stripped_ev,
            tools_invoked_by_llm=tools_by_llm,
            tools_filled_by_safety_net=tools_by_net,
            agents_executed_with_llm=agents_with_llm,
            agents_in_fallback_or_degraded=agents_fb_or_deg,
            safety_approved=int(safety_stats.get("approved", 0)),
            safety_clamped=int(safety_stats.get("clamped", 0)),
            safety_blocked=int(safety_stats.get("blocked", 0)),
            validation_checks=validation_checks,
        )

        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return CrewInvestigationResponse(
            case_id=snapshot.case_id,
            window_index=snapshot.window_index,
            question=request.question,
            orchestrator=self.orchestrator_label,
            llm_model=selected_model,
            execution_mode=execution_mode,  # type: ignore[arg-type]
            total_latency_ms=total_ms,
            executive_summary=executive_summary,
            agents=steps,
            remediations=remediations,
            validation_summary=validation_summary,
        )
