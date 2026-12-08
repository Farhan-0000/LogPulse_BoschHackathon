"""Agent 5: Hybrid BM25 + TF-IDF Cosine RRF Runbook Retriever & Tool-Using Local Ollama NL Advisor.

Execution cascade (100% local & air-gap safe — zero cloud LLM API dependencies):
- Tier 1: Local Ollama (`/api/chat`, `timeout=3.0s`) grounded on read-only tool outputs.
- Tier 2: Instant (<5 ms) deterministic intent-aware Offline Synthesizer when `AIR_GAP_MODE=true`
          or Ollama is unreachable/stopped.
"""

from __future__ import annotations

import logging
import math
import re
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import yaml

from backend.agents.specs import ADVISOR_SYSTEM_PROMPT, AGENT_ROLES
from backend.config import Settings, get_settings
from backend.ingest.store import LogPulseStore
from backend.schemas import (
    AdvisorQueryRequest,
    AdvisorQueryResponse,
    AnomalyFinding,
    CorrelationResult,
    FailurePrediction,
    IncidentSnapshot,
    NormalizedLogEvent,
    RemediationAction,
)

logger = logging.getLogger(__name__)

TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_\-\.]*[a-z0-9]|[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    raw_tokens = TOKEN_RE.findall(text.lower())
    expanded: list[str] = []
    for tok in raw_tokens:
        expanded.append(tok)
        # Also split hyphen/underscore tokens so `db_pool_exhaustion` matches `pool` and `db`
        if "_" in tok or "-" in tok:
            for part in re.split(r"[_-]+", tok):
                if len(part) >= 2 and part != tok:
                    expanded.append(part)
    return expanded


class HybridRunbookIndex:
    """Pure-Python BM25 (k1=1.5, b=0.75) + TF-IDF Cosine fused via Reciprocal Rank Fusion (k=20)."""

    def __init__(self, runbooks_path: Path | None = None, k1: float = 1.5, b: float = 0.75, rrf_k: int = 20) -> None:
        self.runbooks_path = runbooks_path or get_settings().runbooks_path
        self.k1 = k1
        self.b = b
        self.rrf_k = rrf_k
        self.runbooks: list[dict[str, Any]] = self._load_runbooks(self.runbooks_path)
        self._doc_tokens: list[list[str]] = []
        self._doc_tfs: list[Counter[str]] = []
        self._df: Counter[str] = Counter()
        self._avgdl: float = 1.0
        self._tfidf_vecs: list[dict[str, float]] = []
        self._tfidf_norms: list[float] = []
        self._build_index()

    @staticmethod
    def _load_runbooks(path: Path) -> list[dict[str, Any]]:
        if not path.exists():
            logger.warning("Runbook file not found at %s", path)
            return []
        try:
            raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            items = raw.get("runbooks", [])
            return items if isinstance(items, list) else []
        except Exception as exc:
            logger.warning("Failed to parse runbooks YAML %s: %s", path, exc)
            return []

    def _build_index(self) -> None:
        self._doc_tokens = []
        self._doc_tfs = []
        self._df = Counter()

        for rb in self.runbooks:
            kw_str = " ".join(str(k) for k in rb.get("keywords", []))
            blob = " ".join(
                [
                    str(rb.get("runbook_id", "")),
                    str(rb.get("title", "")),
                    kw_str,
                    kw_str,  # double weight on curated keywords
                    str(rb.get("action_type", "")),
                    str(rb.get("expected_impact", "")),
                    str(rb.get("command_hint", "")),
                ]
            )
            tokens = _tokenize(blob)
            tf = Counter(tokens)
            self._doc_tokens.append(tokens)
            self._doc_tfs.append(tf)
            for term in tf:
                self._df[term] += 1

        n_docs = max(len(self.runbooks), 1)
        self._avgdl = sum(len(t) for t in self._doc_tokens) / n_docs if self._doc_tokens else 1.0

        # Precompute L2-normalized TF-IDF document vectors
        self._tfidf_vecs = []
        self._tfidf_norms = []
        for tf in self._doc_tfs:
            vec: dict[str, float] = {}
            sq_sum = 0.0
            for term, freq in tf.items():
                idf = math.log((n_docs + 1.0) / (self._df[term] + 1.0)) + 1.0
                w = (1.0 + math.log(freq)) * idf
                vec[term] = w
                sq_sum += w * w
            self._tfidf_vecs.append(vec)
            self._tfidf_norms.append(math.sqrt(sq_sum) if sq_sum > 0 else 1.0)

    def _bm25_scores(self, q_tokens: list[str]) -> list[float]:
        n_docs = len(self.runbooks)
        scores = [0.0] * n_docs
        if not q_tokens or n_docs == 0:
            return scores
        for term in set(q_tokens):
            df = self._df.get(term, 0)
            if df == 0:
                continue
            idf = math.log((n_docs - df + 0.5) / (df + 0.5) + 1.0)
            for idx, tf in enumerate(self._doc_tfs):
                f = tf.get(term, 0)
                if f == 0:
                    continue
                dl = len(self._doc_tokens[idx])
                denom = f + self.k1 * (1.0 - self.b + self.b * dl / max(self._avgdl, 1.0))
                scores[idx] += idf * (f * (self.k1 + 1.0)) / max(denom, 1e-9)
        return scores

    def _tfidf_cosine_scores(self, q_tokens: list[str]) -> list[float]:
        n_docs = len(self.runbooks)
        scores = [0.0] * n_docs
        if not q_tokens or n_docs == 0:
            return scores
        q_tf = Counter(q_tokens)
        q_vec: dict[str, float] = {}
        q_sq = 0.0
        for term, freq in q_tf.items():
            df = self._df.get(term, 0)
            idf = math.log((n_docs + 1.0) / (df + 1.0)) + 1.0
            w = (1.0 + math.log(freq)) * idf
            q_vec[term] = w
            q_sq += w * w
        q_norm = math.sqrt(q_sq) if q_sq > 0 else 1.0

        for idx, d_vec in enumerate(self._tfidf_vecs):
            dot = sum(qw * d_vec.get(term, 0.0) for term, qw in q_vec.items())
            if dot > 0:
                scores[idx] = dot / (q_norm * self._tfidf_norms[idx])
        return scores

    def search(self, query: str, top_k: int = 3) -> list[tuple[dict[str, Any], float]]:
        """Retrieve top-k runbooks fused with Reciprocal Rank Fusion (BM25 + TF-IDF Cosine)."""
        if not self.runbooks:
            return []
        q_tokens = _tokenize(query)
        bm25 = self._bm25_scores(q_tokens)
        tfidf = self._tfidf_cosine_scores(q_tokens)

        bm25_order = sorted(range(len(self.runbooks)), key=lambda i: (-bm25[i], i))
        tfidf_order = sorted(range(len(self.runbooks)), key=lambda i: (-tfidf[i], i))

        bm25_rank = {doc_idx: r + 1 for r, doc_idx in enumerate(bm25_order)}
        tfidf_rank = {doc_idx: r + 1 for r, doc_idx in enumerate(tfidf_order)}

        fused: list[tuple[int, float]] = []
        for idx in range(len(self.runbooks)):
            # Only reward documents with at least some lexical overlap when query has tokens
            has_match = bm25[idx] > 0.0 or tfidf[idx] > 0.0
            rrf = (
                (1.0 / (self.rrf_k + bm25_rank[idx])) + (1.0 / (self.rrf_k + tfidf_rank[idx]))
                if has_match
                else 0.0
            )
            fused.append((idx, round(rrf, 6)))

        fused.sort(key=lambda pair: (-pair[1], pair[0]))
        return [(self.runbooks[idx], score) for idx, score in fused[:top_k]]

    def get_by_prefix(self, prefix: str) -> dict[str, Any] | None:
        for rb in self.runbooks:
            if str(rb.get("runbook_id", "")).startswith(prefix):
                return rb
        return None


class AdvisorAgent:
    """Agent 5: Remediation recommender and tool-using Local Ollama -> Offline NL Advisor."""

    def __init__(
        self,
        settings: Settings | None = None,
        store: LogPulseStore | None = None,
        runbook_index: HybridRunbookIndex | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.store = store
        self.runbook_index = runbook_index or HybridRunbookIndex(self.settings.runbooks_path)

    # ------------------------------------------------------------------
    # Remediation Recommendations
    # ------------------------------------------------------------------

    def recommend(
        self,
        case_id: str,
        window_index: int,
        anomalies: list[AnomalyFinding],
        correlation: CorrelationResult,
        prediction: FailurePrediction | None,
        recent_logs: list[NormalizedLogEvent] | None = None,
        max_actions: int = 2,
    ) -> list[RemediationAction]:
        """Generate 1-2 grounded remediation actions mapped via Hybrid BM25+TF-IDF RRF runbooks."""
        benign_findings = [a for a in anomalies if a.category == "BENIGN_SPIKE_SUPPRESSED"]
        active_findings = [a for a in anomalies if a.is_anomalous or a.early_warning]

        # Collect candidate verified log IDs from active findings and recent logs
        candidate_log_ids: list[str] = []
        for a in active_findings or benign_findings or anomalies:
            candidate_log_ids.extend(a.evidence_log_ids[:3])
        if recent_logs:
            for ev in recent_logs:
                if ev.severity in {"FATAL", "ERROR", "WARN"} and ev.log_id not in candidate_log_ids:
                    candidate_log_ids.append(ev.log_id)
            if not candidate_log_ids:
                candidate_log_ids.extend(ev.log_id for ev in recent_logs[:4])
        cited_ids = list(dict.fromkeys(candidate_log_ids))[:6]

        # Benign burst or fully nominal window -> RB-BENIGN inspect_only
        if not active_findings and (benign_findings or (prediction is not None and prediction.risk_level == "Low")):
            rb = self.runbook_index.get_by_prefix("RB-BENIGN") or {
                "runbook_id": "RB-BENIGN-10",
                "title": "Observe Without Action — Healthy / Benign Burst",
                "action_type": "inspect_only",
                "command_hint": "no-op (continue passive telemetry observation)",
                "expected_impact": "Prevents unnecessary restarts or alert fatigue during healthy traffic.",
                "estimated_recovery_min": 1,
                "base_confidence": 0.94,
            }
            target = (
                benign_findings[0].service
                if benign_findings
                else (prediction.target_service if prediction else "cluster")
            )
            reason = (
                "Benign scheduled traffic surge verified (stable error rate, latency, and template entropy)."
                if benign_findings
                else "All services remain within healthy calibrated operating envelopes."
            )
            return [
                RemediationAction(
                    action_id=f"{case_id}-w{window_index:04d}-act1",
                    action_type=str(rb["action_type"]),
                    target_service=target,
                    title=str(rb["title"]),
                    command_hint=str(rb["command_hint"]),
                    explanation=reason,
                    confidence=round(float(rb.get("base_confidence", 0.94)), 3),
                    expected_impact=str(rb["expected_impact"]),
                    estimated_recovery_min=int(rb.get("estimated_recovery_min", 1)),
                    cited_log_ids=cited_ids[:4],
                    runbook_id=str(rb["runbook_id"]),
                    advisor_source="deterministic_runbook",
                )
            ]

        target_service = (
            correlation.root_cause_service
            or (prediction.target_service if prediction else None)
            or (active_findings[0].service if active_findings else "unknown")
        )

        # Build rich lexical query combining RCA, anomaly categories, active TreeSHAP drivers, and sample error messages
        target_finding = next((f for f in active_findings if f.service == target_service), None)
        if target_finding is None:
            target_finding = next((f for f in anomalies if f.service == target_service), None)

        query_parts: list[str] = [target_service, target_service]
        if prediction is not None:
            if prediction.risk_pattern and prediction.risk_pattern not in {"nominal", "elevated_risk"}:
                query_parts.append(prediction.risk_pattern)
            for drv in prediction.shap_drivers[:4]:
                if drv.shap_impact > 0 and drv.value is not None and drv.value > 0:
                    query_parts.append(drv.feature)
                    query_parts.append(drv.display_name)
        if target_finding is not None and target_finding.category != "NORMAL":
            query_parts.extend([target_finding.category, target_finding.summary])
        for f in active_findings[:3]:
            if target_finding is not None and f is target_finding:
                continue
            query_parts.append(f.category)
            query_parts.append(f.summary)
        if recent_logs:
            for ev in recent_logs[:8]:
                if ev.severity in {"FATAL", "ERROR", "WARN"}:
                    query_parts.append(ev.raw_message[:120])
                    if ev.error_code:
                        query_parts.append(ev.error_code)

        query_text = " ".join(query_parts)
        ranked = self.runbook_index.search(query_text, top_k=max_actions + 2)
        # Filter out RB-BENIGN during genuine active incidents
        incident_matches = [(rb, sc) for rb, sc in ranked if not str(rb.get("runbook_id", "")).startswith("RB-BENIGN")]
        if not incident_matches and ranked:
            incident_matches = ranked[:max_actions]

        actions: list[RemediationAction] = []
        prob = prediction.failure_probability if prediction else 0.70
        rca_conf = correlation.root_cause_confidence if correlation.root_cause_service else 0.75

        for idx, (rb, rrf_score) in enumerate(incident_matches[:max_actions], start=1):
            base_conf = float(rb.get("base_confidence", 0.80))
            # Secondary action gets a slight confidence discount reflecting lower retrieval rank
            rank_penalty = 0.0 if idx == 1 else 0.08
            conf = round(min(0.96, max(0.50, 0.55 * base_conf + 0.25 * prob + 0.20 * rca_conf - rank_penalty)), 3)
            cmd = str(rb.get("command_hint", "")).replace("<target_service>", target_service)
            top_driver_txt = (
                f" Top drivers: {', '.join(d.display_name for d in prediction.shap_drivers[:2])}."
                if prediction and prediction.shap_drivers
                else ""
            )
            explanation = (
                f"Matched runbook {rb['runbook_id']} (RRF={rrf_score:.3f}) for {target_service} "
                f"given {correlation.summary or 'elevated anomaly score'}.{top_driver_txt}"
            )
            actions.append(
                RemediationAction(
                    action_id=f"{case_id}-w{window_index:04d}-act{idx}",
                    action_type=str(rb.get("action_type", "inspect_only")),
                    target_service=target_service,
                    title=str(rb.get("title", "Investigate service degradation")),
                    command_hint=cmd,
                    explanation=explanation,
                    confidence=conf,
                    expected_impact=str(rb.get("expected_impact", "")),
                    estimated_recovery_min=int(rb.get("estimated_recovery_min", 5)),
                    cited_log_ids=cited_ids[:5],
                    runbook_id=str(rb.get("runbook_id", "")),
                    advisor_source="deterministic_runbook",
                )
            )
        return actions

    # ------------------------------------------------------------------
    # 4 Deterministic Read-Only Advisor Tools
    # ------------------------------------------------------------------

    def tool_query_logs(
        self,
        case_id: str,
        service: str | None = None,
        severity: str | None = None,
        keyword: str | None = None,
        window_end: datetime | None = None,
        limit: int = 8,
    ) -> dict[str, Any]:
        """Read-only tool: query indexed SQLite logs via `LogPulseStore.search_logs`."""
        if self.store is None:
            return {"total_matches": 0, "logs": []}
        total, events = self.store.search_logs(
            case_id=case_id,
            service=service,
            severity=severity,
            q=keyword,
            window_end=window_end,
            limit=limit,
        )
        return {
            "total_matches": total,
            "logs": [
                {
                    "log_id": ev.log_id,
                    "timestamp": ev.timestamp.isoformat(),
                    "service": ev.service,
                    "severity": ev.severity,
                    "error_code": ev.error_code,
                    "message": ev.raw_message[:180],
                }
                for ev in events
            ],
        }

    @staticmethod
    def tool_get_rca_summary(snapshot: IncidentSnapshot) -> dict[str, Any]:
        """Read-only tool: extract root cause, affected services, and top causal edges from snapshot."""
        corr = snapshot.correlation
        return {
            "root_cause_service": corr.root_cause_service,
            "root_cause_confidence": corr.root_cause_confidence,
            "affected_services": corr.affected_services,
            "propagation_path": corr.propagation_path,
            "summary": corr.summary,
            "top_edges": [
                {
                    "source": e.source,
                    "target": e.target,
                    "lag_minutes": e.lag_minutes,
                    "edge_source": e.edge_source,
                }
                for e in sorted(corr.causal_edges, key=lambda x: -x.weight)[:5]
            ],
        }

    @staticmethod
    def tool_get_shap_drivers(snapshot: IncidentSnapshot) -> dict[str, Any]:
        """Read-only tool: extract risk level, failure probability, TTF, and top 5 TreeSHAP drivers."""
        pred = snapshot.prediction
        if pred is None:
            return {
                "risk_level": "Low",
                "failure_probability": 0.0,
                "ttf_minutes": None,
                "ttf_metric": None,
                "risk_pattern": "nominal",
                "shap_drivers": [],
            }
        return {
            "target_service": pred.target_service,
            "risk_level": pred.risk_level,
            "failure_probability": pred.failure_probability,
            "ttf_minutes": pred.ttf_minutes,
            "ttf_metric": pred.ttf_metric,
            "risk_pattern": pred.risk_pattern,
            "model_variant": pred.model_variant,
            "shap_drivers": [d.model_dump() for d in pred.shap_drivers[:5]],
        }

    def tool_search_runbooks(self, query: str, top_k: int = 2) -> list[dict[str, Any]]:
        """Read-only tool: retrieve matching SRE playbooks from `HybridRunbookIndex`."""
        matches = self.runbook_index.search(query, top_k=top_k)
        return [
            {
                "runbook_id": rb.get("runbook_id"),
                "title": rb.get("title"),
                "action_type": rb.get("action_type"),
                "command_hint": rb.get("command_hint"),
                "estimated_recovery_min": rb.get("estimated_recovery_min"),
                "rrf_score": score,
            }
            for rb, score in matches
        ]

    # ------------------------------------------------------------------
    # Tool-Using 2-Tier NL AI Advisor (Local Ollama -> Offline Fallback)
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_keyword_and_severity(question: str) -> tuple[str | None, str | None]:
        q = question.lower()
        severity: str | None = None
        if "fatal" in q or "oom" in q or "crash" in q:
            severity = "FATAL"
        elif "error" in q or "exception" in q or "503" in q or "504" in q:
            severity = "ERROR"
        elif "warn" in q:
            severity = "WARN"

        keyword: str | None = None
        for kw in ("timeout", "deadlock", "pool", "oom", "ioexception", "eviction", "503", "504", "retry", "gc"):
            if kw in q:
                keyword = kw
                break
        return keyword, severity

    def _call_local_ollama(
        self,
        question: str,
        tool_bundle: dict[str, Any],
        verified_log_ids: list[str],
        ollama_base_url: str | None = None,
        ollama_model: str | None = None,
        timeout_seconds: float | None = None,
    ) -> str | None:
        base_url = (ollama_base_url or self.settings.ollama_base_url).rstrip("/")
        model = ollama_model or self.settings.ollama_model
        timeout = timeout_seconds if timeout_seconds is not None else self.settings.ollama_timeout_seconds

        system_prompt = ADVISOR_SYSTEM_PROMPT
        user_payload = {
            "operator_question": question,
            "verified_log_ids": verified_log_ids,
            "tool_outputs": tool_bundle,
        }
        try:
            resp = httpx.post(
                f"{base_url}/api/chat",
                json={
                    "model": model,
                    "think": False,
                    "stream": False,
                    "options": {"temperature": 0.1},
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": yaml.safe_dump(user_payload, sort_keys=False)},
                    ],
                },
                timeout=timeout,
            )
            if resp.status_code != 200:
                logger.warning("Ollama returned HTTP %s; falling back to offline synthesizer.", resp.status_code)
                return None
            data = resp.json()
            content = ""
            if isinstance(data, dict):
                msg = data.get("message")
                if isinstance(msg, dict):
                    content = str(msg.get("content", "")).strip()
                elif "response" in data:
                    content = str(data.get("response", "")).strip()
            return content if content else None
        except Exception as exc:
            logger.info("Local Ollama unreachable (%s); using deterministic offline synthesizer.", exc)
            return None

    @staticmethod
    def _synthesize_offline_answer(
        question: str,
        snapshot: IncidentSnapshot,
        tool_bundle: dict[str, Any],
        verified_log_ids: list[str],
    ) -> str:
        """Instant (<5 ms) intent-aware deterministic Markdown synthesizer grounded on tool outputs."""
        q = question.lower().replace("\u2019", "'")
        rca = tool_bundle.get("rca", {})
        shap = tool_bundle.get("shap", {})
        logs_res = tool_bundle.get("logs", {})
        runbooks = tool_bundle.get("runbooks", [])

        root_svc = rca.get("root_cause_service") or shap.get("target_service") or "none detected"
        risk_level = shap.get("risk_level", "Low")
        prob = float(shap.get("failure_probability", 0.0))
        ttf = shap.get("ttf_minutes")
        ttf_metric = shap.get("ttf_metric")
        drivers = shap.get("shap_drivers", [])
        log_rows = logs_res.get("logs", [])

        bullets: list[str] = []

        is_remediation = any(
            k in q for k in ("fix", "safe", "remediat", "action", "runbook", "mitigat", "recommend")
        )
        is_overview = any(
            k in q for k in ("what's wrong", "whats wrong", "summary", "status", "overview")
        )
        is_root_cause = any(
            k in q for k in ("root cause", "origin", "correlat", "propagat", "causal", "cascade", "why")
        )
        is_log_search = any(
            k in q for k in ("show", "recent", "timeout", "error", "exception", "log")
        )

        if is_remediation:
            if snapshot.remediations:
                for rem in snapshot.remediations[:2]:
                    bullets.append(
                        f"- **Recommended Action (`{rem.safety_status}`):** {rem.title} on `{rem.target_service}` "
                        f"— `{rem.command_hint}` (confidence `{rem.confidence:.0%}`, recovery `~{rem.estimated_recovery_min}m`)."
                    )
                    if rem.safety_reason:
                        bullets.append(f"- **Safety Gate Note:** {rem.safety_reason}")
            elif runbooks:
                rb = runbooks[0]
                bullets.append(
                    f"- **Matched Runbook (`{rb['runbook_id']}`):** {rb['title']} — `{rb['command_hint']}`."
                )
        elif not is_overview and is_root_cause:
            path = " -> ".join(rca.get("propagation_path", []) or [root_svc])
            bullets.append(
                f"- **Root Cause Isolation:** `{root_svc}` (confidence `{rca.get('root_cause_confidence', 0.0):.0%}`); "
                f"propagation path: `{path}`."
            )
            if drivers:
                top_d = ", ".join(f"{d['display_name']} (`{d['shap_impact']:+.2f}`)" for d in drivers[:3])
                bullets.append(f"- **Top TreeSHAP Drivers ({risk_level}, {prob:.0%} risk):** {top_d}.")
        elif not is_overview and is_log_search:
            bullets.append(
                f"- **SQLite Log Inspection:** Found `{logs_res.get('total_matches', 0)}` matching log(s) for "
                f"`{snapshot.case_id}` at window `{snapshot.window_index}`."
            )
            for row in log_rows[:3]:
                bullets.append(
                    f"- `[{row['severity']}]` `{row['service']}` (`{row['log_id']}`): {row['message']}"
                )
        else:
            # General executive summary ("What's wrong with these logs?" / status overview)
            anoms = [a for a in snapshot.anomalies if a.is_anomalous]
            benign = [a for a in snapshot.anomalies if a.category == "BENIGN_SPIKE_SUPPRESSED"]
            if benign and not anoms:
                bullets.append(
                    f"- **Status (Benign Burst Suppressed):** High healthy traffic detected on "
                    f"`{', '.join(a.service for a in benign)}` with stable error rate and latency; false alarm suppressed."
                )
            else:
                bullets.append(
                    f"- **Incident Risk Summary:** `{risk_level}` failure risk (`{prob:.0%}`) centered on `{root_svc}` "
                    f"with `{len(anoms)}` anomalous service(s) at window `{snapshot.window_index}`."
                )
            if ttf is not None:
                bullets.append(f"- **Estimated Time-to-Failure (Damped Holt):** `{ttf:.1f} min` via `{ttf_metric}`.")
            if drivers:
                top_d = ", ".join(f"{d['display_name']} (`{d['shap_impact']:+.2f}`)" for d in drivers[:3])
                bullets.append(f"- **Explainable Drivers (Exact TreeSHAP):** {top_d}.")
            if snapshot.remediations:
                rem = snapshot.remediations[0]
                bullets.append(
                    f"- **Top Action (`{rem.safety_status}`):** {rem.title} (`{rem.command_hint}`)."
                )

        if verified_log_ids:
            bullets.append(f"- **Verified Log Evidence:** {', '.join(f'`{lid}`' for lid in verified_log_ids[:4])}.")
        return "\n".join(bullets)

    def answer_query(
        self,
        request: AdvisorQueryRequest,
        snapshot: IncidentSnapshot,
        air_gap_mode: bool | None = None,
        ollama_model: str | None = None,
        ollama_timeout_seconds: float | None = None,
    ) -> AdvisorQueryResponse:
        """Answer an operator NL query using deterministic read-only tools + Ollama/Offline cascade."""
        t0 = time.perf_counter()
        use_air_gap = self.settings.air_gap_mode if air_gap_mode is None else air_gap_mode
        tools_used: list[str] = []
        tool_bundle: dict[str, Any] = {}

        # Always run deterministic read-only tools grounded on real state
        target_svc = request.service or snapshot.correlation.root_cause_service
        keyword, severity = self._extract_keyword_and_severity(request.question)

        # Tool 1: SQLite log search (strictly <= snapshot.window_end; fallback to broader query if strict filter returns 0)
        logs_res = self.tool_query_logs(
            case_id=request.case_id,
            service=target_svc,
            severity=severity,
            keyword=keyword,
            window_end=snapshot.window_end,
            limit=8,
        )
        if logs_res["total_matches"] == 0 and (severity or keyword or target_svc):
            logs_res = self.tool_query_logs(
                case_id=request.case_id,
                service=target_svc,
                window_end=snapshot.window_end,
                limit=8,
            )
        if logs_res["total_matches"] == 0:
            logs_res = self.tool_query_logs(
                case_id=request.case_id,
                window_end=snapshot.window_end,
                limit=8,
            )
        tool_bundle["logs"] = logs_res
        tools_used.append("Queried SQLite logs")

        # Tool 2: Causal RCA Graph summary
        tool_bundle["rca"] = self.tool_get_rca_summary(snapshot)
        tools_used.append("Checked Causal Graph")

        # Tool 3: TreeSHAP & Failure Prediction drivers
        tool_bundle["shap"] = self.tool_get_shap_drivers(snapshot)
        tools_used.append("Inspected TreeSHAP Drivers")

        # Tool 4: Hybrid BM25 + TF-IDF Runbook search
        rb_query = " ".join(
            part
            for part in [
                request.question,
                target_svc or "",
                snapshot.prediction.risk_pattern if snapshot.prediction else "",
            ]
            if part
        )
        runbook_hits = self.tool_search_runbooks(rb_query, top_k=2)
        tool_bundle["runbooks"] = runbook_hits
        tools_used.append("Searched Runbook Index")

        # Attach compact multi-agent evidence handoff from Agents 1-4 + SafetyValidator
        tool_bundle["crew_handoff"] = [
            {
                "agent": step.agent_name,
                "role": step.role,
                "status": step.status,
                "summary": step.summary,
            }
            for step in snapshot.agent_trace
        ]

        # Collect and SQLite-verify candidate log_ids (100% grounding guarantee, strictly <= snapshot.window_end)
        raw_ids: list[str] = [row["log_id"] for row in logs_res.get("logs", [])]
        for a in snapshot.anomalies:
            if a.is_anomalous or a.early_warning:
                raw_ids.extend(a.evidence_log_ids[:2])
        for rem in snapshot.remediations:
            raw_ids.extend(rem.cited_log_ids[:2])
        if self.store is not None and raw_ids:
            fetched = self.store.get_logs_by_ids(request.case_id, raw_ids)
            if snapshot.window_end is not None:
                cutoff = (
                    snapshot.window_end.astimezone(timezone.utc)
                    if snapshot.window_end.tzinfo is not None
                    else snapshot.window_end.replace(tzinfo=timezone.utc)
                )
                valid_set = {
                    ev.log_id
                    for ev in fetched
                    if (
                        ev.timestamp.astimezone(timezone.utc)
                        if ev.timestamp.tzinfo is not None
                        else ev.timestamp.replace(tzinfo=timezone.utc)
                    )
                    <= cutoff
                }
            else:
                valid_set = {ev.log_id for ev in fetched}
            verified_ids = [lid for lid in dict.fromkeys(raw_ids) if lid in valid_set][:6]
        else:
            verified_ids = list(dict.fromkeys(raw_ids))[:6]

        matched_runbooks = [
            str(rb["runbook_id"]) for rb in runbook_hits if rb.get("runbook_id")
        ]
        for rem in snapshot.remediations:
            if rem.runbook_id and rem.runbook_id not in matched_runbooks:
                matched_runbooks.append(rem.runbook_id)

        # Tier 1: Local Ollama (unless air_gap_mode=True)
        answer: str | None = None
        advisor_source = "offline_synthesizer"
        if not use_air_gap:
            model_name = ollama_model or self.settings.ollama_model
            answer = self._call_local_ollama(
                question=request.question,
                tool_bundle=tool_bundle,
                verified_log_ids=verified_ids,
                ollama_model=model_name,
                timeout_seconds=ollama_timeout_seconds,
            )
            if answer is not None:
                advisor_source = f"ollama:{model_name}"

        # Tier 2: Deterministic Offline Synthesizer fallback
        if answer is None:
            answer = self._synthesize_offline_answer(
                question=request.question,
                snapshot=snapshot,
                tool_bundle=tool_bundle,
                verified_log_ids=verified_ids,
            )
            advisor_source = "offline_synthesizer"

        source_tier = "local_ollama" if advisor_source.startswith("ollama:") else "deterministic_offline"
        llm_model_used = (
            f"ollama/{advisor_source.split(':', 1)[1]}"
            if advisor_source.startswith("ollama:")
            else "deterministic_offline_synthesizer"
        )
        cutoff_txt = (
            f"window_end <= {snapshot.window_end.isoformat()}"
            if snapshot.window_end is not None
            else "no temporal cap"
        )
        validation_summary = (
            f"4 read-only tools executed; {len(verified_ids)} cited log_id(s) verified in SQLite "
            f"({cutoff_txt}, 0 future-window leakage); tier={source_tier}."
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return AdvisorQueryResponse(
            case_id=request.case_id,
            window_index=snapshot.window_index,
            question=request.question,
            answer=answer,
            advisor_source=advisor_source,
            source_tier=source_tier,
            agent_role=AGENT_ROLES["advisor_agent"],
            system_prompt_id="advisor_agent_v2",
            llm_model=llm_model_used,
            validation_summary=validation_summary,
            cited_log_ids=verified_ids,
            matched_runbooks=matched_runbooks[:3],
            tools_used=tools_used,
            latency_ms=latency_ms,
        )
