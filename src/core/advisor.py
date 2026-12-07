"""Agent 5 (AdvisorAgent): Hybrid BM25 + TF-IDF Cosine Reciprocal Rank Fusion (RRF) Runbook RAG
and 3-Tier Offline-Safe Natural-Language Incident Advisor.
"""

from __future__ import annotations

from collections import Counter
import math
from pathlib import Path
import re
import time
import httpx
import yaml

from src.config import Settings
from src.ingest.store import LogPulseStore
from src.schemas import (
    AdvisorQueryResponse,
    AnomalyFinding,
    CorrelationResult,
    FailurePrediction,
    RemediationAction,
    TelemetryWindow,
)


_TOKEN_RE = re.compile(r"[a-zA-Z0-9_-]{2,}")


def _tokenize(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text)]


class HybridRunbookIndex:
    """Zero-daemon Hybrid BM25 + TF-IDF Cosine vector retriever fused via Reciprocal Rank Fusion."""

    def __init__(self, runbooks_path: Path) -> None:
        raw = yaml.safe_load(runbooks_path.read_text(encoding="utf-8")) if runbooks_path.exists() else {}
        self.docs: list[dict] = list(raw.get("runbooks", []))
        self._doc_tokens: list[list[str]] = []
        self._df: Counter[str] = Counter()
        self._avgdl: float = 1.0
        self._build_index()

    def _build_index(self) -> None:
        for d in self.docs:
            blob = " ".join(
                [
                    str(d.get("runbook_id", "")),
                    str(d.get("title", "")),
                    " ".join(d.get("keywords", [])),
                    str(d.get("action_type", "")),
                    str(d.get("expected_impact", "")),
                ]
            )
            toks = _tokenize(blob)
            self._doc_tokens.append(toks)
            for uniq in set(toks):
                self._df[uniq] += 1
        if self._doc_tokens:
            self._avgdl = sum(len(t) for t in self._doc_tokens) / len(self._doc_tokens)

    def retrieve(self, query: str, top_k: int = 2) -> list[dict]:
        if not self.docs:
            return []
        q_toks = _tokenize(query)
        n_docs = len(self.docs)
        bm25_scores: list[tuple[float, int]] = []
        cos_scores: list[tuple[float, int]] = []

        q_tf = Counter(q_toks)
        for idx, d_toks in enumerate(self._doc_tokens):
            d_tf = Counter(d_toks)
            dl = max(1, len(d_toks))
            # BM25 (k1=1.5, b=0.75)
            b_score = 0.0
            dot = 0.0
            for term, q_cnt in q_tf.items():
                df = self._df.get(term, 0)
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                tf = d_tf.get(term, 0)
                if tf > 0:
                    b_score += idf * ((tf * 2.5) / (tf + 1.5 * (1.0 - 0.75 + 0.75 * dl / self._avgdl)))
                    dot += (q_cnt * idf) * (tf * idf)
            d_norm = math.sqrt(sum((cnt * math.log(1.0 + n_docs / max(1, self._df[t]))) ** 2 for t, cnt in d_tf.items())) or 1.0
            bm25_scores.append((b_score, idx))
            cos_scores.append((dot / d_norm, idx))

        bm25_ranked = [idx for _, idx in sorted(bm25_scores, reverse=True)]
        cos_ranked = [idx for _, idx in sorted(cos_scores, reverse=True)]

        rrf: Counter[int] = Counter()
        for rank, idx in enumerate(bm25_ranked):
            rrf[idx] += 1.0 / (20 + rank + 1)
        for rank, idx in enumerate(cos_ranked):
            rrf[idx] += 1.0 / (20 + rank + 1)

        best_indices = [idx for idx, _ in rrf.most_common(top_k)]
        return [self.docs[i] for i in best_indices]


class AdvisorAgent:
    """Agent 5: Synthesizes grounded remediation actions & answers operator natural-language queries."""

    agent_id = "agent_5_advisor"
    agent_name = "AdvisorAgent (Hybrid Runbook RAG + 3-Tier NL Advisor)"

    def __init__(self, runbooks_path: Path, cfg: Settings) -> None:
        self.rag = HybridRunbookIndex(runbooks_path)
        self.cfg = cfg

    def recommend(
        self,
        step_index: int,
        findings: list[AnomalyFinding],
        correlation: CorrelationResult,
        prediction: FailurePrediction,
        store: LogPulseStore,
    ) -> list[RemediationAction]:
        # Benign spike or normal state -> clean passive observation card
        if not correlation.active_incident:
            has_benign = any(f.category == "BENIGN_SPIKE_SUPPRESSED" for f in findings)
            if not has_benign:
                return []
            benign_f = next(f for f in findings if f.category == "BENIGN_SPIKE_SUPPRESSED")
            rb = next((d for d in self.rag.docs if d["runbook_id"] == "RB-BENIGN-06"), self.rag.docs[-1])
            return [
                RemediationAction(
                    action_id=f"ACT-W{step_index:02d}-BENIGN",
                    action_type="inspect_only",
                    target_service=benign_f.service,
                    title=rb["title"],
                    command_hint=rb["command_hint"],
                    explanation=(
                        f"Log volume surged on {benign_f.service}, but template entropy, 0% error rate, and SLA latency "
                        f"confirm a normal scheduled batch burst. No restart or scaling needed."
                    ),
                    confidence=0.94,
                    expected_impact=rb["expected_impact"],
                    estimated_recovery_min=int(rb["estimated_recovery_min"]),
                    cited_log_ids=benign_f.evidence_log_ids[:3],
                    runbook_id=rb["runbook_id"],
                    advisor_source="deterministic_runbook",
                    safety_status="APPROVED",
                    safety_reason="Pending SafetyValidator check.",
                )
            ]

        target_svc = prediction.target_service
        target_f = next((f for f in findings if f.service == target_svc), findings[0])
        evidence_ids = list(target_f.evidence_log_ids[:4])
        sample_msgs = " ".join(
            (store.get_event(lid).raw_message if store.get_event(lid) else "") for lid in evidence_ids
        )
        rag_query = f"{target_svc} {target_f.category} {prediction.risk_pattern} {sample_msgs}"
        matched = self.rag.retrieve(rag_query, top_k=2)

        actions: list[RemediationAction] = []
        for rank_idx, rb in enumerate(matched):
            if rb["runbook_id"] == "RB-BENIGN-06":
                continue
            conf = round(
                min(0.96, float(rb.get("base_confidence", 0.82)) * 0.65 + prediction.failure_probability * 0.35 - rank_idx * 0.08),
                2,
            )
            cascade_note = (
                f" Resolves upstream root cause propagating to {', '.join(s for s in correlation.affected_services if s != target_svc)}."
                if len(correlation.affected_services) > 1 and rank_idx == 0
                else ""
            )
            actions.append(
                RemediationAction(
                    action_id=f"ACT-W{step_index:02d}-{rank_idx + 1}",
                    action_type=rb["action_type"],
                    target_service=target_svc if rank_idx == 0 else correlation.affected_services[-1],
                    title=rb["title"],
                    command_hint=rb["command_hint"],
                    explanation=f"{target_f.summary}{cascade_note}",
                    confidence=conf,
                    expected_impact=rb["expected_impact"],
                    estimated_recovery_min=int(rb["estimated_recovery_min"]),
                    cited_log_ids=evidence_ids,
                    runbook_id=rb["runbook_id"],
                    advisor_source="deterministic_runbook",
                    safety_status="APPROVED",
                    safety_reason="Pending SafetyValidator check.",
                )
            )
        return actions[:2]

    def answer_nl_query(
        self,
        question: str,
        scenario_title: str,
        step_windows: list[TelemetryWindow],
        findings: list[AnomalyFinding],
        correlation: CorrelationResult,
        prediction: FailurePrediction,
        recommendations: list[RemediationAction],
        store: LogPulseStore,
    ) -> AdvisorQueryResponse:
        t0 = time.perf_counter()
        cited_ids: list[str] = []
        for f in findings:
            if f.is_anomalous or f.category == "BENIGN_SPIKE_SUPPRESSED":
                cited_ids.extend(f.evidence_log_ids[:2])
        if not cited_ids and step_windows:
            cited_ids.extend(step_windows[0].sample_log_ids[:2])
        cited_ids = store.verify_log_ids(list(dict.fromkeys(cited_ids)))[:5]

        evidence_snippets = [
            f"[{lid}] {store.get_event(lid).service} {store.get_event(lid).severity}: {store.get_event(lid).raw_message}"
            for lid in cited_ids
            if store.get_event(lid) is not None
        ]
        matched_rbs = self.rag.retrieve(
            f"{question} {prediction.target_service} {prediction.risk_pattern}", top_k=2
        )
        rb_ids = [r["runbook_id"] for r in matched_rbs]

        context_prompt = (
            f"Scenario: {scenario_title}\n"
            f"Active Incident: {correlation.active_incident} | Root Cause: {correlation.root_cause_service}\n"
            f"Prediction: Risk={prediction.risk_level} ({prediction.failure_probability * 100:.1f}%), "
            f"TTF={prediction.ttf_minutes} min, Pattern={prediction.risk_pattern}\n"
            f"Top Shapley Drivers: {', '.join(f'{d.display_name} ({d.shap_impact:+.2f})' for d in prediction.shap_drivers[:3])}\n"
            f"Causal Edges: {'; '.join(e.rationale for e in correlation.causal_edges) or 'None'}\n"
            f"Recommended Actions: {'; '.join(f'{a.title} [{a.safety_status}]' for a in recommendations) or 'None'}\n"
            f"Verified Log Evidence:\n" + ("\n".join(evidence_snippets) or "Normal baseline logs.")
        )

        # Tier 1 & Tier 2 (Skipped automatically when AIR_GAP_MODE=true)
        if not self.cfg.air_gap_mode:
            if self.cfg.groq_api_key:
                ans = self._try_groq(question, context_prompt)
                if ans:
                    return AdvisorQueryResponse(
                        question=question,
                        answer=ans,
                        source_tier="cloud_llm",
                        cited_log_ids=cited_ids,
                        matched_runbooks=rb_ids,
                        latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    )
            ollama_ans = self._try_ollama(question, context_prompt)
            if ollama_ans:
                return AdvisorQueryResponse(
                    question=question,
                    answer=ollama_ans,
                    source_tier="local_ollama",
                    cited_log_ids=cited_ids,
                    matched_runbooks=rb_ids,
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                )

        # Tier 3: Deterministic Grounded Analytical Synthesizer (<2 ms, 100% Air-Gap Proof)
        det_ans = self._synthesize_deterministic_answer(
            question=question,
            findings=findings,
            correlation=correlation,
            prediction=prediction,
            recommendations=recommendations,
            evidence_snippets=evidence_snippets,
        )
        return AdvisorQueryResponse(
            question=question,
            answer=det_ans,
            source_tier="deterministic_runbook",
            cited_log_ids=cited_ids,
            matched_runbooks=rb_ids,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    def _try_groq(self, question: str, context: str) -> str | None:
        try:
            resp = httpx.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {self.cfg.groq_api_key}"},
                json={
                    "model": "llama-3.3-70b-versatile",
                    "temperature": 0.1,
                    "max_tokens": 280,
                    "messages": [
                        {
                            "role": "system",
                            "content": (
                                "You are LogPulse SRE Advisor. Answer concisely in 3-5 bullet points strictly grounded "
                                "in the provided telemetry, Shapley drivers, causal graph, and log IDs. Never invent log IDs."
                            ),
                        },
                        {"role": "user", "content": f"{context}\n\nOperator Question: {question}"},
                    ],
                },
                timeout=self.cfg.advisor_timeout_seconds,
            )
            if resp.status_code == 200:
                return resp.json()["choices"][0]["message"]["content"].strip()
        except Exception:
            return None
        return None

    def _try_ollama(self, question: str, context: str) -> str | None:
        try:
            resp = httpx.post(
                f"{self.cfg.ollama_base_url.rstrip('/')}/api/generate",
                json={
                    "model": self.cfg.ollama_model,
                    "prompt": (
                        "You are LogPulse SRE Advisor. Give a concise, evidence-grounded answer using the exact log IDs "
                        f"and metrics below.\n\n{context}\n\nQuestion: {question}\nAnswer:"
                    ),
                    "stream": False,
                },
                timeout=min(2.0, self.cfg.advisor_timeout_seconds),
            )
            if resp.status_code == 200:
                text = str(resp.json().get("response", "")).strip()
                if text:
                    return text
        except Exception:
            return None
        return None

    @staticmethod
    def _synthesize_deterministic_answer(
        question: str,
        findings: list[AnomalyFinding],
        correlation: CorrelationResult,
        prediction: FailurePrediction,
        recommendations: list[RemediationAction],
        evidence_snippets: list[str],
    ) -> str:
        if not correlation.active_incident:
            benign = [f for f in findings if f.category == "BENIGN_SPIKE_SUPPRESSED"]
            if benign:
                b = benign[0]
                return (
                    f"**Status — Benign Workload Burst Suppressed (`Low` Risk):**\n"
                    f"- **Observation:** `{b.service}` experienced a scheduled volume surge (`{b.metric_evidence.get('log_volume', 0):.0f}` logs/min), "
                    f"but error rate remained `{b.metric_evidence.get('error_rate', 0) * 100:.1f}%` with stable p95 latency (`{b.metric_evidence.get('p95_latency_ms', 0):.0f}ms`).\n"
                    f"- **Why Static Alerts Fail:** A naive 3-sigma volume threshold triggers a false alarm here, whereas `AnomalyAgent` verified stable template entropy.\n"
                    f"- **Action:** No intervention required (`RB-BENIGN-06`)."
                )
            return (
                "**Status — All Monitored Services Healthy (`Low` Risk):**\n"
                "- Log volume, template entropy, p95 latency, and CPU/RAM utilization across all 7 topology services are within normal baseline bounds.\n"
                "- Scrub forward or inject one of the 5 failure scenarios above to inspect early-warning predictions and root-cause correlation."
            )

        drivers_txt = ", ".join(
            f"`{d.display_name}` ({d.shap_impact:+.3f})" for d in prediction.shap_drivers[:3]
        )
        edges_txt = (
            "; ".join(e.rationale for e in correlation.causal_edges[:3])
            if correlation.causal_edges
            else f"Localized pre-failure degradation isolated to `{prediction.target_service}` (no downstream cascade yet)."
        )
        rec_txt = (
            f"**{recommendations[0].title}** (`{recommendations[0].runbook_id}`, Confidence `{recommendations[0].confidence * 100:.0f}%`, "
            f"Est. Recovery `{recommendations[0].estimated_recovery_min} min`, Safety Gate: `{recommendations[0].safety_status}` — {recommendations[0].safety_reason})"
            if recommendations
            else "Continue monitoring."
        )
        ev_line = f"\n- **Log Evidence:** `{evidence_snippets[0][:150]}...`" if evidence_snippets else ""
        ttf_str = f"~{prediction.ttf_minutes:.1f} min" if prediction.ttf_minutes is not None else "imminent"

        return (
            f"**Grounded Root-Cause & Risk Analysis (`{prediction.risk_level}` Risk — {prediction.failure_probability * 100:.1f}%, TTF {ttf_str}):**\n"
            f"- **Primary Root Cause:** `{correlation.root_cause_service}` (affected services: `{', '.join(correlation.affected_services)}`).\n"
            f"- **Cross-Service Propagation:** {edges_txt}\n"
            f"- **Top Shapley ML Drivers:** {drivers_txt}.\n"
            f"- **Recommended Action:** {rec_txt}{ev_line}"
        )
