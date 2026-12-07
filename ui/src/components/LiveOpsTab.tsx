import React, { useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Clock,
  FastForward,
  MessageSquare,
  Pause,
  Play,
  Send,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Upload,
} from "lucide-react";
import { AdvisorQueryResponse, DashboardSnapshot } from "../types";
import { ServiceEvidenceGraph } from "./ServiceEvidenceGraph";

interface Props {
  snapshot: DashboardSnapshot;
  autoPlay: boolean;
  onToggleAutoPlay: () => void;
  onSelectScenario: (id: string) => void;
  onScrub: (idx: number) => void;
  onStep: () => void;
  onUploadLogs: (title: string, rawText: string) => Promise<void>;
  onAskAdvisor: (q: string) => Promise<AdvisorQueryResponse>;
}

const QUICK_PROMPTS = [
  "What is the root cause and how is it cascading?",
  "Why does LogPulse outperform static threshold alerts here?",
  "Which remediation action is safest and why was any clamped?",
];

export const LiveOpsTab: React.FC<Props> = ({
  snapshot,
  autoPlay,
  onToggleAutoPlay,
  onSelectScenario,
  onScrub,
  onStep,
  onUploadLogs,
  onAskAdvisor,
}) => {
  const [question, setQuestion] = useState("");
  const [asking, setAsking] = useState(false);
  const [advisorHistory, setAdvisorHistory] = useState<AdvisorQueryResponse[]>([]);
  const [showUpload, setShowUpload] = useState(false);
  const [uploadTitle, setUploadTitle] = useState("Organizer Log Slice");
  const [uploadText, setUploadText] = useState("");
  const [uploadError, setUploadError] = useState<string | null>(null);

  const { prediction, correlation, anomalies, recommendations, recent_logs } =
    snapshot;

  const riskBadgeClass =
    prediction.risk_level === "High"
      ? "bg-rose-500/20 text-rose-300 border-rose-500/50"
      : prediction.risk_level === "Medium"
      ? "bg-amber-500/20 text-amber-300 border-amber-500/50"
      : "bg-emerald-500/20 text-emerald-300 border-emerald-500/50";

  const handleAsk = async (qText: string) => {
    const trimmed = qText.trim();
    if (!trimmed || asking) return;
    setAsking(true);
    try {
      const resp = await onAskAdvisor(trimmed);
      setAdvisorHistory((prev) => [resp, ...prev.slice(0, 4)]);
      setQuestion("");
    } finally {
      setAsking(false);
    }
  };

  const handleUploadSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!uploadText.trim()) return;
    setUploadError(null);
    try {
      await onUploadLogs(uploadTitle, uploadText);
      setShowUpload(false);
      setUploadText("");
    } catch (error) {
      setUploadError(error instanceof Error ? error.message : String(error));
    }
  };

  const anomalousCount = anomalies.filter((a) => a.is_anomalous).length;
  const benignSuppressedCount = anomalies.filter(
    (a) => a.category === "BENIGN_SPIKE_SUPPRESSED"
  ).length;
  const baselineFalseAlarms = anomalies.filter(
    (a) => a.baseline_triggered && !a.is_anomalous
  ).length;

  return (
    <div className="space-y-4">
      {/* Deterministic Scenario & Timeline Scrubber Bar */}
      <div className="rounded-xl border border-slate-800 bg-slate-900/90 p-3.5 shadow-lg">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-2.5 flex-1 min-w-[280px]">
            <span className="text-xs font-semibold uppercase tracking-wider text-cyan-400">
              Scenario Preset
            </span>
            <select
              value={snapshot.scenario.scenario_id}
              onChange={(e) => onSelectScenario(e.target.value)}
              className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs font-medium text-slate-100 focus:border-cyan-500 focus:outline-none flex-1 max-w-xl"
            >
              {snapshot.scenarios_available.map((s) => (
                <option key={s.scenario_id} value={s.scenario_id}>
                  {s.title}
                </option>
              ))}
            </select>
            <button
              onClick={() => setShowUpload((v) => !v)}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800 px-2.5 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-700"
            >
              <Upload className="h-3.5 w-3.5 text-cyan-400" />
              Paste / Upload .log
            </button>
          </div>

          <div className="flex items-center gap-2">
            <button
              onClick={onToggleAutoPlay}
              className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                autoPlay
                  ? "bg-amber-500/20 text-amber-300 border border-amber-500/50"
                  : "bg-cyan-500/20 text-cyan-300 border border-cyan-500/50 hover:bg-cyan-500/30"
              }`}
            >
              {autoPlay ? (
                <>
                  <Pause className="h-3.5 w-3.5" /> Pause Auto-Play
                </>
              ) : (
                <>
                  <Play className="h-3.5 w-3.5" /> 1s Auto-Play
                </>
              )}
            </button>
            <button
              onClick={onStep}
              className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-800 px-2.5 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-700"
            >
              <FastForward className="h-3.5 w-3.5" /> +1 Window
            </button>
          </div>
        </div>

        {showUpload && (
          <form
            onSubmit={handleUploadSubmit}
            className="mt-3 rounded-lg border border-slate-700 bg-slate-950 p-3 space-y-2"
          >
            <div className="flex items-center justify-between gap-2">
              <input
                type="text"
                value={uploadTitle}
                onChange={(e) => setUploadTitle(e.target.value)}
                placeholder="Dataset title"
                className="rounded border border-slate-700 bg-slate-900 px-2.5 py-1 text-xs text-slate-100 w-64"
              />
              <span className="text-[11px] text-slate-400">
                Supports OpenStack, HDFS, BGL, Syslog, or JSONL lines
              </span>
            </div>
            <label className="block text-[11px] text-slate-400">
              Choose a local log or CSV file (up to 5 MB)
              <input
                type="file"
                accept=".log,.txt,.jsonl,.csv"
                className="mt-1 block w-full text-xs text-slate-300 file:mr-3 file:rounded file:border-0 file:bg-slate-800 file:px-3 file:py-1.5 file:text-xs file:text-cyan-200"
                onChange={async (event) => {
                  const file = event.target.files?.[0];
                  if (!file) return;
                  if (file.size > 5_000_000) {
                    setUploadError("Files must be 5 MB or smaller.");
                    return;
                  }
                  setUploadTitle(file.name);
                  setUploadText(await file.text());
                  setUploadError(null);
                }}
              />
            </label>
            <textarea
              rows={4}
              value={uploadText}
              onChange={(e) => setUploadText(e.target.value)}
              placeholder="Paste raw historical application or infrastructure log lines here..."
              className="w-full rounded border border-slate-700 bg-slate-900 p-2 font-mono text-xs text-slate-200"
            />
            {uploadError && (
              <p className="text-xs text-rose-300" role="alert">{uploadError}</p>
            )}
            <div className="flex justify-end gap-2">
              <button
                type="button"
                onClick={() => setShowUpload(false)}
                className="px-2.5 py-1 text-xs text-slate-400 hover:text-slate-200"
              >
                Cancel
              </button>
              <button
                type="submit"
                className="rounded bg-cyan-600 px-3 py-1 text-xs font-semibold text-white hover:bg-cyan-500"
              >
                Ingest & Analyze
              </button>
            </div>
          </form>
        )}

        {/* Timeline Scrubber */}
        <div className="mt-3 pt-2.5 border-t border-slate-800/80">
          <div className="flex items-center justify-between text-xs mb-1">
            <span className="text-slate-300 font-medium">
              Timeline Scrubber:{" "}
              <strong className="text-white">
                Window W{String(snapshot.current_window_index).padStart(2, "0")}
              </strong>{" "}
              / W{String(snapshot.total_windows - 1).padStart(2, "0")} (
              {new Date(snapshot.window_timestamp).toISOString().slice(11, 19)}{" "}
              UTC)
            </span>
            <div className="flex items-center gap-3">
              <span className="text-[11px] text-slate-400">
                Source: {snapshot.scenario.dataset_source}
              </span>
              {snapshot.minutes_to_Event !== null && (
                <span className="rounded-full bg-rose-500/15 border border-rose-500/40 px-2.5 py-0.5 text-[11px] font-semibold text-rose-300">
                  {snapshot.minutes_to_Event === 0
                    ? "T-0m Terminal Incident Window"
                    : `T-${snapshot.minutes_to_Event.toFixed(0)}m Prior to Outage`}
                </span>
              )}
            </div>
          </div>
          <input
            type="range"
            min={0}
            max={Math.max(0, snapshot.total_windows - 1)}
            value={snapshot.current_window_index}
            onChange={(e) => onScrub(Number(e.target.value))}
            className="w-full accent-cyan-400 cursor-pointer h-2 bg-slate-800 rounded-lg"
          />
          <p className="text-[11px] text-slate-400 mt-1">
            {snapshot.scenario.description} —{" "}
            <span className="text-cyan-300">
              {snapshot.scenario.expected_behavior}
            </span>
          </p>
        </div>
      </div>

      {/* KPI Strip */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
        <div className="rounded-xl border border-slate-800 bg-slate-900/80 p-3.5">
          <div className="text-[11px] uppercase tracking-wider text-slate-400">
            Predicted Failure Risk
          </div>
          <div className="mt-1.5 flex items-center justify-between">
            <span
              className={`rounded-md border px-2.5 py-0.5 text-sm font-bold ${riskBadgeClass}`}
            >
              {prediction.risk_level} Risk
            </span>
            <span className="text-xl font-bold text-white">
              {(prediction.failure_probability * 100).toFixed(1)}%
            </span>
          </div>
          <div className="mt-1 text-[11px] text-slate-400 truncate">
            {prediction.model_variant} • {prediction.risk_pattern}
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/80 p-3.5">
          <div className="text-[11px] uppercase tracking-wider text-slate-400">
            Estimated Time-to-Failure
          </div>
          <div className="mt-1.5 flex items-center gap-2">
            <Clock className="h-5 w-5 text-cyan-400" />
            <span className="text-xl font-bold text-white">
              {prediction.ttf_minutes !== null
                ? `~${prediction.ttf_minutes.toFixed(1)} min`
                : "Stable (>30m)"}
            </span>
          </div>
          <div className="mt-1 text-[11px] text-slate-400">
            Rolling saturation & error-velocity forecast
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/80 p-3.5">
          <div className="text-[11px] uppercase tracking-wider text-slate-400">
            Correlated Root Cause
          </div>
          <div className="mt-1.5 text-base font-bold text-rose-300 truncate">
            {correlation.root_cause_service ?? "None (Nominal)"}
          </div>
          <div className="mt-1 text-[11px] text-slate-400">
            {correlation.affected_services.length > 0
              ? `${correlation.affected_services.length} affected service(s), ${correlation.causal_edges.length} causal edge(s)`
              : "Zero cross-service cascades active"}
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/80 p-3.5">
          <div className="text-[11px] uppercase tracking-wider text-slate-400">
            Anomaly & Benign-Burst Gate
          </div>
          <div className="mt-1.5 flex items-baseline gap-2">
            <span className="text-xl font-bold text-white">
              {anomalousCount} Active
            </span>
            {benignSuppressedCount > 0 && (
              <span className="text-xs font-semibold text-sky-400">
                • {benignSuppressedCount} Benign Suppressed
              </span>
            )}
          </div>
          <div className="mt-1 text-[11px] text-slate-400">
            {baselineFalseAlarms > 0
              ? `Avoided ${baselineFalseAlarms} static 3σ false alarm(s)!`
              : "Drain template entropy + EWMA drift verified"}
          </div>
        </div>
      </div>

      {/* Main 2-Column Operational Workspace */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
        {/* Left 7 Cols: ReactFlow Causal Graph + Timeline + Structured Logs */}
        <div className="xl:col-span-7 space-y-4">
          <div className="rounded-xl border border-slate-800 bg-slate-900/80 p-3.5">
            <div className="flex items-center justify-between mb-2">
              <div>
                <h3 className="text-sm font-bold text-white">
                  Cross-Service Health & Causal Root-Cause Evidence Graph
                </h3>
                <p className="text-[11px] text-slate-400">
                  Agent 3 (`CorrelationAgent`): Directed propagation from
                  upstream dependency to downstream caller (`+lag`, shared
                  trace).
                </p>
              </div>
              <span className="text-[11px] font-mono text-slate-400">
                NetworkX + ReactFlow
              </span>
            </div>
            <ServiceEvidenceGraph correlation={correlation} />
            {correlation.causal_edges.length > 0 && (
              <div className="mt-2.5 space-y-1">
                {correlation.causal_edges.map((ce, i) => (
                  <div
                    key={i}
                    className="rounded bg-rose-950/40 border border-rose-800/40 px-2.5 py-1 text-[11px] text-rose-200"
                  >
                    <strong>Causal Link:</strong> {ce.rationale}
                  </div>
                ))}
              </div>
            )}
          </div>

          {/* Structured Normalized Log Stream & Anomaly Evidence */}
          <div className="rounded-xl border border-slate-800 bg-slate-900/80 p-3.5">
            <div className="flex items-center justify-between mb-2">
              <h3 className="text-sm font-bold text-white">
                Agent 1 & 2: Structured Log Stream & Early-Warning Signals
              </h3>
              <span className="text-[11px] text-slate-400">
                Showing {recent_logs.length} prioritized events in W
                {String(snapshot.current_window_index).padStart(2, "0")}
              </span>
            </div>

            <div className="space-y-1.5 mb-3">
              {anomalies
                .filter(
                  (a) => a.is_anomalous || a.category === "BENIGN_SPIKE_SUPPRESSED"
                )
                .map((a) => (
                  <div
                    key={a.window_id}
                    className={`rounded-lg border px-3 py-2 text-xs flex items-start gap-2 ${
                      a.category === "BENIGN_SPIKE_SUPPRESSED"
                        ? "border-sky-500/40 bg-sky-950/30 text-sky-200"
                        : "border-amber-500/40 bg-amber-950/30 text-amber-100"
                    }`}
                  >
                    {a.category === "BENIGN_SPIKE_SUPPRESSED" ? (
                      <CheckCircle2 className="h-4 w-4 text-sky-400 shrink-0 mt-0.5" />
                    ) : (
                      <AlertTriangle className="h-4 w-4 text-amber-400 shrink-0 mt-0.5" />
                    )}
                    <div className="flex-1">
                      <div className="font-semibold">
                        [{a.service}] {a.category} (score{" "}
                        {a.anomaly_score.toFixed(2)})
                      </div>
                      <div className="text-[11px] opacity-90">{a.summary}</div>
                    </div>
                  </div>
                ))}
            </div>

            <div className="max-h-[250px] overflow-y-auto rounded-lg border border-slate-800 bg-slate-950 p-2 font-mono text-[11px] space-y-1">
              {recent_logs.map((ev) => {
                const sevStyle =
                  ev.severity === "FATAL" || ev.severity === "ERROR"
                    ? "text-rose-400 font-bold"
                    : ev.severity === "WARN"
                    ? "text-amber-300 font-semibold"
                    : "text-emerald-400";
                return (
                  <div
                    key={ev.log_id}
                    className="flex flex-wrap items-baseline gap-x-2 border-b border-slate-900 pb-1"
                  >
                    <span className="text-slate-500">{ev.log_id}</span>
                    <span className="text-cyan-300">{ev.service}</span>
                    <span className={sevStyle}>{ev.severity}</span>
                    <span className="rounded bg-slate-800 px-1 text-[10px] text-slate-300">
                      {ev.template_id}
                    </span>
                    <span className="text-slate-200 flex-1 break-all">
                      {ev.raw_message}
                    </span>
                  </div>
                );
              })}
            </div>
          </div>
        </div>

        {/* Right 5 Cols: Shapley XAI + Guarded Remediations + AI Advisor NL Q&A */}
        <div className="xl:col-span-5 space-y-4">
          {/* Prediction + Shapley Drivers */}
          <div className="rounded-xl border border-slate-800 bg-slate-900/80 p-3.5">
            <h3 className="text-sm font-bold text-white">
              Agent 4: Explainable Failure Prediction (Exact Shapley Drivers)
            </h3>
            <p className="text-xs text-slate-300 mt-1">
              {prediction.explanation}
            </p>
            <div className="mt-3 space-y-2">
              {prediction.shap_drivers.map((d) => {
                const pct = Math.min(100, Math.abs(d.shap_impact) * 260);
                const positive = d.shap_impact >= 0;
                return (
                  <div key={d.feature} className="text-xs">
                    <div className="flex justify-between text-[11px] mb-0.5">
                      <span className="text-slate-200 font-medium">
                        {d.display_name}{" "}
                        <span className="text-slate-500">
                          (val={d.value.toFixed(2)})
                        </span>
                      </span>
                      <span
                        className={
                          positive
                            ? "text-rose-400 font-mono font-semibold"
                            : "text-emerald-400 font-mono"
                        }
                      >
                        {d.shap_impact >= 0 ? "+" : ""}
                        {d.shap_impact.toFixed(3)}
                      </span>
                    </div>
                    <div className="h-2 w-full rounded bg-slate-800 overflow-hidden">
                      <div
                        style={{ width: `${Math.max(4, pct)}%` }}
                        className={`h-full rounded ${
                          positive ? "bg-rose-500" : "bg-emerald-500"
                        }`}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          </div>

          {/* Remediation Recommendations + Deterministic Safety Gate */}
          <div className="rounded-xl border border-slate-800 bg-slate-900/80 p-3.5">
            <div className="flex items-center justify-between mb-2">
              <h3 className="text-sm font-bold text-white">
                Agent 5 + SafetyGate: Preventive & Corrective Actions
              </h3>
              <span className="text-[10px] uppercase tracking-wider text-cyan-400 font-semibold">
                Hybrid RAG + Guardrail
              </span>
            </div>

            {recommendations.length === 0 ? (
              <div className="rounded-lg border border-slate-800 bg-slate-950/60 p-3 text-xs text-slate-400">
                All services nominal — zero preventive interventions required in
                this window.
              </div>
            ) : (
              <div className="space-y-2.5">
                {recommendations.map((rec) => {
                  const isClamped =
                    rec.safety_status === "CLAMPED_HUMAN_APPROVAL";
                  const isBlocked = rec.safety_status === "BLOCKED";
                  return (
                    <div
                      key={rec.action_id}
                      className="rounded-lg border border-slate-700/80 bg-slate-950 p-3 space-y-1.5"
                    >
                      <div className="flex items-start justify-between gap-2">
                        <div>
                          <span className="text-[10px] font-mono text-cyan-400">
                            {rec.runbook_id} • target: {rec.target_service}
                          </span>
                          <h4 className="text-xs font-bold text-white">
                            {rec.title}
                          </h4>
                        </div>
                        <span
                          className={`inline-flex items-center gap-1 rounded px-2 py-0.5 text-[10px] font-bold shrink-0 ${
                            isBlocked
                              ? "bg-rose-500/20 text-rose-300 border border-rose-500/40"
                              : isClamped
                              ? "bg-amber-500/20 text-amber-300 border border-amber-500/40"
                              : "bg-emerald-500/20 text-emerald-300 border border-emerald-500/40"
                          }`}
                        >
                          {isClamped || isBlocked ? (
                            <ShieldAlert className="h-3 w-3" />
                          ) : (
                            <ShieldCheck className="h-3 w-3" />
                          )}
                          {rec.safety_status}
                        </span>
                      </div>

                      <p className="text-[11px] text-slate-300">
                        {rec.expected_impact}
                      </p>
                      <div className="rounded bg-slate-900 px-2 py-1 font-mono text-[10px] text-cyan-200 overflow-x-auto">
                        $ {rec.command_hint}
                      </div>

                      <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-slate-400 pt-1">
                        <span>
                          Confidence:{" "}
                          <strong className="text-white">
                            {(rec.confidence * 100).toFixed(0)}%
                          </strong>
                        </span>
                        <span>
                          Est. Recovery:{" "}
                          <strong className="text-white">
                            ~{rec.estimated_recovery_min} min
                          </strong>
                        </span>
                        <span>
                          Verified Logs:{" "}
                          <strong className="text-slate-200 font-mono">
                            {rec.cited_log_ids.slice(0, 2).join(", ")}
                          </strong>
                        </span>
                      </div>
                      <div className="text-[10px] text-amber-200/90 border-t border-slate-800 pt-1">
                        Guardrail: {rec.safety_reason}
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </div>

          {/* Natural Language AI Advisor */}
          <div className="rounded-xl border border-slate-800 bg-slate-900/80 p-3.5">
            <div className="flex items-center justify-between mb-2">
              <div className="flex items-center gap-1.5">
                <MessageSquare className="h-4 w-4 text-cyan-400" />
                <h3 className="text-sm font-bold text-white">
                  Natural-Language AI Advisor
                </h3>
              </div>
              <span className="text-[10px] text-slate-400">
                {snapshot.telemetry.air_gap_mode
                  ? "AIR-GAP LOCAL MODE"
                  : "3-Tier Hybrid Mode"}
              </span>
            </div>

            <div className="flex flex-wrap gap-1.5 mb-2.5">
              {QUICK_PROMPTS.map((qp) => (
                <button
                  key={qp}
                  onClick={() => handleAsk(qp)}
                  disabled={asking}
                  className="inline-flex items-center gap-1 rounded-full border border-slate-700 bg-slate-950 px-2.5 py-1 text-[10px] text-slate-300 hover:border-cyan-500 hover:text-cyan-300 transition"
                >
                  <Sparkles className="h-2.5 w-2.5 text-cyan-400" />
                  {qp}
                </button>
              ))}
            </div>

            <form
              onSubmit={(e) => {
                e.preventDefault();
                handleAsk(question);
              }}
              className="flex gap-2"
            >
              <input
                type="text"
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
                placeholder="Ask about logs, root causes, latencies, or recovery..."
                className="flex-1 rounded-lg border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs text-slate-100 focus:border-cyan-500 focus:outline-none"
              />
              <button
                type="submit"
                disabled={asking}
                className="inline-flex items-center gap-1 rounded-lg bg-cyan-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-cyan-500 disabled:opacity-50"
              >
                <Send className="h-3.5 w-3.5" />
                {asking ? "..." : "Ask"}
              </button>
            </form>

            {advisorHistory.length > 0 && (
              <div className="mt-3 max-h-[230px] overflow-y-auto space-y-2">
                {advisorHistory.map((item, i) => (
                  <div
                    key={i}
                    className="rounded-lg border border-slate-800 bg-slate-950 p-2.5 text-xs space-y-1"
                  >
                    <div className="flex items-center justify-between text-[10px] text-cyan-400">
                      <span className="font-semibold">Q: {item.question}</span>
                      <span className="font-mono">
                        {item.source_tier} • {item.latency_ms.toFixed(1)}ms
                      </span>
                    </div>
                    <div className="whitespace-pre-line text-slate-200 text-[11px] leading-relaxed">
                      {item.answer}
                    </div>
                    <div className="text-[10px] text-slate-500 font-mono">
                      Verified Citations: {item.cited_log_ids.join(", ") || "N/A"}{" "}
                      | Runbooks: {item.matched_runbooks.join(", ")}
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};
