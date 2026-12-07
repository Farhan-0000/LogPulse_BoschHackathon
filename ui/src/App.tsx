import React, { useEffect, useState } from "react";
import { Activity, BarChart3, Cpu, Shield, AlertTriangle } from "lucide-react";
import { api } from "./api";
import { DashboardSnapshot, EvaluationReport, AnomalyFindingReport } from "./types";
import { LiveOpsTab } from "./components/LiveOpsTab";
import { TelemetryTab } from "./components/TelemetryTab";
import { EvaluationTab } from "./components/EvaluationTab";
import { AnomalyFindingsTab } from "./components/AnomalyFindingsTab";

type ActiveTab = "live" | "telemetry" | "eval" | "anomalies";

export const App: React.FC = () => {
  const [activeTab, setActiveTab] = useState<ActiveTab>("live");
  const [snapshot, setSnapshot] = useState<DashboardSnapshot | null>(null);
  const [evalReport, setEvalReport] = useState<EvaluationReport | null>(null);
  const [anomalyReport, setAnomalyReport] = useState<AnomalyFindingReport | null>(null);
  const [autoPlay, setAutoPlay] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api
      .getState()
      .then(setSnapshot)
      .catch((e) => setError(String(e)));
    api
      .getEvaluation()
      .then(setEvalReport)
      .catch(() => null);
    api.getAnomalyFindings().then(setAnomalyReport).catch(() => null);
  }, []);

  useEffect(() => {
    if (!autoPlay) return;
    const timer = window.setInterval(() => {
      api
        .stepNext()
        .then(setSnapshot)
        .catch(() => setAutoPlay(false));
    }, 1100);
    return () => window.clearInterval(timer);
  }, [autoPlay]);

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      {/* Header */}
      <header className="border-b border-slate-800 bg-slate-950/95 sticky top-0 z-30 backdrop-blur">
        <div className="mx-auto max-w-[1480px] px-4 py-3 flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-br from-cyan-500 to-blue-600 shadow-lg shadow-cyan-500/20">
              <Activity className="h-5 w-5 text-white" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h1 className="text-base font-extrabold tracking-tight text-white">
                  LogPulse
                </h1>
                <span className="rounded bg-cyan-500/15 border border-cyan-500/30 px-2 py-0.5 text-[10px] font-bold text-cyan-300">
                  5-AGENT PREDICTIVE INCIDENT INTELLIGENCE
                </span>
              </div>
              <p className="text-[11px] text-slate-400">
                Drain Template Mining • ONNX INT8 Prediction • Causal RCA Graph
                • Deterministic Safety Gate
              </p>
            </div>
          </div>

          {/* 3-Tab Navigation */}
          <nav className="flex items-center gap-1.5 rounded-xl border border-slate-800 bg-slate-900 p-1">
            <button
              onClick={() => setActiveTab("live")}
              className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                activeTab === "live"
                  ? "bg-cyan-600 text-white shadow"
                  : "text-slate-300 hover:text-white"
              }`}
            >
              <Shield className="h-3.5 w-3.5" />
              1. Live Ops & Scenario Scrubber
            </button>
            <button
              onClick={() => setActiveTab("telemetry")}
              className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                activeTab === "telemetry"
                  ? "bg-cyan-600 text-white shadow"
                  : "text-slate-300 hover:text-white"
              }`}
            >
              <Cpu className="h-3.5 w-3.5" />
              2. Agent Telemetry & Edge Footprint
            </button>
            <button
              onClick={() => setActiveTab("eval")}
              className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                activeTab === "eval"
                  ? "bg-cyan-600 text-white shadow"
                  : "text-slate-300 hover:text-white"
              }`}
            >
              <BarChart3 className="h-3.5 w-3.5" />
              3. Benchmarks & Ablations
            </button>
            <button onClick={() => setActiveTab("anomalies")} className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition ${activeTab === "anomalies" ? "bg-cyan-600 text-white shadow" : "text-slate-300 hover:text-white"}`}>
              <AlertTriangle className="h-3.5 w-3.5" /> 4. Anomaly Findings
            </button>
          </nav>
        </div>
      </header>

      {/* Main Content */}
      <main className="mx-auto max-w-[1480px] px-4 py-4">
        {error && (
          <div className="mb-4 rounded-xl border border-rose-500/50 bg-rose-950/50 p-3 text-xs text-rose-200">
            Backend connection error: {error}. Ensure{" "}
            <code>uvicorn src.api.main:app --port 8000</code> is running.
          </div>
        )}

        {!snapshot ? (
          <div className="rounded-xl border border-slate-800 bg-slate-900 p-8 text-center text-sm text-slate-400">
            Initializing LogPulse 5-Agent Runtime...
          </div>
        ) : activeTab === "live" ? (
          <LiveOpsTab
            snapshot={snapshot}
            autoPlay={autoPlay}
            onToggleAutoPlay={() => setAutoPlay((v) => !v)}
            onSelectScenario={(sid) => {
              setAutoPlay(false);
              api.loadScenario(sid).then(setSnapshot);
            }}
            onScrub={(idx) => {
              setAutoPlay(false);
              api.scrubTo(idx).then(setSnapshot);
            }}
            onStep={() => api.stepNext().then(setSnapshot)}
            onUploadLogs={async (title, text) => {
              setAutoPlay(false);
              const next = await api.uploadLogs(title, text);
              setSnapshot(next);
            }}
            onAskAdvisor={(q) => api.askAdvisor(q)}
          />
        ) : activeTab === "telemetry" ? (
          <TelemetryTab
            telemetry={snapshot.telemetry}
            onToggleAirGap={(val) =>
              api.toggleSettings({ air_gap_mode: val }).then(setSnapshot)
            }
            onToggleInt8={(val) =>
              api.toggleSettings({ use_int8_onnx: val }).then(setSnapshot)
            }
          />
        ) : activeTab === "eval" ? (
          <EvaluationTab
            evalReport={evalReport}
            onReRunEval={async () => {
              const rep = await api.runEvaluation();
              setEvalReport(rep);
            }}
          />
        ) : (
          <AnomalyFindingsTab report={anomalyReport} onRefresh={async () => setAnomalyReport(await api.getAnomalyFindings())} />
        )}
      </main>
    </div>
  );
};
