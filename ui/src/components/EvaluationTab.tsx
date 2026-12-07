import React, { useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { RefreshCw, CheckCircle2 } from "lucide-react";
import { EvaluationReport } from "../types";

interface Props {
  evalReport: EvaluationReport | null;
  onReRunEval: () => Promise<void>;
}

export const EvaluationTab: React.FC<Props> = ({ evalReport, onReRunEval }) => {
  const [running, setRunning] = useState(false);

  const handleRun = async () => {
    setRunning(true);
    try {
      await onReRunEval();
    } finally {
      setRunning(false);
    }
  };

  if (!evalReport) {
    return (
      <div className="rounded-xl border border-slate-800 bg-slate-900 p-6 text-center">
        <p className="text-sm text-slate-300 mb-3">
          Loading comparative benchmark report (`scripts/run_eval.py`)...
        </p>
        <button
          onClick={handleRun}
          className="rounded-lg bg-cyan-600 px-4 py-2 text-xs font-bold text-white"
        >
          Run Evaluation Now
        </button>
      </div>
    );
  }

  const chartData = evalReport.ablation_rows.map((r) => ({
    name: r.model_name.replace("LogPulse 5-Agent Pipeline ", "LogPulse "),
    F1: Number((r.f1_score * 100).toFixed(1)),
    Recall: Number((r.recall * 100).toFixed(1)),
    "Benign False-Positive %": Number((r.benign_spike_fpr * 100).toFixed(1)),
  }));

  return (
    <div className="space-y-4">
      <div className="rounded-xl border border-slate-800 bg-slate-900/90 p-4 flex flex-wrap items-center justify-between gap-3">
        <div>
          <h3 className="text-sm font-bold text-white">
            Comparative Baseline & Quantization Ablation (`scripts/run_eval.py`)
          </h3>
          <p className="text-xs text-slate-400 mt-0.5">
            Evaluated across {evalReport.total_log_lines_parsed.toLocaleString()}{" "}
            attributed log lines ({evalReport.total_windows_evaluated} windows) •
            ONNX Size Reduction:{" "}
            <strong className="text-emerald-400">
              {evalReport.onnx_size_reduction_pct}%
            </strong>
          </p>
        </div>
        <button
          onClick={handleRun}
          disabled={running}
          className="inline-flex items-center gap-1.5 rounded-lg border border-cyan-500/50 bg-cyan-500/15 px-3 py-1.5 text-xs font-bold text-cyan-200 hover:bg-cyan-500/25 disabled:opacity-50"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${running ? "animate-spin" : ""}`} />
          {running ? "Running CLI Benchmark..." : "Re-Run Evaluation"}
        </button>
      </div>

      {/* Benchmark Table */}
      <div className="rounded-xl border border-slate-800 bg-slate-900/80 p-4 overflow-x-auto">
        <table className="w-full text-left text-xs">
          <thead>
            <tr className="border-b border-slate-800 text-slate-400 uppercase text-[10px]">
              <th className="pb-2">Pipeline / Baseline</th>
              <th className="pb-2">Precision</th>
              <th className="pb-2">Recall</th>
              <th className="pb-2">F1 Score</th>
              <th className="pb-2">Benign Burst FPR</th>
              <th className="pb-2">Avg Lead-Time</th>
              <th className="pb-2">p95 Latency</th>
              <th className="pb-2">Weight Size</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-800/70">
            {evalReport.ablation_rows.map((row) => {
              const isProposed = row.model_name.includes("INT8");
              return (
                <tr
                  key={row.model_name}
                  className={isProposed ? "bg-cyan-950/30 font-semibold" : ""}
                >
                  <td className="py-2.5 text-slate-100">{row.model_name}</td>
                  <td className="py-2.5 font-mono">
                    {(row.precision * 100).toFixed(1)}%
                  </td>
                  <td className="py-2.5 font-mono">
                    {(row.recall * 100).toFixed(1)}%
                  </td>
                  <td className="py-2.5 font-mono text-emerald-400 font-bold">
                    {row.f1_score.toFixed(3)}
                  </td>
                  <td
                    className={`py-2.5 font-mono ${
                      row.benign_spike_fpr > 0.2
                        ? "text-rose-400"
                        : "text-emerald-400"
                    }`}
                  >
                    {(row.benign_spike_fpr * 100).toFixed(1)}%
                  </td>
                  <td className="py-2.5 font-mono text-cyan-300">
                    {row.avg_lead_time_min.toFixed(1)} min
                  </td>
                  <td className="py-2.5 font-mono">
                    {row.p95_latency_ms.toFixed(2)} ms
                  </td>
                  <td className="py-2.5 font-mono">{row.model_size_kb} KB</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>

      {/* Chart + Key Findings */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
        <div className="lg:col-span-7 rounded-xl border border-slate-800 bg-slate-900/80 p-4">
          <h4 className="text-xs font-bold uppercase tracking-wider text-slate-300 mb-3">
            Detection F1 / Recall vs. Benign-Spike False Positive Rate (%)
          </h4>
          <div className="h-[260px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={chartData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis
                  dataKey="name"
                  tick={{ fill: "#94a3b8", fontSize: 10 }}
                />
                <YAxis tick={{ fill: "#94a3b8", fontSize: 11 }} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#0f172a",
                    borderColor: "#334155",
                    fontSize: 12,
                  }}
                />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Bar dataKey="F1" fill="#10b981" radius={[4, 4, 0, 0]} />
                <Bar dataKey="Recall" fill="#38bdf8" radius={[4, 4, 0, 0]} />
                <Bar
                  dataKey="Benign False-Positive %"
                  fill="#f43f5e"
                  radius={[4, 4, 0, 0]}
                />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="lg:col-span-5 rounded-xl border border-slate-800 bg-slate-900/80 p-4 space-y-2.5">
          <h4 className="text-xs font-bold uppercase tracking-wider text-slate-300">
            Verified Experimental Takeaways
          </h4>
          {evalReport.key_findings.map((kf, i) => (
            <div
              key={i}
              className="flex items-start gap-2 rounded-lg border border-slate-800 bg-slate-950 p-2.5 text-xs text-slate-200"
            >
              <CheckCircle2 className="h-4 w-4 text-emerald-400 shrink-0 mt-0.5" />
              <span>{kf}</span>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
};
