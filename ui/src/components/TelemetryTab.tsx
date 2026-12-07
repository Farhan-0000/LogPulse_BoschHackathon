import React from "react";
import {
  Cpu,
  HardDrive,
  Lock,
  ShieldCheck,
  Wifi,
  WifiOff,
  Zap,
} from "lucide-react";
import { TelemetrySnapshot } from "../types";

interface Props {
  telemetry: TelemetrySnapshot;
  onToggleAirGap: (val: boolean) => void;
  onToggleInt8: (val: boolean) => void;
}

export const TelemetryTab: React.FC<Props> = ({
  telemetry,
  onToggleAirGap,
  onToggleInt8,
}) => {
  const ramPct = Math.min(
    100,
    (telemetry.process_ram_mb / telemetry.ram_budget_mb) * 100
  );

  return (
    <div className="space-y-4">
      {/* Interactive Edge & Air-Gap Controls */}
      <div className="rounded-xl border border-slate-800 bg-slate-900/90 p-4 flex flex-wrap items-center justify-between gap-4">
        <div>
          <h3 className="text-sm font-bold text-white">
            Software-in-the-Loop (SiL) Edge Gateway & Resilience Controls
          </h3>
          <p className="text-xs text-slate-400 mt-0.5">
            Target envelope: Docker{" "}
            <code className="text-cyan-300">--cpus="1.0" --memory="512m"</code>{" "}
            • Orchestrator:{" "}
            <strong className="text-slate-200">
              {telemetry.orchestrator_backend}
            </strong>
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <button
            onClick={() => onToggleAirGap(!telemetry.air_gap_mode)}
            className={`inline-flex items-center gap-2 rounded-lg border px-3.5 py-2 text-xs font-bold transition ${
              telemetry.air_gap_mode
                ? "border-amber-500/60 bg-amber-500/20 text-amber-200"
                : "border-emerald-500/50 bg-emerald-500/15 text-emerald-300"
            }`}
          >
            {telemetry.air_gap_mode ? (
              <>
                <WifiOff className="h-4 w-4" /> Air-Gap Mode: ON (100% Offline)
              </>
            ) : (
              <>
                <Wifi className="h-4 w-4" /> Air-Gap Mode: OFF (Hybrid Cloud/Local)
              </>
            )}
          </button>

          <button
            onClick={() =>
              onToggleInt8(telemetry.active_onnx_variant !== "INT8")
            }
            className="inline-flex items-center gap-2 rounded-lg border border-cyan-500/50 bg-cyan-500/15 px-3.5 py-2 text-xs font-bold text-cyan-200 hover:bg-cyan-500/25 transition"
          >
            <Cpu className="h-4 w-4" />
            Active ONNX Precision: {telemetry.active_onnx_variant} (Switch to{" "}
            {telemetry.active_onnx_variant === "INT8" ? "FP32" : "INT8"})
          </button>
        </div>
      </div>

      {/* Systems Rigor KPI Cards */}
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-3">
        <div className="rounded-xl border border-slate-800 bg-slate-900/80 p-4">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>End-to-End Window Latency</span>
            <Zap className="h-4 w-4 text-cyan-400" />
          </div>
          <div className="mt-2 text-2xl font-bold text-white">
            p50: {telemetry.p50_pipeline_ms.toFixed(2)} ms
          </div>
          <div className="text-xs text-cyan-300 font-mono mt-0.5">
            p95: {telemetry.p95_pipeline_ms.toFixed(2)} ms • ~
            {telemetry.throughput_logs_per_sec.toLocaleString()} logs/s
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/80 p-4">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Process Memory vs Edge Cap</span>
            <HardDrive className="h-4 w-4 text-emerald-400" />
          </div>
          <div className="mt-2 text-2xl font-bold text-white">
            {telemetry.process_ram_mb.toFixed(1)} MB{" "}
            <span className="text-sm font-normal text-slate-400">
              / {telemetry.ram_budget_mb.toFixed(0)} MB
            </span>
          </div>
          <div className="mt-2 h-2 w-full rounded bg-slate-800 overflow-hidden">
            <div
              style={{ width: `${ramPct}%` }}
              className={`h-full rounded ${
                ramPct > 85 ? "bg-rose-500" : "bg-emerald-500"
              }`}
            />
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/80 p-4">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>ONNX Quantization Footprint</span>
            <Lock className="h-4 w-4 text-purple-400" />
          </div>
          <div className="mt-2 text-2xl font-bold text-white">
            {telemetry.compression_ratio}x Smaller
          </div>
          <div className="text-xs text-slate-300 mt-0.5 font-mono">
            FP32: {telemetry.fp32_size_kb} KB → INT8: {telemetry.int8_size_kb}{" "}
            KB
          </div>
          <div className="text-[11px] text-emerald-400 mt-1">
            SHA-256 Checksum:{" "}
            {telemetry.sha256_verified ? "VERIFIED" : "FALLBACK MODE"} (
            {telemetry.onnx_threads} CPU threads)
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/80 p-4">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span>Deterministic Safety Guardrail</span>
            <ShieldCheck className="h-4 w-4 text-amber-400" />
          </div>
          <div className="mt-2 text-2xl font-bold text-white">
            {telemetry.safety_clamps_total} Clamps
          </div>
          <div className="text-xs text-slate-400 mt-0.5">
            {telemetry.safety_blocks_total} destructive blocks • 100% log_id
            citation verification
          </div>
        </div>
      </div>

      {/* Per-Agent Execution Trace */}
      <div className="rounded-xl border border-slate-800 bg-slate-900/80 p-4">
        <h3 className="text-sm font-bold text-white mb-3">
          Live 5-Agent + SafetyValidator Execution Trace
        </h3>
        <div className="space-y-2.5">
          {telemetry.recent_agent_trace.map((step, idx) => (
            <div
              key={step.agent_id}
              className="rounded-lg border border-slate-800 bg-slate-950 p-3 flex flex-wrap items-center justify-between gap-3"
            >
              <div className="flex items-center gap-3">
                <span className="flex h-6 w-6 items-center justify-center rounded-full bg-cyan-500/20 text-xs font-bold text-cyan-300">
                  {idx + 1}
                </span>
                <div>
                  <div className="text-xs font-bold text-white">
                    {step.agent_name}
                  </div>
                  <div className="text-[11px] text-slate-400">{step.summary}</div>
                </div>
              </div>
              <div className="flex items-center gap-3">
                <span
                  className={`rounded px-2 py-0.5 text-[10px] font-bold uppercase ${
                    step.status === "clamped"
                      ? "bg-amber-500/20 text-amber-300"
                      : "bg-emerald-500/20 text-emerald-300"
                  }`}
                >
                  {step.status}
                </span>
                <span className="font-mono text-xs font-semibold text-cyan-300 w-20 text-right">
                  {step.latency_ms.toFixed(2)} ms
                </span>
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
};
