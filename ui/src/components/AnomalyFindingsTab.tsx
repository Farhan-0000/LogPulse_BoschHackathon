import React, { useEffect, useMemo, useState } from "react";
import { AlertTriangle, Database, RefreshCw, ShieldCheck } from "lucide-react";
import { CartesianGrid, Line, LineChart, ReferenceDot, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api } from "../api";
import { AnomalyFindingRecord, AnomalyFindingReport, PipelineOverview, PipelineSeries } from "../types";

interface Props { report: AnomalyFindingReport | null; onRefresh: () => Promise<void>; }
type SortKey = "severity" | "dataset" | "service" | "category" | "window_start" | "anomaly_score";
const sevRank: Record<string, number> = { HIGH: 3, MEDIUM: 2, LOW: 1 };
const severityClass = (s: string) => s === "HIGH" ? "text-rose-300 bg-rose-500/15" : s === "MEDIUM" ? "text-amber-300 bg-amber-500/15" : "text-cyan-300 bg-cyan-500/15";
const label = (s: string) => s.replace(/_/g, " ").replace(/\b\w/g, (v: string) => v.toUpperCase());

export const AnomalyFindingsTab: React.FC<Props> = ({ report, onRefresh }) => {
  const [overview, setOverview] = useState<PipelineOverview | null>(null);
  const [dataset, setDataset] = useState("aiopsarena");
  const [scenario, setScenario] = useState("");
  const [service, setService] = useState("");
  const [series, setSeries] = useState<PipelineSeries | null>(null);
  const [metric, setMetric] = useState("log_volume");
  const [selected, setSelected] = useState<AnomalyFindingRecord | null>(null);
  const [severity, setSeverity] = useState("all");
  const [serviceFilter, setServiceFilter] = useState("all");
  const [categoryFilter, setCategoryFilter] = useState("all");
  const [datasetFilter, setDatasetFilter] = useState("all");
  const [sortKey, setSortKey] = useState<SortKey>("window_start");
  const [descending, setDescending] = useState(true);
  const [busy, setBusy] = useState(false);
  const findings = report?.findings ?? [];
  const scenarios = overview?.datasets.filter((d) => d.dataset === dataset) ?? [];
  const selectedDataset = scenarios.find((d) => d.scenario === scenario) ?? scenarios[0];

  const refresh = async () => {
    setBusy(true);
    try {
      const [ov] = await Promise.all([api.getPipelineOverview(), onRefresh()]);
      setOverview(ov);
    } finally { setBusy(false); }
  };
  useEffect(() => { refresh().catch(() => undefined); }, []);
  useEffect(() => {
    if (!scenarios.length) return;
    if (!scenarios.some((d) => d.scenario === scenario)) setScenario(scenarios[0].scenario);
  }, [dataset, overview]);
  useEffect(() => {
    if (!scenario) return;
    api.getPipelineSeries(dataset, scenario, service || undefined).then((data) => {
      setSeries(data);
      if (!data.metrics.some((m) => m.key === metric)) setMetric(data.metrics[0]?.key ?? "");
    }).catch(() => setSeries(null));
  }, [dataset, scenario, service]);

  const services = useMemo(() => [...new Set(findings.map((f) => f.service).filter(Boolean))].sort(), [findings]);
  const categories = useMemo(() => [...new Set(findings.map((f) => f.category).filter(Boolean))].sort(), [findings]);
  const filtered = useMemo(() => findings.filter((f) =>
    (severity === "all" || f.severity === severity) &&
    (datasetFilter === "all" || f.dataset === datasetFilter) &&
    (serviceFilter === "all" || f.service === serviceFilter) &&
    (categoryFilter === "all" || f.category === categoryFilter)
  ).sort((a, b) => {
    const av = a[sortKey] ?? "", bv = b[sortKey] ?? "";
    const cmp = sortKey === "severity" ? (sevRank[String(av)] - sevRank[String(bv)]) : sortKey === "anomaly_score" ? Number(av) - Number(bv) : String(av).localeCompare(String(bv));
    return descending ? -cmp : cmp;
  }), [findings, severity, datasetFilter, serviceFilter, categoryFilter, sortKey, descending]);

  const currentMetric = series?.metrics.find((m) => m.key === metric);
  const chartData = series?.records.map((r) => ({
    ...r, timeLabel: r.timestamp ? new Date(String(r.timestamp)).toLocaleString() : "",
    baseline: r[`baseline_${metric}`], observed: r[metric],
  })) ?? [];
  const toggleSort = (key: SortKey) => { if (key === sortKey) setDescending(!descending); else { setSortKey(key); setDescending(true); } };
  const openFinding = async (item: AnomalyFindingRecord) => {
    setSelected(item);
    try { setSelected(await api.getFinding(item.anomaly_id)); } catch { /* keep list evidence if detail endpoint is unavailable */ }
  };

  if (!report || !overview) return <div className="rounded-xl border border-slate-800 bg-slate-900 p-6 text-sm text-slate-400">Loading saved features, models, evaluation, and findings…</div>;
  const counts = report.counts;
  const activeModels = overview.models.filter((m) => m.status === "saved");
  const evalRows = overview.evaluation?.detector_comparison_macro_average ?? {};
  return <div className="space-y-4">
    <section className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-800 bg-slate-900 p-4">
      <div><h2 className="text-sm font-bold text-white">Anomaly analysis</h2><p className="mt-1 text-xs text-slate-400">Persisted Phase 3 features, Phase 5 model artifacts, and Phase 6 held-out evaluation. Refresh is read-only.</p></div>
      <div className="flex gap-2 items-center">
        <select aria-label="Select dataset" value={dataset} onChange={(e) => { setDataset(e.target.value); setService(""); }} className="rounded border border-slate-700 bg-slate-950 px-2.5 py-2 text-xs text-white">
          {[...new Set(overview.datasets.map((d) => d.dataset))].map((d) => <option key={d} value={d}>{label(d)}</option>)}
        </select>
        <select aria-label="Select scenario" value={scenario} onChange={(e) => setScenario(e.target.value)} className="max-w-64 rounded border border-slate-700 bg-slate-950 px-2.5 py-2 text-xs text-white">
          {scenarios.map((d) => <option key={d.scenario} value={d.scenario}>{d.scenario}</option>)}
        </select>
        <button onClick={() => refresh().catch(() => undefined)} disabled={busy} className="inline-flex items-center gap-2 rounded-lg bg-cyan-700 px-3 py-2 text-xs font-semibold text-white disabled:opacity-50"><RefreshCw className={`h-3.5 w-3.5 ${busy ? "animate-spin" : ""}`} />Refresh</button>
      </div>
    </section>

    <section className="grid grid-cols-2 gap-3 md:grid-cols-4 xl:grid-cols-7">
      {[["Feature rows", selectedDataset?.records ?? 0, "text-white"], ["Findings", counts.total, "text-white"], ["HIGH", counts.high, "text-rose-300"], ["MEDIUM", counts.medium, "text-amber-300"], ["LOW", counts.low, "text-cyan-300"], ["Affected services", overview.findings.affected_services, "text-white"], ["Affected entities", overview.findings.affected_entities, "text-white"]].map(([name, value, color]) => <div key={String(name)} className="rounded-xl border border-slate-800 bg-slate-900 p-3"><div className="text-[11px] text-slate-400">{name}</div><div className={`mt-1 text-xl font-bold ${color}`}>{Number(value).toLocaleString()}</div></div>)}
    </section>

    <section className="grid grid-cols-1 gap-4 xl:grid-cols-12">
      <div className="xl:col-span-8 rounded-xl border border-slate-800 bg-slate-900 p-4">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-3"><div><h3 className="text-sm font-bold text-white">Feature trend · {selectedDataset?.scenario}</h3><p className="text-[11px] text-slate-400">Dashed baseline is the median of up to 10 preceding windows (at least 3); highlighted areas overlap saved findings.</p></div>
          <div className="flex gap-2"><select aria-label="Filter service chart" value={service} onChange={(e) => setService(e.target.value)} className="rounded border border-slate-700 bg-slate-950 px-2 py-1.5 text-xs text-white"><option value="">All services</option>{series?.services.map((s) => <option key={s}>{s}</option>)}</select>
            <select aria-label="Select trend feature" value={metric} onChange={(e) => setMetric(e.target.value)} className="max-w-52 rounded border border-slate-700 bg-slate-950 px-2 py-1.5 text-xs text-white">{series?.metrics.map((m) => <option key={m.key} value={m.key}>{m.label} ({m.unit})</option>)}</select></div>
        </div>
        {chartData.length ? <div className="h-64 w-full"><ResponsiveContainer width="100%" height="100%"><LineChart data={chartData} margin={{ top: 8, right: 12, left: 2, bottom: 4 }}><CartesianGrid stroke="#1e293b" strokeDasharray="3 3"/><XAxis dataKey="timeLabel" minTickGap={48} tick={{ fill: "#94a3b8", fontSize: 10 }}/><YAxis width={68} tick={{ fill: "#94a3b8", fontSize: 10 }} label={{ value: currentMetric?.unit ?? "", angle: -90, position: "insideLeft", fill: "#94a3b8", fontSize: 10 }}/><Tooltip labelStyle={{ color: "#e2e8f0" }} contentStyle={{ background: "#0f172a", borderColor: "#334155", fontSize: 11 }}/><Line type="monotone" dataKey="observed" name={`${currentMetric?.label ?? metric} observed`} stroke="#22d3ee" dot={false} connectNulls={false}/><Line type="monotone" dataKey="baseline" name="Prior-window median" stroke="#fbbf24" strokeDasharray="5 4" dot={false} connectNulls={false}/>{chartData.filter((p) => p.anomalous && typeof p.observed === "number").map((p, i) => <ReferenceDot key={i} x={p.timeLabel} y={p.observed as number} r={4} fill="#fb7185" stroke="#fff" strokeWidth={1}/>)}</LineChart></ResponsiveContainer></div> : <p className="py-16 text-center text-xs text-slate-500">No available observations for this selection.</p>}
      </div>
      <div className="xl:col-span-4 space-y-4">
        <div className="rounded-xl border border-slate-800 bg-slate-900 p-4"><h3 className="flex items-center gap-2 text-sm font-bold text-white"><ShieldCheck className="h-4 w-4 text-emerald-300"/>Model and run status</h3><div className="mt-3 grid grid-cols-2 gap-2 text-xs"><div className="rounded bg-slate-950 p-2"><div className="text-slate-500">Saved detectors</div><div className="mt-1 font-semibold text-white">{activeModels.length ? `${activeModels.length} run artifacts` : "None"}</div></div><div className="rounded bg-slate-950 p-2"><div className="text-slate-500">Training activity</div><div className={`mt-1 font-semibold ${overview.training.active ? "text-amber-300" : "text-emerald-300"}`}>{overview.training.active ? "Active" : "Idle"}</div></div></div><p className="mt-2 text-[11px] text-slate-400">Last saved run: {overview.training.last_completed ? new Date(overview.training.last_completed).toLocaleString() : "Unavailable"}</p>{activeModels.slice(0,3).map((m) => <details key={`${m.dataset}-${m.scenario}-${m.run_id}`} className="mt-2 rounded border border-slate-800 bg-slate-950 p-2"><summary className="cursor-pointer text-xs text-cyan-200">{m.dataset}/{m.scenario} · {m.run_id}</summary><div className="mt-2 space-y-1 text-[10px] text-slate-400"><div>{m.rows?.toLocaleString()} training rows · {m.features} features · {m.training_seconds}s</div><div>Threshold {m.threshold ?? "n/a"} ({m.threshold_source ?? "source n/a"})</div><div>Config: {JSON.stringify(m.configuration)}</div><div>Artifact: {m.artifact_path}</div></div></details>)}</div>
        <div className="rounded-xl border border-slate-800 bg-slate-900 p-4"><h3 className="flex items-center gap-2 text-sm font-bold text-white"><Database className="h-4 w-4 text-cyan-300"/>Selected data quality</h3><p className="mt-1 text-[11px] text-slate-400">{selectedDataset?.records.toLocaleString()} windows · {selectedDataset?.services} services · {selectedDataset?.entities} identifiers</p><div className="mt-2 max-h-24 overflow-auto space-y-1">{selectedDataset?.features.slice(0,8).map((f) => <div key={f} className="flex justify-between text-[10px]"><span className="text-slate-300">{label(f)}</span><span className="text-slate-500">{((selectedDataset.missingness[f] ?? 0)*100).toFixed(1)}% missing</span></div>)}</div><p className="mt-2 text-[10px] text-slate-500">Feature dictionary: {overview.feature_dictionary ?? "not generated"}</p></div>
      </div>
    </section>

    <section className="rounded-xl border border-slate-800 bg-slate-900 p-4">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2"><div><h3 className="text-sm font-bold text-white">Consolidated anomaly findings</h3><p className="text-[11px] text-slate-400">Select a row to inspect detector votes, feature comparison, messages, traces, and source IDs.</p></div><div className="flex flex-wrap gap-2">
        <select aria-label="Filter severity" value={severity} onChange={(e) => setSeverity(e.target.value)} className="rounded border border-slate-700 bg-slate-950 px-2 py-1.5 text-xs text-white"><option value="all">All severity</option>{["HIGH","MEDIUM","LOW"].map((x)=><option key={x}>{x}</option>)}</select>
        <select aria-label="Filter dataset" value={datasetFilter} onChange={(e) => setDatasetFilter(e.target.value)} className="rounded border border-slate-700 bg-slate-950 px-2 py-1.5 text-xs text-white"><option value="all">All datasets</option>{[...new Set(findings.map(f=>f.dataset))].map(x=><option key={x}>{x}</option>)}</select>
        <select aria-label="Filter service" value={serviceFilter} onChange={(e) => setServiceFilter(e.target.value)} className="max-w-48 rounded border border-slate-700 bg-slate-950 px-2 py-1.5 text-xs text-white"><option value="all">All services</option>{services.map(x=><option key={x}>{x}</option>)}</select>
        <select aria-label="Filter category" value={categoryFilter} onChange={(e) => setCategoryFilter(e.target.value)} className="max-w-52 rounded border border-slate-700 bg-slate-950 px-2 py-1.5 text-xs text-white"><option value="all">All categories</option>{categories.map(x=><option key={x}>{x}</option>)}</select>
      </div></div>
      <div className="max-h-[48vh] overflow-auto"><table className="w-full min-w-[850px] text-left text-xs"><thead className="sticky top-0 bg-slate-800 text-slate-300"><tr>{([["severity","Severity"],["dataset","Dataset / scenario"],["service","Service / component"],["category","Type"],["window_start","Time window"],["anomaly_score","Score"]] as [SortKey,string][]).map(([key,name])=><th key={key} className="px-3 py-2"><button onClick={()=>toggleSort(key)}>{name} {sortKey===key?(descending?"↓":"↑"):""}</button></th>)}</tr></thead><tbody>{filtered.map((f)=><tr key={f.anomaly_id} onClick={()=>openFinding(f)} className={`cursor-pointer border-t border-slate-800 hover:bg-slate-800/70 ${selected?.anomaly_id===f.anomaly_id?"bg-slate-800/60":""}`}><td className="px-3 py-2"><span className={`rounded px-2 py-1 font-bold ${severityClass(f.severity)}`}>{f.severity}</span></td><td className="px-3 py-2 text-slate-300">{f.dataset} / {f.scenario}</td><td className="px-3 py-2 text-slate-200">{f.service}{f.component?` / ${f.component}`:""}</td><td className="px-3 py-2 text-slate-300">{label(f.category)}</td><td className="px-3 py-2 font-mono text-slate-300">{new Date(f.window_start).toLocaleString()}</td><td className="px-3 py-2 font-mono text-cyan-200">{Number(f.anomaly_score).toFixed(2)}</td></tr>)}</tbody></table>{!filtered.length&&<p className="p-6 text-center text-xs text-slate-500">No findings match these filters.</p>}</div>
    </section>

    <section className="grid grid-cols-1 gap-4 xl:grid-cols-2">
      <div className="rounded-xl border border-slate-800 bg-slate-900 p-4"><h3 className="text-sm font-bold text-white">Held-out detector comparison</h3>{Object.keys(evalRows).length ? <div className="mt-3 overflow-auto"><table className="w-full text-left text-xs"><thead className="text-slate-500"><tr><th className="pb-2">Detector</th><th>Precision</th><th>Recall</th><th>F1</th><th>FPR</th></tr></thead><tbody>{Object.entries(evalRows).map(([name,vals])=><tr key={name} className="border-t border-slate-800"><td className="py-2 text-slate-200">{label(name)}</td><td>{(vals.precision*100).toFixed(1)}%</td><td>{(vals.recall*100).toFixed(1)}%</td><td>{vals.f1.toFixed(3)}</td><td className="text-rose-300">{(vals.false_positive_rate*100).toFixed(1)}%</td></tr>)}</tbody></table><p className="mt-2 text-[10px] text-slate-500">Macro average across saved scenarios. Per-scenario test results:</p>{overview.evaluation?.datasets?.map((d)=><details key={`${d.dataset}-${d.scenario}`} className="mt-2 rounded border border-slate-800 bg-slate-950 p-2"><summary className="cursor-pointer text-[11px] text-cyan-200">{d.dataset}/{d.scenario} · {d.test_rows} test windows · {d.positive_labels} positive labels</summary><div className="mt-2 space-y-1 text-[10px] text-slate-400">{Object.entries(d.metrics).map(([name,m])=><div key={name}>{label(name)}: P {(m.precision*100).toFixed(1)}% · R {(m.recall*100).toFixed(1)}% · F1 {m.f1.toFixed(3)} · FPR {(m.false_positive_rate*100).toFixed(1)}% · TP/FP/TN/FN {m.true_positives}/{m.false_positives}/{m.true_negatives}/{m.false_negatives}</div>)}<div className="pt-1">Evaluation unit: {d.evaluation_unit}</div><pre className="max-h-24 overflow-auto rounded bg-slate-900 p-1">{JSON.stringify(d.split_limitations??{},null,2)}</pre></div></details>)}</div> : <p className="mt-3 text-xs text-slate-500">No Phase 6 evaluation report is saved yet.</p>}</div>
      <div className="rounded-xl border border-slate-800 bg-slate-900 p-4"><h3 className="text-sm font-bold text-white">Finding detail {selected&&<span className="font-mono text-cyan-300">· {selected.anomaly_id}</span>}</h3>{selected ? <div className="mt-3 max-h-[340px] space-y-3 overflow-auto text-xs"><div><span className={`rounded px-2 py-1 font-bold ${severityClass(selected.severity)}`}>{selected.severity}</span><p className="mt-2 text-slate-200">{selected.explanation}</p><p className="mt-1 text-slate-400">{selected.dataset}/{selected.scenario} · {selected.service}{selected.component?`/${selected.component}`:""} · {selected.window_count??1} window(s)</p></div>
        <div><h4 className="mb-1 font-semibold text-slate-300">Baseline vs observed</h4><pre className="max-h-32 overflow-auto rounded bg-slate-950 p-2 text-[10px] text-cyan-100">{JSON.stringify(selected.baseline_vs_observed??{},null,2)}</pre></div>
        <div><h4 className="mb-1 font-semibold text-slate-300">Detector outputs</h4><pre className="max-h-32 overflow-auto rounded bg-slate-950 p-2 text-[10px] text-cyan-100">{JSON.stringify(selected.detector_results??selected.detectors,null,2)}</pre></div>
        <div><h4 className="mb-1 font-semibold text-slate-300">Supporting logs</h4>{selected.supporting_logs?.length ? selected.supporting_logs.map((log,i)=><div key={i} className="mb-1 rounded bg-slate-950 p-2 text-[10px] text-slate-300"><span className="font-mono text-cyan-300">{log.log_id??"source"} </span>{log.message}</div>):<p className="text-slate-500">No raw message was retained for this finding.</p>}</div>
        <div><h4 className="mb-1 font-semibold text-slate-300">Features, entities, traces, and source records</h4><p className="text-slate-400">Features: {selected.contributing_features?.join(", ")||"none"}</p><p className="mt-1 break-all text-slate-400">Entities: {selected.entity_ids?.join(", ")||"none"}<br/>Trace IDs: {selected.trace_ids?.slice(0,12).join(", ")||"none"}<br/>Source records: {selected.source_record_ids?.slice(0,20).join(", ")||"none"}</p></div>
      </div>:<p className="mt-3 text-xs text-slate-500"><AlertTriangle className="mr-1 inline h-3 w-3"/>Select an anomaly row to view the retained evidence.</p>}</div>
    </section>
  </div>;
};
