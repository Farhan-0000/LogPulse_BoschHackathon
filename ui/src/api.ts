import {
  AdvisorQueryResponse,
  DashboardSnapshot,
  EvaluationReport,
  AnomalyFindingReport,
  PipelineOverview,
  PipelineSeries,
  AnomalyFindingRecord,
} from "./types";

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...init,
  });
  if (!res.ok) {
    const errText = await res.text();
    throw new Error(errText || `HTTP ${res.status}`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  getState: () => requestJson<DashboardSnapshot>("/api/state"),
  loadScenario: (scenarioId: string, step?: number) =>
    requestJson<DashboardSnapshot>(
      `/api/scenarios/${encodeURIComponent(scenarioId)}/load${
        step !== undefined ? `?step=${step}` : ""
      }`,
      { method: "POST" }
    ),
  scrubTo: (windowIndex: number) =>
    requestJson<DashboardSnapshot>(`/api/scrub/${windowIndex}`, {
      method: "POST",
    }),
  stepNext: () => requestJson<DashboardSnapshot>("/api/step", { method: "POST" }),
  uploadLogs: (title: string, rawText: string) =>
    requestJson<DashboardSnapshot>("/api/upload", {
      method: "POST",
      body: JSON.stringify({ title, raw_text: rawText }),
    }),
  toggleSettings: (payload: {
    air_gap_mode?: boolean;
    use_int8_onnx?: boolean;
  }) =>
    requestJson<DashboardSnapshot>("/api/settings/toggle", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  askAdvisor: (question: string) =>
    requestJson<AdvisorQueryResponse>("/api/advisor/ask", {
      method: "POST",
      body: JSON.stringify({ question }),
    }),
  getEvaluation: () => requestJson<EvaluationReport>("/api/eval"),
  runEvaluation: () =>
    requestJson<EvaluationReport>("/api/eval/run", { method: "POST" }),
  getAnomalyFindings: () => requestJson<AnomalyFindingReport>("/api/anomaly-findings"),
  getPipelineOverview: () => requestJson<PipelineOverview>("/api/pipeline/overview"),
  getPipelineSeries: (dataset: string, scenario: string, service?: string) => requestJson<PipelineSeries>(
    `/api/pipeline/timeseries?dataset=${encodeURIComponent(dataset)}&scenario=${encodeURIComponent(scenario)}${service ? `&service=${encodeURIComponent(service)}` : ""}`
  ),
  getFinding: (id: string) => requestJson<AnomalyFindingRecord>(`/api/pipeline/findings/${encodeURIComponent(id)}`),
};
