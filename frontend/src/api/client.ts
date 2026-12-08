import { keepPreviousData, useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import type {
  AdvisorQueryResponse,
  AgentCrewSpecResponse,
  CaseSummary,
  CrewInvestigationResponse,
  HealthResponse,
  IncidentSnapshot,
  LogSearchResponse,
  RuntimeConfigPatch,
  SystemTelemetry,
  TimeSeriesResponse,
  UnifiedEvalReport,
} from "../types/api";

export class ApiClientError extends Error {
  status: number;
  code: string;
  detail?: unknown;

  constructor(status: number, code: string, message: string, detail?: unknown) {
    super(message);
    this.status = status;
    this.code = code;
    this.detail = detail;
  }
}

async function apiFetch<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    let code = `HTTP_${res.status}`;
    let message = res.statusText || "Request failed";
    let detail: unknown;
    try {
      const errBody = await res.json();
      if (errBody && typeof errBody === "object") {
        code = String(errBody.code || code);
        message = String(errBody.message || errBody.detail || message);
        detail = errBody.detail;
      }
    } catch {
      // ignore non-JSON body
    }
    throw new ApiClientError(res.status, code, message, detail);
  }
  return (await res.json()) as T;
}

export function useHealth() {
  return useQuery({
    queryKey: ["health"],
    queryFn: ({ signal }) => apiFetch<HealthResponse>("/api/health", { signal }),
    refetchInterval: 20_000,
    staleTime: 10_000,
  });
}

export function useCases(kind: "all" | "real" | "scenario" | "upload" = "all") {
  return useQuery({
    queryKey: ["cases", kind],
    queryFn: ({ signal }) => apiFetch<CaseSummary[]>(`/api/cases?kind=${kind}`, { signal }),
    staleTime: 30_000,
  });
}

export function useSnapshot(caseId: string | null, windowIndex: number) {
  return useQuery({
    queryKey: ["snapshot", caseId, windowIndex],
    queryFn: ({ signal }) =>
      apiFetch<IncidentSnapshot>(
        `/api/cases/${encodeURIComponent(caseId!)}/snapshot?window=${windowIndex}`,
        { signal }
      ),
    enabled: Boolean(caseId),
    placeholderData: keepPreviousData,
    staleTime: 15_000,
  });
}

export function useTimeSeries(
  caseId: string | null,
  service?: string,
  metric?: string,
  limit = 500
) {
  const params = new URLSearchParams();
  if (service) params.set("service", service);
  if (metric) params.set("metric", metric);
  params.set("limit", String(limit));

  return useQuery({
    queryKey: ["timeseries", caseId, service || "all", metric || "default", limit],
    queryFn: ({ signal }) =>
      apiFetch<TimeSeriesResponse>(
        `/api/cases/${encodeURIComponent(caseId!)}/timeseries?${params.toString()}`,
        { signal }
      ),
    enabled: Boolean(caseId),
    placeholderData: keepPreviousData,
    staleTime: 30_000,
  });
}

export interface LogSearchParams {
  window?: number | null;
  service?: string;
  severity?: string;
  templateId?: string;
  q?: string;
  logIds?: string[];
  limit?: number;
}

export function useLogSearch(caseId: string | null, filters: LogSearchParams) {
  const params = new URLSearchParams();
  if (filters.logIds && filters.logIds.length > 0) {
    params.set("log_ids", filters.logIds.join(","));
  } else {
    if (filters.window !== undefined && filters.window !== null) {
      params.set("window", String(filters.window));
    }
    if (filters.service) params.set("service", filters.service);
    if (filters.severity) params.set("severity", filters.severity);
    if (filters.templateId) params.set("template_id", filters.templateId);
    if (filters.q && filters.q.trim()) params.set("q", filters.q.trim());
  }
  params.set("limit", String(filters.limit ?? 100));

  return useQuery({
    queryKey: ["logs", caseId, params.toString()],
    queryFn: ({ signal }) =>
      apiFetch<LogSearchResponse>(
        `/api/cases/${encodeURIComponent(caseId!)}/logs?${params.toString()}`,
        { signal }
      ),
    enabled: Boolean(caseId),
    placeholderData: keepPreviousData,
    staleTime: 10_000,
  });
}

export function useEvaluation() {
  return useQuery({
    queryKey: ["evaluation"],
    queryFn: ({ signal }) => apiFetch<UnifiedEvalReport>("/api/evaluation", { signal }),
    staleTime: 60_000,
    retry: false,
  });
}

export function useSystemTelemetry() {
  return useQuery({
    queryKey: ["telemetry"],
    queryFn: ({ signal }) => apiFetch<SystemTelemetry>("/api/system/telemetry", { signal }),
    refetchInterval: 10_000,
  });
}

export function useAgentCrew() {
  return useQuery({
    queryKey: ["agent-crew"],
    queryFn: ({ signal }) => apiFetch<AgentCrewSpecResponse>("/api/agents", { signal }),
    staleTime: 30_000,
  });
}

export function usePatchConfig() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (patch: RuntimeConfigPatch) =>
      apiFetch<SystemTelemetry>("/api/system/config", {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(patch),
      }),
    onSuccess: (telemetry) => {
      qc.setQueryData(["telemetry"], telemetry);
      qc.invalidateQueries({ queryKey: ["health"] });
      qc.invalidateQueries({ queryKey: ["agent-crew"] });
    },
  });
}

export function useUploadCase() {
  const qc = useQueryClient();
  return useMutation({
    mutationFn: (payload: { title: string; raw_text: string; filename?: string }) =>
      apiFetch<CaseSummary>("/api/cases/upload", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      }),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ["cases"] });
      qc.invalidateQueries({ queryKey: ["health"] });
      qc.invalidateQueries({ queryKey: ["telemetry"] });
    },
  });
}

export function useAdvisorQuery() {
  return useMutation({
    mutationFn: (payload: { caseId: string; question: string; windowIndex: number }) =>
      apiFetch<AdvisorQueryResponse>(
        `/api/cases/${encodeURIComponent(payload.caseId)}/advisor/query`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            question: payload.question,
            window_index: payload.windowIndex,
          }),
        }
      ),
  });
}

export function useRunCrewInvestigation() {
  return useMutation({
    mutationFn: (payload: {
      caseId: string;
      windowIndex: number;
      question: string;
      forceOffline?: boolean;
    }) =>
      apiFetch<CrewInvestigationResponse>(
        `/api/cases/${encodeURIComponent(payload.caseId)}/investigate`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            window_index: payload.windowIndex,
            question: payload.question,
            force_offline: Boolean(payload.forceOffline),
          }),
        }
      ),
  });
}
