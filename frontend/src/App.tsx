import { useEffect, useMemo, useState } from "react";
import { Alert, CssBaseline, Snackbar, ThemeProvider, type PaletteMode } from "@mui/material";
import { useCases, useHealth, useSnapshot } from "./api/client";
import { AppShell } from "./components/AppShell";
import { UploadDialog } from "./components/UploadDialog";
import { BenchmarksPage } from "./pages/BenchmarksPage";
import { IncidentDemoPage } from "./pages/IncidentDemoPage";
import { LogsAdvisorPage } from "./pages/LogsAdvisorPage";
import { buildLogPulseTheme } from "./theme";
import type { CaseSummary } from "./types/api";

function defaultWindowForCase(c: CaseSummary): number {
  const maxW = Math.max(0, c.total_windows - 1);
  if (c.failure_window_index !== null) {
    return Math.min(c.failure_window_index, maxW);
  }
  const defaults: Record<string, number> = {
    scenario_benign_batch_burst: 16,
    aiops_single_case1: 543,
    aiops_single_case2: 172,
    aiops_complex_case1: 1613,
    aiops_complex_case2: 613,
    aiops_case1: 543,
    aiops_case2: 172,
    openstack_abnormal: 88,
    bgl_full: 22523,
    hdfs_v1: 2187,
    hadoop_jobs: 2900,
  };
  if (c.case_id in defaults) {
    return Math.min(defaults[c.case_id], maxW);
  }
  return maxW;
}

export default function App() {
  const [mode, setMode] = useState<PaletteMode>("light");
  const [activeTab, setActiveTab] = useState<number>(0);
  const [caseId, setCaseId] = useState<string | null>(null);
  const [windowIndex, setWindowIndex] = useState<number>(0);
  const [autoPlay, setAutoPlay] = useState<boolean>(false);
  const [citedLogIds, setCitedLogIds] = useState<string[]>([]);
  const [uploadOpen, setUploadOpen] = useState<boolean>(false);
  const [toast, setToast] = useState<{ severity: "success" | "error" | "info"; text: string } | null>(null);

  const theme = useMemo(() => buildLogPulseTheme(mode), [mode]);
  const { data: health } = useHealth();
  const { data: cases = [], error: casesError } = useCases("all");

  // Select default scenario automatically on initial load
  useEffect(() => {
    if (!caseId && cases.length > 0) {
      const initial = cases[0];
      setCaseId(initial.case_id);
      setWindowIndex(defaultWindowForCase(initial));
    }
  }, [caseId, cases]);

  const selectedCase = useMemo(
    () => cases.find((c) => c.case_id === caseId),
    [cases, caseId]
  );

  const {
    data: snapshot,
    isLoading: snapshotLoading,
    error: snapshotError,
  } = useSnapshot(caseId, windowIndex);

  // Auto-play 1.2s deterministic window step
  useEffect(() => {
    if (!autoPlay || !selectedCase || selectedCase.total_windows <= 1) return;
    const maxW = selectedCase.total_windows - 1;
    const timer = window.setInterval(() => {
      setWindowIndex((prev) => (prev >= maxW ? 0 : prev + 1));
    }, 1200);
    return () => window.clearInterval(timer);
  }, [autoPlay, selectedCase]);

  const handleSelectCase = (nextId: string) => {
    setAutoPlay(false);
    setCitedLogIds([]);
    setCaseId(nextId);
    const target = cases.find((c) => c.case_id === nextId);
    if (target) {
      setWindowIndex(defaultWindowForCase(target));
    } else {
      setWindowIndex(0);
    }
  };

  const handleInspectLogs = (logIds: string[]) => {
    setAutoPlay(false);
    setCitedLogIds(logIds);
    setActiveTab(1);
  };

  const handleUploaded = (created: CaseSummary) => {
    setAutoPlay(false);
    setCitedLogIds([]);
    setCaseId(created.case_id);
    setWindowIndex(Math.max(0, created.total_windows - 1));
    setActiveTab(0);
    setToast({
      severity: "success",
      text: `Ingested "${created.title}" (${created.total_windows} window(s)) via Drain3.`,
    });
  };

  return (
    <ThemeProvider theme={theme}>
      <CssBaseline />
      <AppShell
        activeTab={activeTab}
        onTabChange={(tab) => {
          setAutoPlay(false);
          setActiveTab(tab);
        }}
        mode={mode}
        onToggleMode={() => setMode((m) => (m === "light" ? "dark" : "light"))}
        onOpenUpload={() => setUploadOpen(true)}
        health={health}
      >
        {casesError && (
          <Alert severity="error" sx={{ mb: 2 }}>
            Could not reach LogPulse API ({(casesError as Error).message}). Ensure FastAPI is running on port 8000.
          </Alert>
        )}

        {activeTab === 0 && (
          <IncidentDemoPage
            cases={cases}
            selectedCase={selectedCase}
            caseId={caseId}
            onSelectCase={handleSelectCase}
            windowIndex={windowIndex}
            onWindowChange={(w) => {
              setAutoPlay(false);
              setWindowIndex(w);
            }}
            autoPlay={autoPlay}
            onToggleAutoPlay={() => setAutoPlay((p) => !p)}
            snapshot={snapshot}
            isLoading={snapshotLoading}
            error={snapshotError as Error | null}
            onInspectLogs={handleInspectLogs}
          />
        )}

        {activeTab === 1 && (
          <LogsAdvisorPage
            caseId={caseId}
            selectedCase={selectedCase}
            windowIndex={windowIndex}
            citedLogIds={citedLogIds}
            onClearCitedLogIds={() => setCitedLogIds([])}
            onSetCitedLogIds={(ids) => setCitedLogIds(ids)}
          />
        )}

        {activeTab === 2 && (
          <BenchmarksPage
            health={health}
            latestTrace={snapshot?.agent_trace ?? []}
          />
        )}
      </AppShell>

      <UploadDialog
        open={uploadOpen}
        onClose={() => setUploadOpen(false)}
        onUploaded={handleUploaded}
      />

      <Snackbar
        open={Boolean(toast)}
        autoHideDuration={4500}
        onClose={() => setToast(null)}
        anchorOrigin={{ vertical: "bottom", horizontal: "right" }}
      >
        {toast ? (
          <Alert severity={toast.severity} onClose={() => setToast(null)} variant="filled">
            {toast.text}
          </Alert>
        ) : undefined}
      </Snackbar>
    </ThemeProvider>
  );
}
