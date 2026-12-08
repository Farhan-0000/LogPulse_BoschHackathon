import {
  Accordion,
  AccordionDetails,
  AccordionSummary,
  Alert,
  Box,
  Button,
  Chip,
  FormControl,
  InputLabel,
  ListSubheader,
  MenuItem,
  Paper,
  Select,
  Skeleton,
  Slider,
  Stack,
  Typography,
} from "@mui/material";
import Grid from "@mui/material/Grid2";
import ExpandMoreIcon from "@mui/icons-material/ExpandMore";
import GroupsOutlinedIcon from "@mui/icons-material/GroupsOutlined";
import PauseIcon from "@mui/icons-material/Pause";
import PlayArrowIcon from "@mui/icons-material/PlayArrow";
import SkipNextIcon from "@mui/icons-material/SkipNext";
import { CausalGraph } from "../components/CausalGraph";
import { CrewInvestigationPanel } from "../components/CrewInvestigationPanel";
import { IncidentTimeline } from "../components/IncidentTimeline";
import { MetricTrendCard } from "../components/MetricTrendCard";
import { RemediationList } from "../components/RemediationList";
import { ShapBarChart } from "../components/ShapBarChart";
import { MONO_FONT } from "../theme";
import type { CaseSummary, IncidentSnapshot } from "../types/api";

interface IncidentDemoPageProps {
  cases: CaseSummary[];
  selectedCase?: CaseSummary;
  caseId: string | null;
  onSelectCase: (caseId: string) => void;
  windowIndex: number;
  onWindowChange: (w: number) => void;
  autoPlay: boolean;
  onToggleAutoPlay: () => void;
  snapshot?: IncidentSnapshot;
  isLoading: boolean;
  error: Error | null;
  onInspectLogs: (logIds: string[]) => void;
}

export function IncidentDemoPage({
  cases,
  selectedCase,
  caseId,
  onSelectCase,
  windowIndex,
  onWindowChange,
  autoPlay,
  onToggleAutoPlay,
  snapshot,
  isLoading,
  error,
  onInspectLogs,
}: IncidentDemoPageProps) {
  const scenarios = cases.filter((c) => c.kind === "scenario");
  const reals = cases.filter((c) => c.kind === "real");
  const uploads = cases.filter((c) => c.kind === "upload");

  const maxWin = Math.max(0, (selectedCase?.total_windows ?? snapshot?.total_windows ?? 1) - 1);
  const failMark = selectedCase?.failure_window_index;
  const sliderMarks = [
    { value: 0, label: "W0" },
    ...(failMark !== null && failMark !== undefined && failMark <= maxWin
      ? [{ value: failMark, label: `Fault W${failMark}` }]
      : []),
    { value: maxWin, label: `W${maxWin}` },
  ];

  const pred = snapshot?.prediction;
  const corr = snapshot?.correlation;
  const anomalies = snapshot?.anomalies ?? [];
  const activeAnomCount = anomalies.filter((a) => a.is_anomalous || a.early_warning).length;
  const benignSuppressed = anomalies.some((a) => a.category === "BENIGN_SPIKE_SUPPRESSED");

  const riskColor =
    pred?.risk_level === "High"
      ? "error"
      : pred?.risk_level === "Medium"
        ? "warning"
        : "success";

  return (
    <Stack spacing={2.5} role="tabpanel" id="panel-demo" aria-labelledby="tab-demo">
      {/* Control Bar */}
      <Paper sx={{ p: 2.5 }}>
        <Stack spacing={2}>
          <Stack
            direction={{ xs: "column", md: "row" }}
            spacing={2}
            alignItems={{ xs: "stretch", md: "center" }}
            justifyContent="space-between"
          >
            <FormControl size="small" sx={{ minWidth: { xs: "100%", md: 360 } }}>
              <InputLabel id="case-select-label">Dataset / Scenario</InputLabel>
              <Select
                labelId="case-select-label"
                label="Dataset / Scenario"
                value={caseId || ""}
                onChange={(e) => onSelectCase(e.target.value)}
              >
                {scenarios.length > 0 && <ListSubheader>Demo Scenarios</ListSubheader>}
                {scenarios.map((c) => (
                  <MenuItem key={c.case_id} value={c.case_id}>
                    {c.title}
                  </MenuItem>
                ))}
                {reals.length > 0 && <ListSubheader>Real Datasets</ListSubheader>}
                {reals.map((c) => (
                  <MenuItem key={c.case_id} value={c.case_id}>
                    {c.title}
                  </MenuItem>
                ))}
                {uploads.length > 0 && <ListSubheader>Uploads</ListSubheader>}
                {uploads.map((c) => (
                  <MenuItem key={c.case_id} value={c.case_id}>
                    {c.title}
                  </MenuItem>
                ))}
              </Select>
            </FormControl>

            <Stack direction="row" spacing={1.25} alignItems="center">
              <Button
                variant={autoPlay ? "contained" : "outlined"}
                color={autoPlay ? "warning" : "primary"}
                size="small"
                startIcon={autoPlay ? <PauseIcon /> : <PlayArrowIcon />}
                onClick={onToggleAutoPlay}
                disabled={!caseId || maxWin === 0}
              >
                {autoPlay ? "Pause" : "Auto-Play"}
              </Button>
              <Button
                variant="outlined"
                size="small"
                startIcon={<SkipNextIcon />}
                onClick={() => onWindowChange(windowIndex >= maxWin ? 0 : windowIndex + 1)}
                disabled={!caseId || maxWin === 0}
              >
                +1 Step
              </Button>
              <Chip
                size="small"
                variant="outlined"
                label={`W${String(windowIndex).padStart(2, "0")} / W${String(maxWin).padStart(2, "0")}`}
              />
            </Stack>
          </Stack>

          <Box sx={{ px: 1 }}>
            <Slider
              value={Math.min(windowIndex, maxWin)}
              min={0}
              max={maxWin}
              step={1}
              marks={sliderMarks}
              valueLabelDisplay="auto"
              valueLabelFormat={(v) => `Window W${v}`}
              onChange={(_, val) => onWindowChange(val as number)}
              aria-label="Timeline scrubber window index"
              disabled={!caseId || maxWin === 0}
            />
          </Box>

          {selectedCase && (
            <Typography variant="body2" color="text.secondary">
              {selectedCase.description}
            </Typography>
          )}
        </Stack>
      </Paper>

      {error && <Alert severity="error">Failed to load incident snapshot: {error.message}</Alert>}

      {/* 4 KPI Cards */}
      <Grid container spacing={2.5}>
        <Grid size={{ xs: 12, sm: 6, lg: 3 }}>
          <Paper sx={{ p: 2.5, height: "100%" }}>
            <Typography variant="caption" color="text.secondary">
              Failure Risk
            </Typography>
            {isLoading && !snapshot ? (
              <Skeleton variant="text" height={48} />
            ) : (
              <Stack direction="row" alignItems="center" spacing={1.5} sx={{ mt: 0.75 }}>
                <Typography variant="h4">
                  {pred ? `${Math.round(pred.failure_probability * 100)}%` : "—"}
                </Typography>
                <Chip
                  size="small"
                  color={riskColor}
                  label={pred?.risk_level || "Low"}
                />
              </Stack>
            )}
            <Typography variant="caption" color="text.secondary" sx={{ mt: 0.75, display: "block" }}>
              {pred ? `Pattern: ${pred.risk_pattern.replace(/_/g, " ")}` : "Awaiting telemetry"}
            </Typography>
          </Paper>
        </Grid>

        <Grid size={{ xs: 12, sm: 6, lg: 3 }}>
          <Paper sx={{ p: 2.5, height: "100%" }}>
            <Typography variant="caption" color="text.secondary">
              Est. Time-to-Failure
            </Typography>
            {isLoading && !snapshot ? (
              <Skeleton variant="text" height={48} />
            ) : (
              <Typography variant="h4" sx={{ mt: 0.75 }}>
                {pred?.ttf_minutes !== null && pred?.ttf_minutes !== undefined
                  ? `~${pred.ttf_minutes.toFixed(1)} min`
                  : "No upward trend"}
              </Typography>
            )}
            <Typography variant="caption" color="text.secondary" sx={{ mt: 0.75, display: "block" }}>
              {pred?.ttf_metric
                ? `Damped Holt trend on ${pred.ttf_metric}`
                : "Computed only when saturation slope rises"}
            </Typography>
          </Paper>
        </Grid>

        <Grid size={{ xs: 12, sm: 6, lg: 3 }}>
          <Paper sx={{ p: 2.5, height: "100%" }}>
            <Typography variant="caption" color="text.secondary">
              Root Cause
            </Typography>
            {isLoading && !snapshot ? (
              <Skeleton variant="text" height={48} />
            ) : (
              <Typography
                variant="h4"
                noWrap
                title={corr?.root_cause_service || "None"}
                sx={{
                  mt: 0.75,
                  fontSize: { xs: "1.4rem", lg: "1.55rem" },
                  color: corr?.root_cause_service ? "error.main" : "text.primary",
                }}
              >
                {corr?.root_cause_service || "Nominal"}
              </Typography>
            )}
            <Typography variant="caption" color="text.secondary" sx={{ mt: 0.75, display: "block" }}>
              {corr?.root_cause_service
                ? `${corr.affected_services.length} service(s) affected · ${Math.round(corr.root_cause_confidence * 100)}% conf.`
                : `All ${snapshot?.windows.length ?? 0} services healthy`}
            </Typography>
          </Paper>
        </Grid>

        <Grid size={{ xs: 12, sm: 6, lg: 3 }}>
          <Paper sx={{ p: 2.5, height: "100%" }}>
            <Typography variant="caption" color="text.secondary">
              Anomalies
            </Typography>
            {isLoading && !snapshot ? (
              <Skeleton variant="text" height={48} />
            ) : (
              <Stack direction="row" alignItems="center" spacing={1.25} sx={{ mt: 0.75 }} flexWrap="wrap">
                <Typography variant="h4">{activeAnomCount}</Typography>
                {benignSuppressed && (
                  <Chip size="small" color="info" label="Benign Burst Suppressed" />
                )}
              </Stack>
            )}
            <Typography variant="caption" color="text.secondary" sx={{ mt: 0.75, display: "block" }}>
              {snapshot
                ? `Pipeline latency: ${snapshot.total_latency_ms.toFixed(1)} ms`
                : "3-channel calibrated detector"}
            </Typography>
          </Paper>
        </Grid>
      </Grid>

      {/* 2-Column Main Workspace (7 / 5 split) */}
      <Grid container spacing={2.5} alignItems="flex-start">
        <Grid size={{ xs: 12, lg: 7 }}>
          <Stack spacing={2.5}>
            <CausalGraph correlation={corr} />
            <MetricTrendCard
              caseId={caseId}
              currentWindow={windowIndex}
              preferredService={corr?.root_cause_service || pred?.target_service}
            />
            <IncidentTimeline
              timeline={corr?.timeline ?? []}
              rootCauseService={corr?.root_cause_service}
              onInspectLogs={onInspectLogs}
            />
          </Stack>
        </Grid>

        <Grid size={{ xs: 12, lg: 5 }}>
          <Stack spacing={2.5}>
            <ShapBarChart prediction={pred} />
            <RemediationList
              remediations={snapshot?.remediations ?? []}
              onInspectLogs={onInspectLogs}
            />
          </Stack>
        </Grid>
      </Grid>

      {/* Live 5-Agent LLM Crew Investigation Panel */}
      <CrewInvestigationPanel
        caseId={caseId}
        windowIndex={windowIndex}
        onInspectLogs={onInspectLogs}
      />

      {/* Collapsible Live Multi-Agent Crew Trace (Roles, Tools, Evidence & Validation) */}
      {snapshot && snapshot.agent_trace.length > 0 && (
        <Accordion variant="outlined" sx={{ borderRadius: 2, "&:before": { display: "none" } }}>
          <AccordionSummary expandIcon={<ExpandMoreIcon />}>
            <Stack
              direction={{ xs: "column", sm: "row" }}
              spacing={1.25}
              alignItems={{ xs: "flex-start", sm: "center" }}
              justifyContent="space-between"
              sx={{ width: "100%", pr: 1 }}
            >
              <Stack direction="row" spacing={1} alignItems="center">
                <GroupsOutlinedIcon color="primary" fontSize="small" />
                <Typography variant="subtitle2" fontWeight={700}>
                  Multi-Agent Crew Execution Trace (5 Agents + SafetyValidator)
                </Typography>
                <Typography variant="caption" color="text.secondary">
                  Roles · Tools · Evidence · Validation ({snapshot.total_latency_ms.toFixed(1)} ms)
                </Typography>
              </Stack>

              <Stack direction="row" spacing={0.5} flexWrap="wrap" useFlexGap>
                {snapshot.agent_trace.map((step) => (
                  <Chip
                    key={step.agent_name}
                    size="small"
                    variant={step.status === "skipped" ? "outlined" : "filled"}
                    color={
                      step.status === "ok"
                        ? "success"
                        : step.status === "skipped"
                          ? "default"
                          : "warning"
                    }
                    label={`${step.agent_name.split(":")[0]} (${step.status === "skipped" ? "skip" : `${step.latency_ms.toFixed(1)}ms`})`}
                    sx={{ height: 20, fontSize: "0.68rem" }}
                  />
                ))}
              </Stack>
            </Stack>
          </AccordionSummary>
          <AccordionDetails>
            <Grid container spacing={1.5}>
              {snapshot.agent_trace.map((step) => (
                <Grid key={step.agent_name} size={{ xs: 12, md: 6, lg: 4 }}>
                  <Paper variant="outlined" sx={{ p: 1.5, height: "100%" }}>
                    <Stack spacing={0.75}>
                      <Stack direction="row" justifyContent="space-between" alignItems="center" gap={0.5}>
                        <Typography variant="subtitle2" fontWeight={700} noWrap>
                          {step.agent_name}
                        </Typography>
                        <Chip
                          size="small"
                          color={
                            step.status === "ok"
                              ? "success"
                              : step.status === "skipped"
                                ? "default"
                                : "warning"
                          }
                          label={step.status === "skipped" ? "skipped" : `${step.latency_ms.toFixed(1)}ms`}
                          sx={{ height: 20, fontSize: "0.68rem" }}
                        />
                      </Stack>
                      {step.role && (
                        <Typography variant="caption" color="primary.main" fontWeight={600}>
                          Role: {step.role}
                        </Typography>
                      )}
                      {step.llm_used && (
                        <Typography variant="caption" color="text.secondary" sx={{ fontFamily: MONO_FONT, fontSize: "0.68rem" }}>
                          Engine: {step.llm_used}
                        </Typography>
                      )}
                      <Typography variant="caption" color="text.secondary">
                        {step.summary}
                      </Typography>
                      {(step.evidence_produced?.length || 0) > 0 && (
                        <Box>
                          <Typography variant="caption" fontWeight={700} display="block">
                            Evidence:
                          </Typography>
                          {step.evidence_produced!.slice(0, 3).map((ev) => (
                            <Typography
                              key={ev}
                              variant="caption"
                              display="block"
                              sx={{ fontFamily: MONO_FONT, fontSize: "0.67rem", color: "text.secondary" }}
                            >
                              • {ev}
                            </Typography>
                          ))}
                        </Box>
                      )}
                      {(step.validation_checks?.length || 0) > 0 && (
                        <Box>
                          <Typography variant="caption" fontWeight={700} color="success.main" display="block">
                            Validation:
                          </Typography>
                          {step.validation_checks!.slice(0, 2).map((chk) => (
                            <Typography key={chk} variant="caption" display="block" color="text.secondary">
                              ✓ {chk}
                            </Typography>
                          ))}
                        </Box>
                      )}
                    </Stack>
                  </Paper>
                </Grid>
              ))}
            </Grid>
          </AccordionDetails>
        </Accordion>
      )}
    </Stack>
  );
}
