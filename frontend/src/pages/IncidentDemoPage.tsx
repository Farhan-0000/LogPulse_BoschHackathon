import {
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
import PauseIcon from "@mui/icons-material/Pause";
import PlayArrowIcon from "@mui/icons-material/PlayArrow";
import SkipNextIcon from "@mui/icons-material/SkipNext";
import { CausalGraph } from "../components/CausalGraph";
import { MetricTrendCard } from "../components/MetricTrendCard";
import { RemediationList } from "../components/RemediationList";
import { RiskTimelineCard } from "../components/RiskTimelineCard";
import { ShapBarChart } from "../components/ShapBarChart";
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
            {pred?.horizon_probabilities && Object.keys(pred.horizon_probabilities).length > 0 && (
              <Stack direction="row" spacing={0.5} flexWrap="wrap" useFlexGap sx={{ mt: 0.75 }}>
                {Object.entries(pred.horizon_probabilities).map(([h, v]) => (
                  <Chip
                    key={h}
                    size="small"
                    variant="outlined"
                    label={`${h}: ${Math.round(v * 100)}%`}
                    sx={{ height: 20, fontSize: 10 }}
                  />
                ))}
              </Stack>
            )}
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
                {pred?.ttf_status === "trending" && pred?.ttf_minutes !== null && pred?.ttf_minutes !== undefined
                  ? pred.ttf_low_minutes !== null &&
                    pred.ttf_low_minutes !== undefined &&
                    pred.ttf_high_minutes !== null &&
                    pred.ttf_high_minutes !== undefined
                    ? `${pred.ttf_low_minutes.toFixed(1)}–${pred.ttf_high_minutes.toFixed(1)}m`
                    : `~${pred.ttf_minutes.toFixed(1)} min`
                  : "No trend"}
              </Typography>
            )}
            <Typography variant="caption" color="text.secondary" sx={{ mt: 0.75, display: "block" }}>
              {pred?.ttf_status === "trending" && pred?.ttf_metric && pred?.ttf_minutes !== null
                ? `Expected ${pred.ttf_minutes.toFixed(1)} min via ${pred.ttf_metric}`
                : "No rising pre-fault threshold crossing"}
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
            <RiskTimelineCard caseId={caseId} currentWindow={windowIndex} />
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
    </Stack>
  );
}
