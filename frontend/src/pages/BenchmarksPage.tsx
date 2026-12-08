import {
  Alert,
  Box,
  Chip,
  FormControlLabel,
  LinearProgress,
  Paper,
  Skeleton,
  Stack,
  Switch,
  Table,
  TableBody,
  TableCell,
  TableContainer,
  TableHead,
  TableRow,
  Typography,
  useTheme,
} from "@mui/material";
import Grid from "@mui/material/Grid2";
import VerifiedUserIcon from "@mui/icons-material/VerifiedUser";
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
import { useEvaluation, usePatchConfig, useSystemTelemetry } from "../api/client";
import { AgentCrewPanel } from "../components/AgentCrewPanel";
import type { AgentTraceStep, BinaryMetricsRow, HealthResponse, RealHoldoutBench } from "../types/api";

interface BenchmarksPageProps {
  health?: HealthResponse;
  latestTrace: AgentTraceStep[];
}

function pct(val?: number | null): string {
  if (val === undefined || val === null) return "—";
  return `${(val * 100).toFixed(1)}%`;
}

function fmtAuroc(val?: number | null): string {
  if (val === undefined || val === null) return "—";
  return val.toFixed(3);
}

const HOLDOUT_ORDER: Array<{ key: string; label: string }> = [
  { key: "aiops_single_case1_test", label: "AIOpsArena Single Case-1 Test" },
  { key: "aiops_single_case2_test", label: "AIOpsArena Single Case-2 Test" },
  { key: "aiops_complex_case1_test", label: "AIOpsArena Complex Case-1 Test" },
  { key: "aiops_complex_case2_test", label: "AIOpsArena Complex Case-2 Test" },
  { key: "bgl_full_test", label: "LogHub BGL Full Test (25%)" },
  { key: "hdfs_v1_test", label: "LogHub HDFS_v1 Test (229.7k Blocks)" },
  { key: "hadoop_jobs_test", label: "LogHub Hadoop Test (48 Jobs)" },
  { key: "openstack_abnormal", label: "LogHub OpenStack Abnormal (198 VMs)" },
  { key: "aiops_case1_test", label: "AIOpsArena Case-1 Test" },
  { key: "aiops_case2_test", label: "AIOpsArena Case-2 Test" },
];

interface RealDisplayRow {
  id: string;
  dataset: string;
  stage: string;
  metrics: BinaryMetricsRow;
  highlight: boolean;
  note: string;
}

function buildRealHoldoutRows(realBench?: Record<string, RealHoldoutBench>): RealDisplayRow[] {
  if (!realBench) return [];
  const rows: RealDisplayRow[] = [];
  const seen = new Set<string>();

  const orderedEntries: Array<[string, string, RealHoldoutBench]> = [];
  for (const spec of HOLDOUT_ORDER) {
    if (realBench[spec.key]) {
      orderedEntries.push([spec.key, spec.label, realBench[spec.key]]);
      seen.add(spec.key);
    }
  }
  for (const [key, val] of Object.entries(realBench)) {
    if (!seen.has(key) && val) {
      orderedEntries.push([key, key.replace(/_/g, " "), val]);
    }
  }

  for (const [key, label, item] of orderedEntries) {
    // Window-based holdouts (AIOpsArena single/complex, BGL)
    if (item.baseline_3sigma_window) {
      rows.push({
        id: `${key}-base`,
        dataset: label,
        stage: "Static 3σ Baseline",
        metrics: item.baseline_3sigma_window,
        highlight: false,
        note: `${item.test_windows ?? 0} test wins (${item.fault_windows_in_test ?? 0} fault wins)`,
      });
    }
    if (item.logpulse_anomaly_window) {
      const rca = item.rca;
      const rcaText =
        rca && rca.episodes_evaluated
          ? `RCA Top-1: ${rca.episodes_top1_hits ?? 0}/${rca.episodes_evaluated} (${rca.predicted_root_service ?? "—"})`
          : rca && rca.predicted_root_service
            ? `RCA Top-1 ${rca.top1_hit ? "HIT" : "MISS"} (${rca.predicted_root_service})`
            : "Per-domain calibrated Agent 2";
      rows.push({
        id: `${key}-anom`,
        dataset: label,
        stage: "LogPulse Agent 2 (Anomaly + RCA)",
        metrics: item.logpulse_anomaly_window,
        highlight: true,
        note: rcaText,
      });
    }
    if (item.logpulse_predictor_lgbm_h15m && !item.logpulse_ch3_markov_entity) {
      rows.push({
        id: `${key}-lgbm`,
        dataset: label,
        stage: "LogPulse Real LightGBM (H=15m)",
        metrics: item.logpulse_predictor_lgbm_h15m,
        highlight: key === "bgl_full_test" || key === "aiops_single_case2_test",
        note: "5-domain LightGBM (native NaN, zero test leakage)",
      });
    }

    // Entity-session holdouts (HDFS_v1, Hadoop, OpenStack)
    if (item.baseline_3sigma_entity) {
      const totalEnt = item.total_test_entities ?? item.total_entities ?? 0;
      const trueAnom = item.true_anomalous_entities ?? 0;
      rows.push({
        id: `${key}-ent-base`,
        dataset: label,
        stage: "Static 3σ Baseline (Entity)",
        metrics: item.baseline_3sigma_entity,
        highlight: false,
        note: `${item.baseline_3sigma_entity.tp} / ${trueAnom} anomalous entities (${totalEnt.toLocaleString()} total)`,
      });
    }
    if (item.logpulse_ch3_markov_entity) {
      const trueAnom = item.true_anomalous_entities ?? 0;
      const detAnom = item.detected_anomalous_entities ?? item.logpulse_ch3_markov_entity.tp;
      rows.push({
        id: `${key}-ent-markov`,
        dataset: label,
        stage: "LogPulse Ch3 Markov + Lifecycle",
        metrics: item.logpulse_ch3_markov_entity,
        highlight: true,
        note: `${detAnom.toLocaleString()} / ${trueAnom.toLocaleString()} anomalous entities detected`,
      });
    }
  }
  return rows;
}

export function BenchmarksPage({ health, latestTrace }: BenchmarksPageProps) {
  const theme = useTheme();
  const { data: evalReport, isLoading: evalLoading, error: evalError } = useEvaluation();
  const { data: telemetry } = useSystemTelemetry();
  const patchConfig = usePatchConfig();

  const ablationMethods =
    evalReport?.ablation_summary.scenario_controlled_ablation?.methods ?? evalReport?.models ?? [];
  const realBench = evalReport?.ablation_summary.real_held_out_benchmarks;
  const realRows = buildRealHoldoutRows(realBench);
  const shaMap = evalReport?.ablation_summary.sha256_verification ?? {};
  const allShaOk =
    health?.sha256_verified ??
    (Object.keys(shaMap).length > 0 && Object.values(shaMap).every(Boolean));

  const chartData = ablationMethods.map((m) => ({
    name: m.method.includes("Static")
      ? "Static 3σ"
      : m.method.includes("IsolationForest")
        ? "Uncorrelated IF"
        : "LogPulse 5-Agent",
    F1: Number((m.f1 * 100).toFixed(1)),
    Recall: Number((m.recall * 100).toFixed(1)),
    "Benign FPR": Number((m.benign_spike_fpr * 100).toFixed(1)),
  }));

  const ramMb = telemetry?.process_rss_mb ?? 0;
  const ramPct = Math.min(100, (ramMb / 512) * 100);
  const airGap = telemetry?.air_gap_mode ?? health?.air_gap_mode ?? false;

  return (
    <Stack spacing={3} role="tabpanel" id="panel-benchmarks" aria-labelledby="tab-benchmarks">
      {evalError && (
        <Alert severity="warning">
          Evaluation report unavailable: {(evalError as Error).message}. Run{" "}
          <code>python -m backend.ml.evaluate</code> to generate it.
        </Alert>
      )}

      {/* Section A: 5-Scenario Controlled Ablation */}
      <Paper sx={{ p: 2.5 }}>
        <Stack spacing={2}>
          <Box>
            <Typography variant="h6">Section A — 5-Scenario Controlled Ablation (Leave-One-Scenario-Out)</Typography>
            <Typography variant="caption" color="text.secondary">
              {evalReport?.ablation_summary.scenario_controlled_ablation?.evaluation_protocol ||
                "Compares Static 3σ Threshold vs. Uncorrelated IsolationForest vs. LogPulse 5-Agent Pipeline."}
            </Typography>
          </Box>

          {evalLoading ? (
            <Skeleton variant="rounded" height={220} />
          ) : (
            <Grid container spacing={2.5} alignItems="center">
              <Grid size={{ xs: 12, lg: 7 }}>
                <TableContainer sx={{ border: 1, borderColor: "divider", borderRadius: 2 }}>
                  <Table size="small" aria-label="5-Scenario ablation comparison">
                    <TableHead>
                      <TableRow>
                        <TableCell>Method</TableCell>
                        <TableCell align="right">Precision</TableCell>
                        <TableCell align="right">Recall</TableCell>
                        <TableCell align="right">F1</TableCell>
                        <TableCell align="right">Benign FPR</TableCell>
                        <TableCell align="right">Avg Lead-Time</TableCell>
                        <TableCell align="right">RCA Top-1</TableCell>
                      </TableRow>
                    </TableHead>
                    <TableBody>
                      {ablationMethods.map((m) => {
                        const isLogPulse = m.method.includes("LogPulse");
                        return (
                          <TableRow
                            key={m.method}
                            sx={{
                              bgcolor: isLogPulse ? "action.selected" : undefined,
                            }}
                          >
                            <TableCell sx={{ fontWeight: isLogPulse ? 700 : 500 }}>{m.method}</TableCell>
                            <TableCell align="right">{pct(m.precision)}</TableCell>
                            <TableCell align="right">{pct(m.recall)}</TableCell>
                            <TableCell align="right" sx={{ fontWeight: isLogPulse ? 700 : 400 }}>
                              {pct(m.f1)}
                            </TableCell>
                            <TableCell align="right">
                              <Chip
                                size="small"
                                label={pct(m.benign_spike_fpr)}
                                color={m.benign_spike_fpr === 0 ? "success" : "warning"}
                                variant={m.benign_spike_fpr === 0 ? "filled" : "outlined"}
                                sx={{ height: 22 }}
                              />
                            </TableCell>
                            <TableCell align="right">
                              {m.avg_lead_time_min !== null ? `${m.avg_lead_time_min.toFixed(1)}m` : "—"}
                            </TableCell>
                            <TableCell align="right">{pct(m.rca_top1_accuracy)}</TableCell>
                          </TableRow>
                        );
                      })}
                    </TableBody>
                  </Table>
                </TableContainer>
              </Grid>

              <Grid size={{ xs: 12, lg: 5 }}>
                <Box sx={{ width: "100%", height: 230 }}>
                  <ResponsiveContainer>
                    <BarChart data={chartData} margin={{ top: 8, right: 12, left: 0, bottom: 4 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke={theme.palette.divider} />
                      <XAxis dataKey="name" tick={{ fontSize: 11, fill: theme.palette.text.secondary }} />
                      <YAxis unit="%" tick={{ fontSize: 11, fill: theme.palette.text.secondary }} width={44} />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: theme.palette.background.paper,
                          borderColor: theme.palette.divider,
                          borderRadius: 8,
                          fontSize: 12,
                        }}
                      />
                      <Legend wrapperStyle={{ fontSize: 12 }} />
                      <Bar dataKey="F1" fill={theme.palette.primary.main} radius={[4, 4, 0, 0]} />
                      <Bar dataKey="Recall" fill={theme.palette.success.main} radius={[4, 4, 0, 0]} />
                      <Bar dataKey="Benign FPR" fill={theme.palette.error.main} radius={[4, 4, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </Box>
              </Grid>
            </Grid>
          )}
        </Stack>
      </Paper>

      {/* Section B: Real Held-Out Datasets (All 5 Real Domains / 8 Holdouts) */}
      <Paper sx={{ p: 2.5 }}>
        <Stack spacing={2}>
          <Box>
            <Typography variant="h6">
              Section B — Real Held-Out Benchmarks Across 5 Domains (Zero Test/Scenario Leakage)
            </Typography>
            <Typography variant="caption" color="text.secondary">
              Strict chronological purged splits on AIOpsArena Single/Complex, BGL, and HDFS_v1; stratified small-N
              holdout on Hadoop; cross-day VM entity holdout on LogHub OpenStack.
            </Typography>
          </Box>

          <TableContainer sx={{ border: 1, borderColor: "divider", borderRadius: 2 }}>
            <Table size="small" aria-label="Real held-out datasets benchmark">
              <TableHead>
                <TableRow>
                  <TableCell>Dataset Holdout</TableCell>
                  <TableCell>Model / Stage</TableCell>
                  <TableCell align="right">Precision</TableCell>
                  <TableCell align="right">Recall</TableCell>
                  <TableCell align="right">F1</TableCell>
                  <TableCell align="right">FPR</TableCell>
                  <TableCell align="right">AUROC</TableCell>
                  <TableCell>RCA / Detection Highlight</TableCell>
                </TableRow>
              </TableHead>
              <TableBody>
                {realRows.map((row) => (
                  <TableRow
                    key={row.id}
                    sx={{ bgcolor: row.highlight ? "action.selected" : undefined }}
                  >
                    <TableCell sx={{ fontWeight: row.highlight ? 600 : 400 }}>{row.dataset}</TableCell>
                    <TableCell sx={{ fontWeight: row.highlight ? 600 : 400 }}>{row.stage}</TableCell>
                    <TableCell align="right">{pct(row.metrics.precision)}</TableCell>
                    <TableCell align="right" sx={{ fontWeight: row.highlight ? 600 : 400 }}>
                      {pct(row.metrics.recall)}
                    </TableCell>
                    <TableCell align="right" sx={{ fontWeight: row.highlight ? 600 : 400 }}>
                      {pct(row.metrics.f1)}
                    </TableCell>
                    <TableCell align="right">{pct(row.metrics.fpr)}</TableCell>
                    <TableCell align="right" sx={{ fontWeight: row.highlight ? 600 : 400 }}>
                      {fmtAuroc(row.metrics.auroc)}
                    </TableCell>
                    <TableCell>{row.note}</TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </TableContainer>

          <Alert severity="info">
            <Typography variant="subtitle2" sx={{ mb: 0.5 }}>
              Methodological Transparency &amp; Split Caveats
            </Typography>
            <Box component="ul" sx={{ m: 0, pl: 2.25 }}>
              {(evalReport?.notes && evalReport.notes.length > 0
                ? evalReport.notes
                : [
                    "Real Held-Out Benchmarks and 5-Scenario Controlled Ablations are strictly separated.",
                    "OpenStack abnormal (2017-05-14) predates normal1/2 (2017-05-16..17) and lacks CPU/RAM metrics.",
                    "Hadoop has 55 total applications (11 Normal, 44 Anomalous); Normal jobs are stratified across train/test with all anomalous jobs held out in test.",
                  ]
              ).map((note) => (
                <li key={note}>
                  <Typography variant="caption" component="span">
                    {note}
                  </Typography>
                </li>
              ))}
            </Box>
          </Alert>
        </Stack>
      </Paper>

      {/* Section C: System Health, Edge Footprint & Pipeline Trace */}
      <Paper sx={{ p: 2.5 }}>
        <Stack spacing={2}>
          <Stack
            direction={{ xs: "column", sm: "row" }}
            justifyContent="space-between"
            alignItems={{ xs: "flex-start", sm: "center" }}
            gap={1.5}
          >
            <Box>
              <Typography variant="h6">Section C — System Health, Edge Footprint & Pipeline Trace</Typography>
              <Typography variant="caption" color="text.secondary">
                Live runtime instrumentation targeting 1 CPU / 512 MB edge gateway container envelope
              </Typography>
            </Box>

            <Stack direction="row" spacing={1.5} alignItems="center">
              <Chip
                size="small"
                icon={<VerifiedUserIcon />}
                color={allShaOk ? "success" : "warning"}
                label={allShaOk ? "SHA-256 Weights Verified" : "Analytical Fallback Active"}
              />
              <FormControlLabel
                control={
                  <Switch
                    checked={airGap}
                    onChange={(e) => patchConfig.mutate({ air_gap_mode: e.target.checked })}
                    disabled={patchConfig.isPending}
                  />
                }
                label={<Typography variant="body2">Air-Gap Mode</Typography>}
              />
            </Stack>
          </Stack>

          <Grid container spacing={2}>
            <Grid size={{ xs: 12, sm: 4 }}>
              <Paper variant="outlined" sx={{ p: 1.75 }}>
                <Typography variant="caption" color="text.secondary">
                  Pipeline Latency (p50 / p95)
                </Typography>
                <Typography variant="h6" sx={{ mt: 0.5 }}>
                  {(telemetry?.p50_latency_ms ?? 0).toFixed(1)} ms / {(telemetry?.p95_latency_ms ?? 0).toFixed(1)} ms
                </Typography>
              </Paper>
            </Grid>

            <Grid size={{ xs: 12, sm: 4 }}>
              <Paper variant="outlined" sx={{ p: 1.75 }}>
                <Stack direction="row" justifyContent="space-between" alignItems="center">
                  <Typography variant="caption" color="text.secondary">
                    Process RAM vs. 512 MB Cap
                  </Typography>
                  <Typography variant="caption" fontWeight={600}>
                    {ramMb.toFixed(1)} MB
                  </Typography>
                </Stack>
                <LinearProgress
                  variant="determinate"
                  value={ramPct}
                  color={ramPct > 85 ? "error" : ramPct > 65 ? "warning" : "primary"}
                  sx={{ mt: 1.25, height: 8, borderRadius: 4 }}
                />
              </Paper>
            </Grid>

            <Grid size={{ xs: 12, sm: 4 }}>
              <Paper variant="outlined" sx={{ p: 1.75 }}>
                <Typography variant="caption" color="text.secondary">
                  Safety Guardrail Interventions
                </Typography>
                <Typography variant="h6" sx={{ mt: 0.5 }}>
                  {telemetry?.safety_clamps_total ?? 0} clamped · {telemetry?.safety_blocks_total ?? 0} blocked
                </Typography>
              </Paper>
            </Grid>
          </Grid>

          {latestTrace.length > 0 && (
            <Stack direction="row" spacing={1} flexWrap="wrap" useFlexGap alignItems="center">
              <Typography variant="caption" color="text.secondary" sx={{ mr: 0.5 }}>
                Latest Execution Trace:
              </Typography>
              {latestTrace.map((step) => (
                <Chip
                  key={step.agent_name}
                  size="small"
                  variant={step.status === "skipped" ? "outlined" : "filled"}
                  color={
                    step.status === "ok"
                      ? "success"
                      : step.status === "skipped"
                        ? "default"
                        : step.status === "fallback"
                          ? "warning"
                          : "error"
                  }
                  label={`${step.agent_name.split(":")[0]} · ${step.status === "skipped" ? "skipped" : `${step.latency_ms.toFixed(1)}ms`}`}
                  title={`${step.role ? `${step.role} — ` : ""}${step.summary}`}
                />
              ))}
            </Stack>
          )}
        </Stack>
      </Paper>

      {/* Section D: Multi-Agent Crew Roles, System Prompts, LLMs, Evidence & Validation */}
      <AgentCrewPanel latestTrace={latestTrace} />
    </Stack>
  );
}
