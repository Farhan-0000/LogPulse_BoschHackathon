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
  leadTime?: number | null;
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
    if (item.status === "missing_artifacts") {
      rows.push({
        id: `${key}-missing`,
        dataset: label,
        stage: "Un-ingested (raw dataset absent locally)",
        metrics: { precision: 0, recall: 0, f1: 0, fpr: 0, tp: 0, fp: 0, fn: 0, tn: 0 },
        highlight: false,
        leadTime: null,
        note: "Place raw dataset in data/raw_slices/ and run backend.ingest.cli --all",
      });
      continue;
    }

    // Window-based holdouts (AIOpsArena single/complex, BGL)
    if (item.baseline_3sigma_window) {
      rows.push({
        id: `${key}-base`,
        dataset: label,
        stage: "Static 3σ Baseline",
        metrics: item.baseline_3sigma_window,
        highlight: false,
        leadTime: item.lead_time_min?.baseline_3sigma ?? null,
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
        leadTime: item.lead_time_min?.logpulse_anomaly ?? null,
        note: rcaText,
      });
    }
    if (item.logistic_regression_h15m) {
      rows.push({
        id: `${key}-logreg`,
        dataset: label,
        stage: "LogisticRegression Baseline (H=15m)",
        metrics: item.logistic_regression_h15m,
        highlight: false,
        leadTime: null,
        note: "Linear baseline on strict pre-fault horizon",
      });
    }
    if (item.logpulse_predictor_lgbm_h15m && !item.logpulse_ch3_markov_entity) {
      rows.push({
        id: `${key}-lgbm`,
        dataset: label,
        stage: "LogPulse Real LightGBM (H=15m)",
        metrics: item.logpulse_predictor_lgbm_h15m,
        highlight: true,
        leadTime: item.lead_time_min?.logpulse_predictor_h15m ?? null,
        note: "Calibrated multi-domain LightGBM (strict pre-fault)",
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
        leadTime: null,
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
        leadTime: null,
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
  const calSummary = evalReport?.ablation_summary.calibration_summary;
  const groupAblation = evalReport?.ablation_summary.feature_group_ablation ?? [];
  const shaMap = evalReport?.ablation_summary.sha256_verification ?? {};
  const allShaOk =
    health?.sha256_verified ??
    (Object.keys(shaMap).length > 0 && Object.values(shaMap).every(Boolean));

  const chartData = ablationMethods.map((m) => ({
    name: m.method.includes("Static")
      ? "Static 3σ"
      : m.method.includes("IsolationForest")
        ? "Uncorrelated IF"
        : m.method.includes("LogisticRegression")
          ? "LogReg"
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
                        <TableCell align="right">TTF MAE</TableCell>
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
                            <TableCell align="right">
                              {m.ttf_mae_min !== null && m.ttf_mae_min !== undefined
                                ? `${m.ttf_mae_min.toFixed(2)}m`
                                : "—"}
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
                  <TableCell align="right">Lead-Time</TableCell>
                  <TableCell>RCA / Detection Highlight</TableCell>
                </TableRow>
              </TableHead>
              <TableBody>
                {realRows.map((row) => {
                  const isMissing = row.stage.startsWith("Un-ingested");
                  return (
                    <TableRow
                      key={row.id}
                      sx={{
                        bgcolor: row.highlight ? "action.selected" : undefined,
                        opacity: isMissing ? 0.65 : 1,
                      }}
                    >
                      <TableCell sx={{ fontWeight: row.highlight ? 600 : 400 }}>{row.dataset}</TableCell>
                      <TableCell sx={{ fontWeight: row.highlight ? 600 : 400 }}>{row.stage}</TableCell>
                      <TableCell align="right">{isMissing ? "—" : pct(row.metrics.precision)}</TableCell>
                      <TableCell align="right" sx={{ fontWeight: row.highlight ? 600 : 400 }}>
                        {isMissing ? "—" : pct(row.metrics.recall)}
                      </TableCell>
                      <TableCell align="right" sx={{ fontWeight: row.highlight ? 600 : 400 }}>
                        {isMissing ? "—" : pct(row.metrics.f1)}
                      </TableCell>
                      <TableCell align="right">{isMissing ? "—" : pct(row.metrics.fpr)}</TableCell>
                      <TableCell align="right" sx={{ fontWeight: row.highlight ? 600 : 400 }}>
                        {isMissing ? "—" : fmtAuroc(row.metrics.auroc)}
                      </TableCell>
                      <TableCell align="right">
                        {row.leadTime !== null && row.leadTime !== undefined ? `${row.leadTime.toFixed(1)}m` : "—"}
                      </TableCell>
                      <TableCell>{row.note}</TableCell>
                    </TableRow>
                  );
                })}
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

      {/* Section C: Calibration Summary & Feature-Group Ablation */}
      {(calSummary || groupAblation.length > 0) && (
        <Paper sx={{ p: 2.5 }}>
          <Stack spacing={2}>
            <Box>
              <Typography variant="h6">
                Section C — Predictor Calibration &amp; Feature-Group Ablation
              </Typography>
              <Typography variant="caption" color="text.secondary">
                Out-of-fold chronological Platt/Isotonic calibration, precision/FAP-targeted thresholds, and modular feature-group contributions
              </Typography>
            </Box>

            {calSummary && (
              <Grid container spacing={2}>
                {[
                  { title: "Real Multi-Domain Predictor (H=5/15/30m)", item: calSummary.real_predictor },
                  { title: "Unified Runtime Predictor (H=5/15/30m)", item: calSummary.unified_predictor },
                ].map(
                  ({ title, item }) =>
                    item && (
                      <Grid key={title} size={{ xs: 12, md: 6 }}>
                        <Paper variant="outlined" sx={{ p: 1.75 }}>
                          <Typography variant="subtitle2">{title}</Typography>
                          <Stack direction="row" spacing={1} flexWrap="wrap" useFlexGap sx={{ mt: 1 }}>
                            <Chip size="small" label={`Method: ${item.method ?? "—"}`} />
                            {item.oof_auroc !== undefined && (
                              <Chip size="small" color="primary" variant="outlined" label={`OOF AUROC: ${item.oof_auroc.toFixed(3)}`} />
                            )}
                            <Chip
                              size="small"
                              variant="outlined"
                              label={`Brier: ${item.brier_before?.toFixed(4) ?? "—"} → ${item.brier_after?.toFixed(4) ?? "—"}`}
                            />
                            <Chip
                              size="small"
                              variant="outlined"
                              label={`ECE: ${item.ece_before?.toFixed(4) ?? "—"} → ${item.ece_after?.toFixed(4) ?? "—"}`}
                            />
                            <Chip
                              size="small"
                              color="warning"
                              variant="outlined"
                              label={`Med ≥ ${pct(item.medium_threshold)} · High ≥ ${pct(item.high_threshold)}`}
                            />
                          </Stack>
                        </Paper>
                      </Grid>
                    )
                )}
              </Grid>
            )}

            {groupAblation.length > 0 && (
              <TableContainer sx={{ border: 1, borderColor: "divider", borderRadius: 2 }}>
                <Table size="small" aria-label="Feature group ablation">
                  <TableHead>
                    <TableRow>
                      <TableCell>Feature Configuration</TableCell>
                      <TableCell align="right">Features</TableCell>
                      <TableCell align="right">Precision</TableCell>
                      <TableCell align="right">Recall</TableCell>
                      <TableCell align="right">F1</TableCell>
                      <TableCell align="right">FPR</TableCell>
                      <TableCell align="right">AUROC</TableCell>
                      <TableCell align="right">PR-AUC</TableCell>
                    </TableRow>
                  </TableHead>
                  <TableBody>
                    {groupAblation.map((g) => (
                      <TableRow
                        key={g.config}
                        sx={{ bgcolor: g.config.startsWith("all_groups") ? "action.selected" : undefined }}
                      >
                        <TableCell sx={{ fontWeight: g.config.startsWith("all_groups") ? 600 : 400 }}>
                          {g.config}
                        </TableCell>
                        <TableCell align="right">{g.feature_count}</TableCell>
                        <TableCell align="right">{pct(g.precision)}</TableCell>
                        <TableCell align="right">{pct(g.recall)}</TableCell>
                        <TableCell align="right">{pct(g.f1)}</TableCell>
                        <TableCell align="right">{pct(g.fpr)}</TableCell>
                        <TableCell align="right">{fmtAuroc(g.auroc)}</TableCell>
                        <TableCell align="right">{fmtAuroc(g.pr_auc)}</TableCell>
                      </TableRow>
                    ))}
                  </TableBody>
                </Table>
              </TableContainer>
            )}
          </Stack>
        </Paper>
      )}

      {/* Section D: System Health, Edge Footprint & Pipeline Trace */}
      <Paper sx={{ p: 2.5 }}>
        <Stack spacing={2}>
          <Stack
            direction={{ xs: "column", sm: "row" }}
            justifyContent="space-between"
            alignItems={{ xs: "flex-start", sm: "center" }}
            gap={1.5}
          >
            <Box>
              <Typography variant="h6">Section D — System Health, Edge Footprint & Pipeline Trace</Typography>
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
                  title={step.summary}
                />
              ))}
            </Stack>
          )}
        </Stack>
      </Paper>
    </Stack>
  );
}
