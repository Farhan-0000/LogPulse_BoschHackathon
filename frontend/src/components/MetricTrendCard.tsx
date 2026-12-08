import { useEffect, useState } from "react";
import {
  Box,
  FormControl,
  InputLabel,
  MenuItem,
  Paper,
  Select,
  Skeleton,
  Stack,
  Typography,
  useTheme,
} from "@mui/material";
import {
  CartesianGrid,
  Line,
  LineChart,
  ReferenceArea,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { useTimeSeries } from "../api/client";

const METRIC_LABELS: Record<string, string> = {
  error_rate: "Error Rate",
  p95_latency_ms: "p95 Latency (ms)",
  cpu_mean_pct: "CPU Usage (%)",
  mem_mean_pct: "Memory Usage (%)",
  log_volume: "Log Volume (/min)",
  warn_rate: "Warning Rate",
  template_entropy: "Template Entropy",
  anomaly_score: "Anomaly Score",
};

interface MetricTrendCardProps {
  caseId: string | null;
  currentWindow: number;
  preferredService?: string | null;
}

export function MetricTrendCard({ caseId, currentWindow, preferredService }: MetricTrendCardProps) {
  const theme = useTheme();
  const [selectedService, setSelectedService] = useState<string>("");
  const [selectedMetric, setSelectedMetric] = useState<string>("");

  // Reset picks when switching cases
  useEffect(() => {
    setSelectedService("");
    setSelectedMetric("");
  }, [caseId]);

  // Sync default service to root cause when user hasn't explicitly picked one
  const effectiveService = selectedService || preferredService || undefined;
  const { data, isLoading } = useTimeSeries(
    caseId,
    effectiveService,
    selectedMetric || undefined,
    500
  );

  // If preferredService isn't in this case's services list yet, fall back to first available
  const activeService =
    selectedService ||
    (preferredService && data?.services.includes(preferredService) ? preferredService : data?.services[0]) ||
    "";

  const activeMetric = selectedMetric || data?.metric || "error_rate";

  const points = (data?.points ?? []).filter(
    (p) => !activeService || p.service === activeService
  );

  const silentWindows = points.filter((p) => p.heartbeat_missing).map((p) => p.window_index);

  return (
    <Paper sx={{ p: 2.5 }}>
      <Stack
        direction={{ xs: "column", sm: "row" }}
        justifyContent="space-between"
        alignItems={{ xs: "stretch", sm: "center" }}
        spacing={1.5}
        sx={{ mb: 2 }}
      >
        <Box>
          <Typography variant="h6">Service Metric Trend</Typography>
          <Typography variant="caption" color="text.secondary">
            Observed telemetry vs. past-only rolling baseline median (red dots = anomalies, shaded = heartbeat silence)
          </Typography>
        </Box>

        <Stack direction="row" spacing={1.25}>
          <FormControl size="small" sx={{ minWidth: 150 }}>
            <InputLabel id="ts-service-label">Service</InputLabel>
            <Select
              labelId="ts-service-label"
              label="Service"
              value={activeService}
              onChange={(e) => setSelectedService(e.target.value)}
            >
              {(data?.services ?? []).map((svc) => (
                <MenuItem key={svc} value={svc}>
                  {svc}
                </MenuItem>
              ))}
            </Select>
          </FormControl>

          <FormControl size="small" sx={{ minWidth: 150 }}>
            <InputLabel id="ts-metric-label">Metric</InputLabel>
            <Select
              labelId="ts-metric-label"
              label="Metric"
              value={activeMetric}
              onChange={(e) => setSelectedMetric(e.target.value)}
            >
              {(data?.available_metrics ?? []).map((m) => (
                <MenuItem key={m} value={m}>
                  {METRIC_LABELS[m] || m}
                </MenuItem>
              ))}
            </Select>
          </FormControl>
        </Stack>
      </Stack>

      {isLoading && points.length === 0 ? (
        <Skeleton variant="rounded" height={240} />
      ) : points.length === 0 ? (
        <Box sx={{ py: 5, textAlign: "center" }}>
          <Typography variant="body2" color="text.secondary">
            No time-series observations available for this selection.
          </Typography>
        </Box>
      ) : (
        <Box sx={{ width: "100%", height: 240 }}>
          <ResponsiveContainer>
            <LineChart data={points} margin={{ top: 8, right: 16, left: 0, bottom: 4 }}>
              <CartesianGrid strokeDasharray="3 3" stroke={theme.palette.divider} />
              <XAxis
                dataKey="window_index"
                tickFormatter={(w) => `W${w}`}
                tick={{ fontSize: 11, fill: theme.palette.text.secondary }}
              />
              <YAxis tick={{ fontSize: 11, fill: theme.palette.text.secondary }} width={46} />
              <Tooltip
                contentStyle={{
                  backgroundColor: theme.palette.background.paper,
                  borderColor: theme.palette.divider,
                  borderRadius: 8,
                  fontSize: 12,
                }}
                labelFormatter={(w) => `Window W${w}`}
              />
              {silentWindows.map((sw) => (
                <ReferenceArea
                  key={`silent-${sw}`}
                  x1={Math.max(0, sw - 0.4)}
                  x2={sw + 0.4}
                  fill={theme.palette.error.main}
                  fillOpacity={0.14}
                />
              ))}
              <ReferenceLine
                x={currentWindow}
                stroke={theme.palette.primary.main}
                strokeDasharray="4 4"
                strokeWidth={1.5}
              />
              <Line
                type="monotone"
                dataKey="baseline"
                name="Rolling Baseline"
                stroke={theme.palette.text.disabled}
                strokeDasharray="5 5"
                strokeWidth={1.6}
                dot={false}
                connectNulls
              />
              <Line
                type="monotone"
                dataKey="observed"
                name={METRIC_LABELS[activeMetric] || activeMetric}
                stroke={theme.palette.primary.main}
                strokeWidth={2.2}
                connectNulls={false}
                dot={(dotProps) => {
                  const { cx, cy, payload } = dotProps;
                  if (cx == null || cy == null || !payload?.is_anomalous) return <g key={`dot-${cx}-${cy}`} />;
                  return (
                    <circle
                      key={`anom-${payload.window_index}`}
                      cx={cx}
                      cy={cy}
                      r={4.2}
                      fill={theme.palette.error.main}
                      stroke={theme.palette.background.paper}
                      strokeWidth={1.5}
                    />
                  );
                }}
              />
            </LineChart>
          </ResponsiveContainer>
        </Box>
      )}
    </Paper>
  );
}
