import { Box, Chip, Paper, Skeleton, Stack, Typography, useTheme } from "@mui/material";
import {
  CartesianGrid,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { useRiskTimeline } from "../api/client";

interface RiskTimelineCardProps {
  caseId: string | null;
  currentWindow: number;
}

export function RiskTimelineCard({ caseId, currentWindow }: RiskTimelineCardProps) {
  const theme = useTheme();
  const { data, isLoading } = useRiskTimeline(caseId, undefined, 500);

  const points = (data?.points ?? []).map((p) => ({
    ...p,
    riskPct: Number((p.failure_probability * 100).toFixed(1)),
  }));

  const hiPct = Number(((data?.high_threshold ?? 0.7) * 100).toFixed(1));
  const medPct = Number(((data?.medium_threshold ?? 0.4) * 100).toFixed(1));
  const faultW = data?.fault_window_index;
  const alertW = data?.first_alert_window;
  const leadMin = data?.lead_time_minutes;

  const badgeLabel =
    leadMin !== null && leadMin !== undefined
      ? `Alert fired ${leadMin.toFixed(0)} min before fault`
      : alertW !== null && alertW !== undefined
        ? `Alert fired at W${alertW}`
        : "No pre-fault alert";

  const badgeColor =
    leadMin !== null && leadMin !== undefined
      ? "success"
      : alertW !== null && alertW !== undefined
        ? "warning"
        : "default";

  return (
    <Paper sx={{ p: 2.5 }}>
      <Stack
        direction={{ xs: "column", sm: "row" }}
        justifyContent="space-between"
        alignItems={{ xs: "flex-start", sm: "center" }}
        spacing={1}
        sx={{ mb: 1.5 }}
      >
        <Box>
          <Typography variant="h6">Calibrated Risk Over Time</Typography>
          <Typography variant="caption" color="text.secondary">
            Causal 15m failure probability with k-of-n state-machine alerts (dashed = High/Medium thresholds)
          </Typography>
        </Box>
        <Chip size="small" color={badgeColor} label={badgeLabel} />
      </Stack>

      {isLoading && points.length === 0 ? (
        <Skeleton variant="rounded" height={200} />
      ) : points.length === 0 ? (
        <Box sx={{ py: 4, textAlign: "center" }}>
          <Typography variant="body2" color="text.secondary">
            No risk trajectory points available for this case.
          </Typography>
        </Box>
      ) : (
        <Box sx={{ width: "100%", height: 205 }}>
          <ResponsiveContainer>
            <LineChart data={points} margin={{ top: 10, right: 18, left: 0, bottom: 4 }}>
              <CartesianGrid strokeDasharray="3 3" stroke={theme.palette.divider} />
              <XAxis
                dataKey="window_index"
                tickFormatter={(w) => `W${w}`}
                tick={{ fontSize: 11, fill: theme.palette.text.secondary }}
              />
              <YAxis
                domain={[0, 100]}
                unit="%"
                tick={{ fontSize: 11, fill: theme.palette.text.secondary }}
                width={44}
              />
              <Tooltip
                contentStyle={{
                  backgroundColor: theme.palette.background.paper,
                  borderColor: theme.palette.divider,
                  borderRadius: 8,
                  fontSize: 12,
                }}
                labelFormatter={(w) => `Window W${w}`}
                formatter={(val: number, _name: string, props: { payload?: { service?: string; alert_fired?: boolean } }) => [
                  `${val.toFixed(1)}% (${props.payload?.service ?? ""}${props.payload?.alert_fired ? " · ALERT" : ""})`,
                  "Failure Risk",
                ]}
              />
              <ReferenceLine
                y={hiPct}
                stroke={theme.palette.error.main}
                strokeDasharray="4 4"
                strokeOpacity={0.65}
              />
              <ReferenceLine
                y={medPct}
                stroke={theme.palette.warning.main}
                strokeDasharray="4 4"
                strokeOpacity={0.65}
              />
              {alertW !== null && alertW !== undefined && (
                <ReferenceLine
                  x={alertW}
                  stroke={theme.palette.warning.main}
                  strokeWidth={2}
                  label={{
                    value: `Alert W${alertW}`,
                    position: "top",
                    fill: theme.palette.warning.main,
                    fontSize: 10,
                  }}
                />
              )}
              {faultW !== null && faultW !== undefined && (
                <ReferenceLine
                  x={faultW}
                  stroke={theme.palette.error.main}
                  strokeWidth={2}
                  label={{
                    value: `Fault W${faultW}`,
                    position: "top",
                    fill: theme.palette.error.main,
                    fontSize: 10,
                  }}
                />
              )}
              <ReferenceLine
                x={currentWindow}
                stroke={theme.palette.primary.main}
                strokeDasharray="3 3"
                strokeWidth={1.5}
              />
              <Line
                type="monotone"
                dataKey="riskPct"
                name="Failure Risk (%)"
                stroke={theme.palette.primary.main}
                strokeWidth={2.2}
                dot={(dotProps) => {
                  const { cx, cy, payload } = dotProps;
                  if (cx == null || cy == null || !payload?.alert_fired) return <g key={`r-${cx}-${cy}`} />;
                  return (
                    <circle
                      key={`alert-${payload.window_index}`}
                      cx={cx}
                      cy={cy}
                      r={3.5}
                      fill={theme.palette.warning.main}
                      stroke={theme.palette.background.paper}
                      strokeWidth={1.2}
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
