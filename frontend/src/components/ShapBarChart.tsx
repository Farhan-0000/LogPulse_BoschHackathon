import { Box, Chip, Paper, Stack, Typography, useTheme } from "@mui/material";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { FailurePrediction } from "../types/api";

interface ShapBarChartProps {
  prediction?: FailurePrediction | null;
}

export function ShapBarChart({ prediction }: ShapBarChartProps) {
  const theme = useTheme();
  const drivers = prediction?.shap_drivers ?? [];
  const groups = (prediction?.shap_groups ?? []).slice(0, 4);

  const chartData = drivers.map((d) => ({
    name: d.display_name,
    impact: Number(d.shap_impact.toFixed(3)),
    value: d.value,
    group: d.group,
  }));

  return (
    <Paper sx={{ p: 2.5 }}>
      <Stack direction="row" justifyContent="space-between" alignItems="center" sx={{ mb: 1.5 }}>
        <Box>
          <Typography variant="h6">Why This Prediction? (Exact TreeSHAP)</Typography>
          <Typography variant="caption" color="text.secondary">
            {prediction?.explanation || "Select an elevated window to inspect exact feature attributions."}
          </Typography>
        </Box>
        {prediction?.model_variant && (
          <Chip size="small" variant="outlined" label={prediction.model_variant} />
        )}
      </Stack>

      {groups.length > 0 && (
        <Stack direction="row" spacing={0.75} flexWrap="wrap" useFlexGap sx={{ mb: 1.5 }}>
          {groups.map((g) => (
            <Chip
              key={g.group}
              size="small"
              variant="outlined"
              color={g.total_shap_impact >= 0 ? "error" : "success"}
              label={`${g.group}: ${g.total_shap_impact >= 0 ? "+" : ""}${g.total_shap_impact.toFixed(2)}`}
              title={`Features: ${g.top_features.join(", ")}`}
              sx={{ height: 22, fontSize: 11 }}
            />
          ))}
        </Stack>
      )}

      {chartData.length === 0 ? (
        <Box
          sx={{
            py: 4,
            px: 2,
            borderRadius: 2,
            bgcolor: "action.hover",
            textAlign: "center",
          }}
        >
          <Typography variant="body2" color="text.secondary">
            Nominal fast-path active — LightGBM TreeSHAP runs automatically when anomalies or early warnings emerge.
          </Typography>
        </Box>
      ) : (
        <Box sx={{ width: "100%", height: 220 }}>
          <ResponsiveContainer>
            <BarChart
              data={chartData}
              layout="vertical"
              margin={{ top: 6, right: 20, left: 10, bottom: 6 }}
            >
              <CartesianGrid strokeDasharray="3 3" stroke={theme.palette.divider} />
              <XAxis
                type="number"
                tick={{ fontSize: 11, fill: theme.palette.text.secondary }}
              />
              <YAxis
                type="category"
                dataKey="name"
                width={148}
                tick={{ fontSize: 11, fill: theme.palette.text.primary }}
              />
              <ReferenceLine x={0} stroke={theme.palette.text.disabled} />
              <Tooltip
                contentStyle={{
                  backgroundColor: theme.palette.background.paper,
                  borderColor: theme.palette.divider,
                  borderRadius: 8,
                  fontSize: 12,
                }}
                formatter={(val: number, _name: string, props: { payload?: { value: number | null } }) => {
                  const obs = props.payload?.value;
                  const obsTxt = obs !== null && obs !== undefined ? ` (observed: ${obs})` : "";
                  return [`${val >= 0 ? "+" : ""}${val.toFixed(3)} log-odds${obsTxt}`, "SHAP Impact"];
                }}
              />
              <Bar dataKey="impact" radius={[4, 4, 4, 4]} maxBarSize={22}>
                {chartData.map((entry, idx) => (
                  <Cell
                    key={`shap-${idx}`}
                    fill={entry.impact >= 0 ? theme.palette.error.main : theme.palette.success.main}
                  />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </Box>
      )}
    </Paper>
  );
}
