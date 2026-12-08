import { Box, Button, Chip, Paper, Stack, Typography } from "@mui/material";
import ManageSearchIcon from "@mui/icons-material/ManageSearch";
import TimelineIcon from "@mui/icons-material/Timeline";
import { MONO_FONT } from "../theme";
import type { SeverityLevel, TimelineEvent } from "../types/api";

interface IncidentTimelineProps {
  timeline: TimelineEvent[];
  rootCauseService?: string | null;
  onInspectLogs: (logIds: string[]) => void;
}

function severityColor(sev: SeverityLevel): "error" | "warning" | "info" | "default" {
  if (sev === "FATAL" || sev === "ERROR") return "error";
  if (sev === "WARN") return "warning";
  if (sev === "INFO") return "info";
  return "default";
}

function formatHms(iso: string): string {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) {
    const m = iso.match(/\d{2}:\d{2}:\d{2}/);
    return m ? m[0] : iso;
  }
  return d.toISOString().slice(11, 19);
}

export function IncidentTimeline({
  timeline,
  rootCauseService,
  onInspectLogs,
}: IncidentTimelineProps) {
  return (
    <Paper sx={{ p: 2.5 }}>
      <Stack direction="row" justifyContent="space-between" alignItems="center" sx={{ mb: 1.5 }}>
        <Stack direction="row" spacing={1} alignItems="center">
          <TimelineIcon fontSize="small" color="primary" />
          <Box>
            <Typography variant="h6">Correlated Cross-Service Event Timeline</Typography>
            <Typography variant="caption" color="text.secondary">
              Chronological Agent 3 anomaly onset and propagation sequence
            </Typography>
          </Box>
        </Stack>
        <Chip size="small" variant="outlined" label={`${timeline.length} event(s)`} />
      </Stack>

      {timeline.length === 0 ? (
        <Box sx={{ py: 3, px: 2, borderRadius: 2, bgcolor: "action.hover", textAlign: "center" }}>
          <Typography variant="body2" color="text.secondary">
            No anomalous cross-service events in this window.
          </Typography>
        </Box>
      ) : (
        <Stack spacing={1.25} sx={{ maxHeight: 340, overflowY: "auto", pr: 0.5 }}>
          {timeline.map((ev, idx) => {
            const isRoot = Boolean(rootCauseService && ev.service === rootCauseService);
            return (
              <Paper
                key={`${ev.window_index}-${ev.service}-${ev.event_type}-${idx}`}
                variant="outlined"
                sx={{
                  p: 1.5,
                  bgcolor: "background.default",
                  borderLeftWidth: isRoot ? 3.5 : 1,
                  borderLeftColor: isRoot ? "error.main" : "divider",
                }}
              >
                <Stack spacing={0.75}>
                  <Stack
                    direction="row"
                    justifyContent="space-between"
                    alignItems="center"
                    flexWrap="wrap"
                    gap={1}
                  >
                    <Stack direction="row" spacing={0.75} alignItems="center" flexWrap="wrap">
                      <Chip
                        size="small"
                        variant="outlined"
                        label={`W${String(ev.window_index).padStart(2, "0")}`}
                        sx={{ fontFamily: MONO_FONT, fontSize: "0.72rem", height: 22 }}
                      />
                      <Typography
                        variant="caption"
                        color="text.secondary"
                        sx={{ fontFamily: MONO_FONT }}
                      >
                        {formatHms(ev.timestamp)}
                      </Typography>
                      <Chip
                        size="small"
                        color={severityColor(ev.severity)}
                        label={ev.severity}
                        sx={{ height: 20, fontSize: "0.68rem" }}
                      />
                      <Typography
                        variant="subtitle2"
                        sx={{
                          fontSize: "0.82rem",
                          color: isRoot ? "error.main" : "text.primary",
                        }}
                      >
                        {ev.service}
                      </Typography>
                      <Chip
                        size="small"
                        variant="outlined"
                        label={ev.event_type.replace(/_/g, " ")}
                        sx={{ height: 20, fontSize: "0.68rem" }}
                      />
                    </Stack>

                    {ev.log_ids.length > 0 && (
                      <Button
                        size="small"
                        variant="text"
                        startIcon={<ManageSearchIcon fontSize="small" />}
                        onClick={() => onInspectLogs(ev.log_ids)}
                        sx={{ py: 0.25, px: 1, fontSize: "0.74rem" }}
                      >
                        Logs ({ev.log_ids.length})
                      </Button>
                    )}
                  </Stack>

                  <Typography variant="body2" color="text.secondary" sx={{ fontSize: "0.82rem" }}>
                    {ev.summary}
                  </Typography>
                </Stack>
              </Paper>
            );
          })}
        </Stack>
      )}
    </Paper>
  );
}
