import {
  Box,
  Button,
  Chip,
  Paper,
  Stack,
  Table,
  TableBody,
  TableCell,
  TableContainer,
  TableHead,
  TableRow,
  Typography,
  useTheme,
} from "@mui/material";
import type { CorrelationResult, RcaCandidate, SeverityLevel } from "../types/api";

interface CorrelationInsightsProps {
  correlation?: CorrelationResult;
  onInspectLogs?: (logIds: string[]) => void;
}

const num = (v: number) => v.toFixed(2);

function severityColor(s: SeverityLevel): "error" | "warning" | "default" {
  if (s === "FATAL" || s === "ERROR") return "error";
  if (s === "WARN") return "warning";
  return "default";
}

function CandidateTable({ candidates }: { candidates: RcaCandidate[] }) {
  const winner = candidates[0];
  return (
    <Box>
      <TableContainer>
        <Table size="small" aria-label="Root-cause candidates and score contributions">
          <TableHead>
            <TableRow>
              <TableCell>Service</TableCell>
              <TableCell align="right" title="Failed earlier than the others">
                Onset
              </TableCell>
              <TableCell align="right" title="Downstream services that failed after it">
                Spread
              </TableCell>
              <TableCell align="right" title="Tier 0 or 1 service">
                Tier
              </TableCell>
              <TableCell align="right" title="Peak anomaly score">
                Severity
              </TableCell>
              <TableCell align="right" title="Lost when an upstream dependency failed first">
                Victim penalty
              </TableCell>
              <TableCell align="right">Total</TableCell>
            </TableRow>
          </TableHead>
          <TableBody>
            {candidates.map((c, i) => (
              <TableRow key={c.service} selected={i === 0}>
                <TableCell sx={{ fontWeight: i === 0 ? 700 : 400 }}>
                  {c.service}
                  {i === 0 && (
                    <Chip size="small" color="error" label="root cause" sx={{ ml: 1, height: 18, fontSize: "0.64rem" }} />
                  )}
                </TableCell>
                <TableCell align="right">{num(c.onset_bonus)}</TableCell>
                <TableCell align="right">{num(c.propagation_bonus)}</TableCell>
                <TableCell align="right">{num(c.tier_bonus)}</TableCell>
                <TableCell align="right">{num(c.severity_bonus)}</TableCell>
                <TableCell align="right" sx={{ color: c.upstream_penalty > 0 ? "error.main" : undefined }}>
                  {c.upstream_penalty > 0 ? `\u2212${num(c.upstream_penalty)}` : num(0)}
                </TableCell>
                <TableCell align="right" sx={{ fontWeight: 700 }}>
                  {num(c.total)}
                </TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      </TableContainer>
      {winner && winner.reasons.length > 0 && (
        <Typography variant="body2" color="text.secondary" sx={{ mt: 1.5 }}>
          Why {winner.service}: {winner.reasons.join("; ")}.
        </Typography>
      )}
    </Box>
  );
}

export function CorrelationInsights({ correlation, onInspectLogs }: CorrelationInsightsProps) {
  const theme = useTheme();
  const candidates = correlation?.rca_candidates ?? [];
  const timeline = [...(correlation?.timeline ?? [])].sort(
    (a, b) => a.window_index - b.window_index,
  );

  return (
    <Paper sx={{ p: 2.5 }}>
      <Typography variant="h6">Why this root cause</Typography>
      <Typography variant="caption" color="text.secondary" sx={{ display: "block", mb: 1.5 }}>
        Rule-based score per candidate. The confidence shown elsewhere is a heuristic, not a probability.
      </Typography>

      {candidates.length > 0 ? (
        <CandidateTable candidates={candidates} />
      ) : (
        <Typography variant="body2" color="text.secondary">
          No incident in this window. Correlation runs only when the anomaly agent flags a service.
        </Typography>
      )}

      <Typography variant="h6" sx={{ mt: 3 }}>
        Incident timeline
      </Typography>
      <Typography variant="caption" color="text.secondary" sx={{ display: "block", mb: 1.5 }}>
        Order in which services were flagged, up to this window.
      </Typography>

      {timeline.length === 0 ? (
        <Typography variant="body2" color="text.secondary">
          No flagged events in the last 15 windows.
        </Typography>
      ) : (
        <Box
          component="ol"
          sx={{
            listStyle: "none",
            m: 0,
            p: 0,
            maxHeight: 280,
            overflowY: "auto",
            borderLeft: `2px solid ${theme.palette.divider}`,
          }}
        >
          {timeline.map((ev, idx) => (
            <Box
              component="li"
              key={`${ev.window_index}-${ev.service}-${ev.event_type}-${idx}`}
              sx={{ pl: 2, py: 0.75, position: "relative" }}
            >
              <Box
                aria-hidden
                sx={{
                  position: "absolute",
                  left: -6,
                  top: 14,
                  width: 10,
                  height: 10,
                  borderRadius: "50%",
                  bgcolor:
                    severityColor(ev.severity) === "error"
                      ? "error.main"
                      : severityColor(ev.severity) === "warning"
                        ? "warning.main"
                        : "text.disabled",
                }}
              />
              <Stack direction="row" spacing={1} alignItems="center" flexWrap="wrap" useFlexGap>
                <Typography variant="body2" sx={{ fontWeight: 700, minWidth: 40 }}>
                  W{ev.window_index}
                </Typography>
                <Chip size="small" label={ev.severity} color={severityColor(ev.severity)} sx={{ height: 20, fontSize: "0.66rem" }} />
                <Typography variant="body2" sx={{ fontWeight: 600 }}>
                  {ev.service}
                </Typography>
                {ev.log_ids.length > 0 && onInspectLogs && (
                  <Button size="small" onClick={() => onInspectLogs(ev.log_ids)} sx={{ minWidth: 0, py: 0 }}>
                    {ev.log_ids.length} log{ev.log_ids.length > 1 ? "s" : ""}
                  </Button>
                )}
              </Stack>
              <Typography variant="caption" color="text.secondary" sx={{ display: "block" }}>
                {ev.summary}
              </Typography>
            </Box>
          ))}
        </Box>
      )}
    </Paper>
  );
}
