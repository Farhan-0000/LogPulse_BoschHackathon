import { Box, Button, Chip, Divider, Paper, Stack, Typography } from "@mui/material";
import CheckCircleOutlineIcon from "@mui/icons-material/CheckCircleOutline";
import GppBadIcon from "@mui/icons-material/GppBad";
import GppMaybeIcon from "@mui/icons-material/GppMaybe";
import ManageSearchIcon from "@mui/icons-material/ManageSearch";
import { MONO_FONT } from "../theme";
import type { RemediationAction, SafetyStatus } from "../types/api";

interface RemediationListProps {
  remediations: RemediationAction[];
  onInspectLogs: (logIds: string[]) => void;
}

function safetyChipProps(status: SafetyStatus) {
  if (status === "APPROVED") {
    return {
      color: "success" as const,
      label: "APPROVED",
      icon: <CheckCircleOutlineIcon />,
    };
  }
  if (status === "CLAMPED_HUMAN_APPROVAL") {
    return {
      color: "warning" as const,
      label: "CLAMPED · HUMAN APPROVAL",
      icon: <GppMaybeIcon />,
    };
  }
  return {
    color: "error" as const,
    label: "BLOCKED BY GUARDRAIL",
    icon: <GppBadIcon />,
  };
}

export function RemediationList({ remediations, onInspectLogs }: RemediationListProps) {
  return (
    <Paper sx={{ p: 2.5 }}>
      <Stack direction="row" justifyContent="space-between" alignItems="center" sx={{ mb: 1.5 }}>
        <Box>
          <Typography variant="h6">Recommended Actions & Safety Gate</Typography>
          <Typography variant="caption" color="text.secondary">
            Hybrid BM25 + TF-IDF runbooks vetted by the deterministic SafetyValidator
          </Typography>
        </Box>
        <Chip size="small" variant="outlined" label={`${remediations.length} action(s)`} />
      </Stack>

      {remediations.length === 0 ? (
        <Box sx={{ py: 3.5, px: 2, borderRadius: 2, bgcolor: "action.hover", textAlign: "center" }}>
          <Typography variant="body2" color="text.secondary">
            No remediation required — all services are operating within healthy baselines.
          </Typography>
        </Box>
      ) : (
        <Stack spacing={2}>
          {remediations.map((act) => {
            const chip = safetyChipProps(act.safety_status);
            return (
              <Paper
                key={act.action_id}
                variant="outlined"
                sx={{ p: 2, bgcolor: "background.default" }}
              >
                <Stack spacing={1.25}>
                  <Stack
                    direction="row"
                    justifyContent="space-between"
                    alignItems="flex-start"
                    flexWrap="wrap"
                    gap={1}
                  >
                    <Box>
                      <Typography variant="subtitle2">{act.title}</Typography>
                      <Typography variant="caption" color="text.secondary">
                        Target: <strong>{act.target_service}</strong>
                        {act.runbook_id ? ` · ${act.runbook_id}` : ""}
                      </Typography>
                    </Box>
                    <Chip size="small" color={chip.color} icon={chip.icon} label={chip.label} />
                  </Stack>

                  <Typography variant="body2" color="text.secondary">
                    {act.expected_impact || act.explanation}
                  </Typography>
                  {act.expected_impact && act.explanation && act.explanation !== act.expected_impact && (
                    <Typography variant="caption" color="text.secondary" sx={{ fontStyle: "italic" }}>
                      Rationale: {act.explanation}
                    </Typography>
                  )}

                  <Box
                    sx={{
                      px: 1.5,
                      py: 1,
                      borderRadius: 1.5,
                      bgcolor: "background.paper",
                      border: 1,
                      borderColor: "divider",
                      fontFamily: MONO_FONT,
                      fontSize: "0.78rem",
                      overflowX: "auto",
                    }}
                  >
                    {act.command_hint}
                  </Box>

                  <Stack direction="row" spacing={1} flexWrap="wrap" alignItems="center">
                    <Chip size="small" variant="outlined" label={`Confidence ${Math.round(act.confidence * 100)}%`} />
                    <Chip size="small" variant="outlined" label={`Recovery ~${act.estimated_recovery_min}m`} />
                    <Chip size="small" variant="outlined" label={act.action_type} />
                  </Stack>

                  {act.safety_reason && (
                    <Typography variant="caption" color="text.secondary">
                      Safety Gate: {act.safety_reason}
                    </Typography>
                  )}

                  {act.cited_log_ids.length > 0 && (
                    <>
                      <Divider />
                      <Stack direction="row" justifyContent="space-between" alignItems="center">
                        <Typography variant="caption" color="text.secondary">
                          {act.cited_log_ids.length} SQLite-verified log citation(s)
                        </Typography>
                        <Button
                          size="small"
                          startIcon={<ManageSearchIcon />}
                          onClick={() => onInspectLogs(act.cited_log_ids)}
                        >
                          Inspect Cited Logs
                        </Button>
                      </Stack>
                    </>
                  )}
                </Stack>
              </Paper>
            );
          })}
        </Stack>
      )}
    </Paper>
  );
}
