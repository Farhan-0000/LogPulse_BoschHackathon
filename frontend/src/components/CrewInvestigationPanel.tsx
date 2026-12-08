import { useEffect, useState } from "react";
import {
  Accordion,
  AccordionDetails,
  AccordionSummary,
  Alert,
  Box,
  Button,
  Chip,
  CircularProgress,
  Collapse,
  Divider,
  Paper,
  Stack,
  TextField,
  Tooltip,
  Typography,
} from "@mui/material";
import Grid from "@mui/material/Grid2";
import AutoAwesomeOutlinedIcon from "@mui/icons-material/AutoAwesomeOutlined";
import BoltOutlinedIcon from "@mui/icons-material/BoltOutlined";
import BuildCircleOutlinedIcon from "@mui/icons-material/BuildCircleOutlined";
import CheckCircleOutlineIcon from "@mui/icons-material/CheckCircleOutline";
import ExpandMoreIcon from "@mui/icons-material/ExpandMore";
import GppGoodOutlinedIcon from "@mui/icons-material/GppGoodOutlined";
import LightbulbOutlinedIcon from "@mui/icons-material/LightbulbOutlined";
import PsychologyOutlinedIcon from "@mui/icons-material/PsychologyOutlined";
import ReceiptLongOutlinedIcon from "@mui/icons-material/ReceiptLongOutlined";
import ReportProblemOutlinedIcon from "@mui/icons-material/ReportProblemOutlined";
import { useRunCrewInvestigation } from "../api/client";
import { MONO_FONT } from "../theme";
import type { AgentInvestigationStep, ToolCallRecord } from "../types/api";

const DEFAULT_QUESTION =
  "Investigate root cause, failure risk, and safest remediation for this window.";

const NON_LOG_PREFIXES = ["win:", "tpl:", "anom:", "edge:", "shap:", "rb:"];

function isLogEvidenceId(id: string): boolean {
  return !NON_LOG_PREFIXES.some((prefix) => id.startsWith(prefix));
}

function formatLatency(ms: number): string {
  return ms >= 1000 ? `${(ms / 1000).toFixed(1)}s` : `${Math.round(ms)}ms`;
}

interface CrewInvestigationPanelProps {
  caseId: string | null;
  windowIndex: number;
  onInspectLogs: (logIds: string[]) => void;
}

function ToolCallItem({ record }: { record: ToolCallRecord }) {
  const [open, setOpen] = useState(false);
  const isLlm = record.source === "llm_requested";

  return (
    <Box
      sx={{
        border: 1,
        borderColor: record.status === "ok" ? "divider" : "error.light",
        borderRadius: 1.5,
        p: 1,
        bgcolor: "background.default",
      }}
    >
      <Stack
        direction="row"
        alignItems="center"
        justifyContent="space-between"
        spacing={0.75}
        flexWrap="wrap"
        useFlexGap
      >
        <Stack direction="row" spacing={0.75} alignItems="center" flexWrap="wrap" useFlexGap>
          <Chip
            size="small"
            icon={<BuildCircleOutlinedIcon sx={{ fontSize: 13 }} />}
            label={record.tool_name}
            variant="outlined"
            sx={{ fontFamily: MONO_FONT, fontSize: "0.69rem", height: 22 }}
          />
          <Chip
            size="small"
            color={isLlm ? "secondary" : "default"}
            variant={isLlm ? "filled" : "outlined"}
            label={isLlm ? "LLM called" : "safety-net"}
            sx={{ height: 20, fontSize: "0.66rem" }}
          />
          <Chip
            size="small"
            color={record.status === "ok" ? "success" : "error"}
            variant="outlined"
            label={`${record.status} · ${formatLatency(record.latency_ms)}`}
            sx={{ height: 20, fontSize: "0.66rem" }}
          />
        </Stack>

        <Button
          size="small"
          variant="text"
          onClick={() => setOpen((v) => !v)}
          sx={{ minWidth: 0, py: 0, px: 0.75, fontSize: "0.7rem" }}
        >
          {open ? "Hide JSON" : "Inspect"}
        </Button>
      </Stack>

      <Typography variant="caption" color="text.secondary" sx={{ display: "block", mt: 0.5 }}>
        {record.result_summary}
      </Typography>

      <Collapse in={open} unmountOnExit>
        <Box
          component="pre"
          sx={{
            mt: 0.75,
            p: 1,
            borderRadius: 1,
            bgcolor: "action.hover",
            fontFamily: MONO_FONT,
            fontSize: "0.67rem",
            maxHeight: 180,
            overflow: "auto",
            whiteSpace: "pre-wrap",
            wordBreak: "break-word",
            m: 0,
          }}
        >
          {JSON.stringify(record.result_payload, null, 2)}
        </Box>
      </Collapse>
    </Box>
  );
}

function AgentStepAccordion({
  step,
  defaultExpanded,
  onInspectLogs,
}: {
  step: AgentInvestigationStep;
  defaultExpanded: boolean;
  onInspectLogs: (logIds: string[]) => void;
}) {
  const [showPrompt, setShowPrompt] = useState(false);

  const isGuardrail = step.execution_tier === "deterministic_guardrail";
  const isOllama = step.execution_tier === "local_ollama";

  const tierLabel = isGuardrail
    ? "Deterministic Guardrail"
    : isOllama
      ? "Local Ollama"
      : "Offline Fallback";

  const tierColor = isGuardrail ? "warning" : isOllama ? "success" : "info";
  const statusColor =
    step.status === "ok" ? "success" : step.status === "error" ? "error" : "warning";

  return (
    <Accordion
      defaultExpanded={defaultExpanded}
      variant="outlined"
      disableGutters
      sx={{ borderRadius: 2, "&:before": { display: "none" } }}
    >
      <AccordionSummary expandIcon={<ExpandMoreIcon />}>
        <Stack
          direction={{ xs: "column", md: "row" }}
          spacing={1}
          alignItems={{ xs: "flex-start", md: "center" }}
          justifyContent="space-between"
          sx={{ width: "100%", pr: 1 }}
        >
          <Stack direction="row" spacing={1} alignItems="center" flexWrap="wrap" useFlexGap>
            <Chip
              size="small"
              color={isGuardrail ? "warning" : "primary"}
              label={`#${step.step_order}`}
              sx={{ height: 22, fontWeight: 700 }}
            />
            <Typography variant="subtitle2" fontWeight={700}>
              {step.agent_name}
            </Typography>
            <Typography variant="caption" color="text.secondary">
              — {step.role}
            </Typography>
          </Stack>

          <Stack direction="row" spacing={0.75} alignItems="center" flexWrap="wrap" useFlexGap>
            <Chip
              size="small"
              variant="outlined"
              label={step.llm_model}
              sx={{ fontFamily: MONO_FONT, fontSize: "0.68rem", height: 22 }}
            />
            <Chip
              size="small"
              color={tierColor}
              variant="outlined"
              label={tierLabel}
              sx={{ height: 22, fontSize: "0.68rem" }}
            />
            <Chip
              size="small"
              color={statusColor}
              label={`${step.status} · ${formatLatency(step.latency_ms)}`}
              sx={{ height: 22, fontSize: "0.68rem" }}
            />
          </Stack>
        </Stack>
      </AccordionSummary>

      <AccordionDetails>
        <Stack spacing={1.75}>
          <Typography variant="body2" fontWeight={600}>
            {step.summary}
          </Typography>

          <Grid container spacing={2}>
            {/* Left Column: Observed Facts vs. Hypotheses, Limitations & Handoff */}
            <Grid size={{ xs: 12, lg: 6 }}>
              <Stack spacing={1.5}>
                <Box>
                  <Stack direction="row" spacing={0.75} alignItems="center" sx={{ mb: 0.5 }}>
                    <CheckCircleOutlineIcon color="success" sx={{ fontSize: 16 }} />
                    <Typography variant="caption" fontWeight={700} color="success.main">
                      OBSERVED FACTS (STRICTLY FROM VERIFIED TOOLS)
                    </Typography>
                  </Stack>
                  <Stack spacing={0.5} sx={{ pl: 0.5 }}>
                    {step.observed_facts.map((fact, idx) => (
                      <Typography key={idx} variant="body2" sx={{ fontSize: "0.82rem" }}>
                        ✓ {fact}
                      </Typography>
                    ))}
                  </Stack>
                </Box>

                {step.hypotheses.length > 0 && (
                  <Box
                    sx={{
                      p: 1.25,
                      borderRadius: 1.5,
                      border: 1,
                      borderColor: "warning.light",
                      bgcolor: "action.hover",
                    }}
                  >
                    <Stack direction="row" spacing={0.75} alignItems="center" sx={{ mb: 0.5 }}>
                      <LightbulbOutlinedIcon color="warning" sx={{ fontSize: 16 }} />
                      <Typography variant="caption" fontWeight={700} color="warning.dark">
                        HYPOTHESES — Inferred Reasoning (Not Causal Proof)
                      </Typography>
                    </Stack>
                    <Stack spacing={0.5}>
                      {step.hypotheses.map((hyp, idx) => (
                        <Typography key={idx} variant="body2" sx={{ fontSize: "0.82rem" }}>
                          • {hyp}
                        </Typography>
                      ))}
                    </Stack>
                  </Box>
                )}

                {step.limitations.length > 0 && (
                  <Box>
                    <Typography variant="caption" fontWeight={700} color="text.secondary">
                      DATA &amp; EXECUTION LIMITATIONS
                    </Typography>
                    <Stack spacing={0.25} sx={{ mt: 0.35 }}>
                      {step.limitations.map((lim, idx) => (
                        <Typography key={idx} variant="caption" color="text.secondary">
                          • {lim}
                        </Typography>
                      ))}
                    </Stack>
                  </Box>
                )}

                <Box
                  sx={{
                    p: 1,
                    borderRadius: 1.5,
                    bgcolor: "action.selected",
                    border: 1,
                    borderColor: "divider",
                  }}
                >
                  <Typography variant="caption" fontWeight={700} color="primary.main" display="block">
                    HANDOFF TO NEXT AGENT (Confidence: {Math.round(step.confidence * 100)}%)
                  </Typography>
                  <Typography variant="caption" color="text.secondary">
                    {step.handoff_note}
                  </Typography>
                </Box>
              </Stack>
            </Grid>

            {/* Right Column: Tool Calls, Verified Evidence Chips, Stripped Hallucinations, Validation & Prompt */}
            <Grid size={{ xs: 12, lg: 6 }}>
              <Stack spacing={1.5}>
                {step.tool_calls.length > 0 && (
                  <Box>
                    <Typography
                      variant="caption"
                      fontWeight={700}
                      color="text.secondary"
                      sx={{ display: "block", mb: 0.5 }}
                    >
                      TOOLS INVOKED ({step.tool_calls.length} / allowlisted: {step.tools_allowed.join(", ")})
                    </Typography>
                    <Stack spacing={0.75}>
                      {step.tool_calls.map((tc, idx) => (
                        <ToolCallItem key={`${tc.tool_name}-${idx}`} record={tc} />
                      ))}
                    </Stack>
                  </Box>
                )}

                <Box>
                  <Typography
                    variant="caption"
                    fontWeight={700}
                    color="text.secondary"
                    sx={{ display: "block", mb: 0.5 }}
                  >
                    VERIFIED EVIDENCE IDs ({step.verified_evidence_ids.length})
                  </Typography>
                  <Stack direction="row" spacing={0.5} flexWrap="wrap" useFlexGap>
                    {step.verified_evidence_ids.length === 0 ? (
                      <Typography variant="caption" color="text.secondary">
                        No explicit evidence IDs emitted.
                      </Typography>
                    ) : (
                      step.verified_evidence_ids.map((eid) => {
                        const clickableLog = isLogEvidenceId(eid);
                        return clickableLog ? (
                          <Tooltip key={eid} title="Click to inspect raw SQLite log row in Tab 2">
                            <Chip
                              size="small"
                              color="primary"
                              variant="outlined"
                              icon={<ReceiptLongOutlinedIcon sx={{ fontSize: 13 }} />}
                              label={eid}
                              onClick={() => onInspectLogs([eid])}
                              sx={{ fontFamily: MONO_FONT, fontSize: "0.68rem", height: 22 }}
                            />
                          </Tooltip>
                        ) : (
                          <Chip
                            key={eid}
                            size="small"
                            variant="outlined"
                            label={eid}
                            sx={{ fontFamily: MONO_FONT, fontSize: "0.68rem", height: 22 }}
                          />
                        );
                      })
                    )}
                  </Stack>
                </Box>

                {step.stripped_evidence_ids.length > 0 && (
                  <Alert
                    severity="warning"
                    icon={<ReportProblemOutlinedIcon fontSize="inherit" />}
                    sx={{ py: 0.5 }}
                  >
                    <Typography variant="caption" fontWeight={700} display="block">
                      Anti-Hallucination Audit Stripped {step.stripped_evidence_ids.length} Unverified ID(s):
                    </Typography>
                    <Stack direction="row" spacing={0.5} flexWrap="wrap" useFlexGap sx={{ mt: 0.5 }}>
                      {step.stripped_evidence_ids.map((badId) => (
                        <Chip
                          key={badId}
                          size="small"
                          color="error"
                          variant="outlined"
                          label={badId}
                          sx={{
                            fontFamily: MONO_FONT,
                            fontSize: "0.67rem",
                            height: 20,
                            textDecoration: "line-through",
                          }}
                        />
                      ))}
                    </Stack>
                  </Alert>
                )}

                {step.validation_notes.length > 0 && (
                  <Box>
                    <Typography variant="caption" fontWeight={700} color="success.main" display="block">
                      VALIDATION NOTES
                    </Typography>
                    {step.validation_notes.map((note, idx) => (
                      <Typography key={idx} variant="caption" color="text.secondary" display="block">
                        • {note}
                      </Typography>
                    ))}
                  </Box>
                )}

                <Box>
                  <Button
                    size="small"
                    variant="text"
                    onClick={() => setShowPrompt((v) => !v)}
                    sx={{ px: 0.5, fontSize: "0.73rem" }}
                  >
                    {showPrompt
                      ? "Hide Role Backstory & System Prompt"
                      : "View Role Backstory & System Prompt"}
                  </Button>
                  <Collapse in={showPrompt} unmountOnExit>
                    <Stack spacing={1} sx={{ mt: 0.75 }}>
                      <Box>
                        <Typography variant="caption" fontWeight={700} color="text.secondary">
                          BACKSTORY
                        </Typography>
                        <Typography variant="caption" color="text.secondary" display="block">
                          {step.backstory}
                        </Typography>
                      </Box>
                      <Box
                        component="pre"
                        sx={{
                          p: 1.25,
                          borderRadius: 1.5,
                          bgcolor: "action.hover",
                          border: 1,
                          borderColor: "divider",
                          fontFamily: MONO_FONT,
                          fontSize: "0.69rem",
                          whiteSpace: "pre-wrap",
                          wordBreak: "break-word",
                          m: 0,
                        }}
                      >
                        {step.system_prompt}
                      </Box>
                    </Stack>
                  </Collapse>
                </Box>
              </Stack>
            </Grid>
          </Grid>
        </Stack>
      </AccordionDetails>
    </Accordion>
  );
}

export function CrewInvestigationPanel({
  caseId,
  windowIndex,
  onInspectLogs,
}: CrewInvestigationPanelProps) {
  const [question, setQuestion] = useState(DEFAULT_QUESTION);
  const [activeRunKind, setActiveRunKind] = useState<"ollama" | "offline" | null>(null);
  const crewMutation = useRunCrewInvestigation();

  // Clear stale results when switching to a different case
  useEffect(() => {
    crewMutation.reset();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [caseId]);

  const result = crewMutation.data;
  const isStaleWindow = Boolean(
    result && (result.case_id !== caseId || result.window_index !== windowIndex)
  );

  const handleRun = (forceOffline: boolean) => {
    if (!caseId) return;
    setActiveRunKind(forceOffline ? "offline" : "ollama");
    crewMutation.mutate({
      caseId,
      windowIndex,
      question: question.trim() || DEFAULT_QUESTION,
      forceOffline,
    });
  };

  const modeChipProps = (() => {
    if (!result) return { color: "default" as const, label: "" };
    if (result.execution_mode === "local_ollama") {
      return { color: "success" as const, label: `Local Ollama (${result.llm_model})` };
    }
    if (result.execution_mode === "mixed_fallback") {
      return { color: "warning" as const, label: `Mixed Fallback (${result.llm_model})` };
    }
    return { color: "info" as const, label: "Offline Deterministic" };
  })();

  return (
    <Paper sx={{ p: 2.5 }}>
      <Stack spacing={2}>
        {/* Header & Action Controls */}
        <Stack
          direction={{ xs: "column", lg: "row" }}
          spacing={1.5}
          alignItems={{ xs: "flex-start", lg: "center" }}
          justifyContent="space-between"
        >
          <Stack direction="row" spacing={1.25} alignItems="center">
            <PsychologyOutlinedIcon color="primary" />
            <Box>
              <Typography variant="h6" sx={{ lineHeight: 1.25 }}>
                Live 5-Agent LLM Crew Investigation
              </Typography>
              <Typography variant="caption" color="text.secondary">
                Local Ollama qwen3.5:4b · Two-Step Tool Calling + Structured Synthesis · Air-Gap Safe
              </Typography>
            </Box>
          </Stack>

          <Stack direction="row" spacing={1} flexWrap="wrap" useFlexGap>
            <Button
              variant="contained"
              size="small"
              startIcon={
                crewMutation.isPending && activeRunKind === "ollama" ? (
                  <CircularProgress size={15} color="inherit" />
                ) : (
                  <AutoAwesomeOutlinedIcon />
                )
              }
              onClick={() => handleRun(false)}
              disabled={!caseId || crewMutation.isPending}
            >
              {crewMutation.isPending && activeRunKind === "ollama"
                ? "Running 5 specialist agents on qwen3.5:4b..."
                : "Run 5-Agent Crew (Ollama)"}
            </Button>

            <Button
              variant="outlined"
              size="small"
              startIcon={
                crewMutation.isPending && activeRunKind === "offline" ? (
                  <CircularProgress size={15} color="inherit" />
                ) : (
                  <BoltOutlinedIcon />
                )
              }
              onClick={() => handleRun(true)}
              disabled={!caseId || crewMutation.isPending}
            >
              Instant Offline Run
            </Button>
          </Stack>
        </Stack>

        {/* Compact Single-Line Question Bar */}
        <TextField
          size="small"
          fullWidth
          label="Investigation Prompt (sent to all 5 specialist agents)"
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          disabled={crewMutation.isPending}
        />

        {crewMutation.error && (
          <Alert severity="error">
            Crew investigation failed: {(crewMutation.error as Error).message}
          </Alert>
        )}

        {/* Results Section */}
        {result && (
          <>
            <Divider />

            {/* Top Audit Summary Bar */}
            <Stack direction="row" spacing={0.75} flexWrap="wrap" useFlexGap alignItems="center">
              <Chip
                size="small"
                color={modeChipProps.color}
                label={`${modeChipProps.label} · ${formatLatency(result.total_latency_ms)}`}
              />
              <Chip
                size="small"
                variant="outlined"
                color="secondary"
                label={
                  result.validation_summary.tools_filled_by_safety_net > 0
                    ? `LLM Tool Calls: ${result.validation_summary.tools_invoked_by_llm} · Safety-Net: ${result.validation_summary.tools_filled_by_safety_net}`
                    : `LLM Tool Calls: ${result.validation_summary.tools_invoked_by_llm}`
                }
              />
              <Chip
                size="small"
                variant="outlined"
                color="primary"
                label={`Verified Evidence: ${result.validation_summary.total_evidence_verified}`}
              />
              <Chip
                size="small"
                color={
                  result.validation_summary.hallucinated_evidence_stripped === 0
                    ? "success"
                    : "warning"
                }
                variant="outlined"
                label={`Hallucinations Stripped: ${result.validation_summary.hallucinated_evidence_stripped}`}
              />
              <Chip
                size="small"
                icon={<GppGoodOutlinedIcon sx={{ fontSize: 15 }} />}
                variant="outlined"
                label={`Safety Gate: ${result.validation_summary.safety_approved} approved · ${result.validation_summary.safety_clamped} clamped · ${result.validation_summary.safety_blocked} blocked`}
              />
              {isStaleWindow && (
                <Chip
                  size="small"
                  color="warning"
                  label={`Results from W${result.window_index} — click Run to refresh for W${windowIndex}`}
                />
              )}
            </Stack>

            {/* Executive Summary Alert */}
            <Alert severity="info" icon={<AutoAwesomeOutlinedIcon fontSize="inherit" />}>
              <Typography variant="subtitle2" sx={{ mb: 0.25 }}>
                Executive Summary (W{result.window_index} · {result.orchestrator})
              </Typography>
              <Typography variant="body2">{result.executive_summary}</Typography>
            </Alert>

            {/* 6-Agent Interactive Accordions */}
            <Stack spacing={1}>
              {result.agents.map((step, idx) => (
                <AgentStepAccordion
                  key={step.agent_id}
                  step={step}
                  defaultExpanded={idx === 2 || idx === 4 || idx === 5}
                  onInspectLogs={onInspectLogs}
                />
              ))}
            </Stack>
          </>
        )}
      </Stack>
    </Paper>
  );
}
