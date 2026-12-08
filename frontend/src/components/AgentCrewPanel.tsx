import {
  Accordion,
  AccordionDetails,
  AccordionSummary,
  Alert,
  Box,
  Chip,
  Divider,
  Paper,
  Skeleton,
  Stack,
  Table,
  TableBody,
  TableCell,
  TableContainer,
  TableHead,
  TableRow,
  Typography,
} from "@mui/material";
import Grid from "@mui/material/Grid2";
import ExpandMoreIcon from "@mui/icons-material/ExpandMore";
import BuildCircleOutlinedIcon from "@mui/icons-material/BuildCircleOutlined";
import FactCheckOutlinedIcon from "@mui/icons-material/FactCheckOutlined";
import GroupsOutlinedIcon from "@mui/icons-material/GroupsOutlined";
import MemoryOutlinedIcon from "@mui/icons-material/MemoryOutlined";
import SecurityOutlinedIcon from "@mui/icons-material/SecurityOutlined";
import { useAgentCrew } from "../api/client";
import { MONO_FONT } from "../theme";
import type { AgentTraceStep } from "../types/api";

interface AgentCrewPanelProps {
  latestTrace: AgentTraceStep[];
}

export function AgentCrewPanel({ latestTrace }: AgentCrewPanelProps) {
  const { data: crew, isLoading, error } = useAgentCrew();

  const traceByName = new Map(latestTrace.map((step) => [step.agent_name, step]));

  if (error) {
    return (
      <Alert severity="warning">
        Could not load Multi-Agent Crew specification: {(error as Error).message}
      </Alert>
    );
  }

  return (
    <Paper sx={{ p: 2.5 }}>
      <Stack spacing={2.5}>
        <Stack
          direction={{ xs: "column", md: "row" }}
          justifyContent="space-between"
          alignItems={{ xs: "flex-start", md: "center" }}
          gap={1.5}
        >
          <Stack direction="row" spacing={1.25} alignItems="center">
            <GroupsOutlinedIcon color="primary" />
            <Box>
              <Typography variant="h6">
                Section D — Multi-Agent Crew Architecture (Roles, System Prompts, LLMs, Evidence &amp; Validation)
              </Typography>
              <Typography variant="caption" color="text.secondary">
                {crew?.agent_style ||
                  "CrewAI-style Role / Goal / Backstory / System-Prompt specifications orchestrated via LangGraph StateGraph"}
              </Typography>
            </Box>
          </Stack>

          {crew && (
            <Stack direction="row" spacing={1} flexWrap="wrap" useFlexGap>
              <Chip
                size="small"
                color="primary"
                variant="outlined"
                icon={<MemoryOutlinedIcon sx={{ fontSize: 15 }} />}
                label={crew.orchestration_framework}
              />
              <Chip
                size="small"
                color={crew.llm_runtime.ollama_reachable && !crew.llm_runtime.air_gap_mode ? "success" : "info"}
                label={`LLM: ${String(crew.llm_runtime.active_advisor_tier || "Local Ollama -> Offline Fallback")}`}
              />
            </Stack>
          )}
        </Stack>

        {isLoading || !crew ? (
          <Skeleton variant="rounded" height={240} />
        ) : (
          <>
            {/* Routing & Hybrid LLM Strategy Banner */}
            <Alert severity="info" icon={<SecurityOutlinedIcon fontSize="inherit" />}>
              <Typography variant="subtitle2" sx={{ mb: 0.5 }}>
                Hybrid Edge-ML + Local LLM Strategy &amp; Conditional Routing
              </Typography>
              <Typography variant="caption" component="div" sx={{ mb: 0.5 }}>
                <strong>LLM Runtime:</strong> {String(crew.llm_runtime.strategy)} ·{" "}
                <strong>Configured Local Model:</strong> <code>{String(crew.llm_runtime.ollama_model)}</code> (
                {String(crew.llm_runtime.ollama_timeout_seconds)}s timeout) ·{" "}
                <strong>Cloud Dependency:</strong> {String(crew.llm_runtime.cloud_llm_dependency)}
              </Typography>
              <Typography variant="caption" component="div">
                <strong>Routing Policy:</strong> {crew.routing_policy}
              </Typography>
            </Alert>

            {/* 6-Agent CrewAI-Style Accordions */}
            <Stack spacing={1}>
              {crew.agents.map((agent, idx) => {
                const liveStep = traceByName.get(agent.agent_name);
                const isHybridLLM = agent.llm_config.execution_mode === "hybrid_ml_and_llm";
                const isGuardrail = agent.llm_config.execution_mode === "deterministic_guardrail";
                return (
                  <Accordion
                    key={agent.agent_id}
                    defaultExpanded={idx === 4 || idx === 5}
                    variant="outlined"
                    disableGutters
                    sx={{ borderRadius: 2, "&:before": { display: "none" } }}
                  >
                    <AccordionSummary expandIcon={<ExpandMoreIcon />}>
                      <Stack
                        direction={{ xs: "column", sm: "row" }}
                        spacing={1}
                        alignItems={{ xs: "flex-start", sm: "center" }}
                        justifyContent="space-between"
                        sx={{ width: "100%", pr: 1 }}
                      >
                        <Stack direction="row" spacing={1} alignItems="center" flexWrap="wrap" useFlexGap>
                          <Chip
                            size="small"
                            color={isGuardrail ? "warning" : isHybridLLM ? "secondary" : "primary"}
                            label={`#${agent.step_order}`}
                            sx={{ height: 22, fontWeight: 700 }}
                          />
                          <Typography variant="subtitle2" fontWeight={700}>
                            {agent.agent_name}
                          </Typography>
                          <Typography variant="caption" color="text.secondary">
                            — {agent.role}
                          </Typography>
                        </Stack>

                        <Stack direction="row" spacing={0.75} alignItems="center" flexWrap="wrap" useFlexGap>
                          <Chip
                            size="small"
                            variant="outlined"
                            color={isHybridLLM ? "secondary" : isGuardrail ? "warning" : "default"}
                            label={
                              isHybridLLM
                                ? `Hybrid: Tools + Local Ollama (${String(crew.llm_runtime.ollama_model)})`
                                : isGuardrail
                                  ? "Deterministic Safety Policy"
                                  : "Deterministic ML / Graph Tools"
                            }
                            sx={{ height: 22, fontSize: "0.7rem" }}
                          />
                          {liveStep && (
                            <Chip
                              size="small"
                              color={
                                liveStep.status === "ok"
                                  ? "success"
                                  : liveStep.status === "skipped"
                                    ? "default"
                                    : "warning"
                              }
                              label={
                                liveStep.status === "skipped"
                                  ? "Last Window: Skipped"
                                  : `Last Window: ${liveStep.latency_ms.toFixed(1)}ms`
                              }
                              sx={{ height: 22, fontSize: "0.7rem" }}
                            />
                          )}
                        </Stack>
                      </Stack>
                    </AccordionSummary>

                    <AccordionDetails>
                      <Grid container spacing={2}>
                        {/* Left Column: CrewAI Role, Goal, Backstory & System Prompt */}
                        <Grid size={{ xs: 12, lg: 6 }}>
                          <Stack spacing={1.5}>
                            <Box>
                              <Typography variant="caption" color="text.secondary" fontWeight={700}>
                                GOAL
                              </Typography>
                              <Typography variant="body2">{agent.goal}</Typography>
                            </Box>

                            <Box>
                              <Typography variant="caption" color="text.secondary" fontWeight={700}>
                                BACKSTORY (CREWAI PERSONA)
                              </Typography>
                              <Typography variant="body2" color="text.secondary">
                                {agent.backstory}
                              </Typography>
                            </Box>

                            <Box>
                              <Typography variant="caption" color="text.secondary" fontWeight={700}>
                                SYSTEM PROMPT CHARTER
                              </Typography>
                              <Box
                                component="pre"
                                sx={{
                                  mt: 0.5,
                                  p: 1.5,
                                  borderRadius: 1.5,
                                  bgcolor: "action.hover",
                                  border: 1,
                                  borderColor: "divider",
                                  fontFamily: MONO_FONT,
                                  fontSize: "0.72rem",
                                  whiteSpace: "pre-wrap",
                                  wordBreak: "break-word",
                                  m: 0,
                                }}
                              >
                                {agent.system_prompt}
                              </Box>
                            </Box>
                          </Stack>
                        </Grid>

                        {/* Right Column: LLM / Engine, Tools, Evidence & Validation */}
                        <Grid size={{ xs: 12, lg: 6 }}>
                          <Stack spacing={1.5}>
                            <Box>
                              <Typography variant="caption" color="text.secondary" fontWeight={700}>
                                LLM &amp; EXECUTION ENGINE
                              </Typography>
                              <Typography variant="body2" fontWeight={600}>
                                {agent.llm_config.llm_model}
                              </Typography>
                              <Typography variant="caption" color="text.secondary" display="block">
                                <strong>Why this engine:</strong> {agent.llm_config.why_this_engine}
                              </Typography>
                              <Typography variant="caption" color="text.secondary" display="block">
                                <strong>Air-Gap Fallback:</strong> {agent.llm_config.air_gap_fallback}
                              </Typography>
                            </Box>

                            <Box>
                              <Typography variant="caption" color="text.secondary" fontWeight={700}>
                                REGISTERED TOOLS ({agent.tools.length})
                              </Typography>
                              <Stack direction="row" spacing={0.75} flexWrap="wrap" useFlexGap sx={{ mt: 0.5 }}>
                                {agent.tools.map((t) => (
                                  <Chip
                                    key={t.name}
                                    size="small"
                                    variant="outlined"
                                    icon={<BuildCircleOutlinedIcon sx={{ fontSize: 13 }} />}
                                    color={t.deterministic ? "default" : "secondary"}
                                    label={t.name}
                                    title={`${t.description} (${t.deterministic ? "deterministic" : "LLM"})`}
                                    sx={{ fontFamily: MONO_FONT, fontSize: "0.68rem", height: 22 }}
                                  />
                                ))}
                              </Stack>
                            </Box>

                            {liveStep && (liveStep.evidence_produced?.length || 0) > 0 && (
                              <Box
                                sx={{
                                  p: 1.25,
                                  borderRadius: 1.5,
                                  bgcolor: "action.selected",
                                  border: 1,
                                  borderColor: "divider",
                                }}
                              >
                                <Typography variant="caption" fontWeight={700} color="primary.main">
                                  LIVE EVIDENCE FROM CURRENT PLAYBACK WINDOW
                                </Typography>
                                <Box component="ul" sx={{ m: 0, mt: 0.5, pl: 2.25 }}>
                                  {liveStep.evidence_produced?.map((ev) => (
                                    <li key={ev}>
                                      <Typography variant="caption" sx={{ fontFamily: MONO_FONT }}>
                                        {ev}
                                      </Typography>
                                    </li>
                                  ))}
                                </Box>
                              </Box>
                            )}

                            <Box>
                              <Typography variant="caption" color="text.secondary" fontWeight={700}>
                                EVIDENCE CONTRACT &amp; VALIDATION PROTOCOL
                              </Typography>
                              <Box component="ul" sx={{ m: 0, mt: 0.5, pl: 2.25 }}>
                                {agent.evidence_contract.map((item) => (
                                  <li key={item}>
                                    <Typography variant="caption" component="span">
                                      <strong>Evidence:</strong> {item}
                                    </Typography>
                                  </li>
                                ))}
                                {agent.validation_protocol.map((val) => (
                                  <li key={val}>
                                    <Typography variant="caption" component="span" color="success.main">
                                      <strong>Validation:</strong> {val}
                                    </Typography>
                                  </li>
                                ))}
                              </Box>
                            </Box>

                            <Typography variant="caption" color="text.secondary">
                              <strong>I/O Contracts:</strong> <code>{agent.input_contract}</code> →{" "}
                              <code>{agent.output_contract}</code> · <strong>Handoff:</strong>{" "}
                              {agent.delegation_targets.join(", ")}
                            </Typography>
                          </Stack>
                        </Grid>
                      </Grid>
                    </AccordionDetails>
                  </Accordion>
                );
              })}
            </Stack>

            <Divider />

            {/* 4-Layer Validation Methodology Table */}
            <Box>
              <Stack direction="row" spacing={1} alignItems="center" sx={{ mb: 1 }}>
                <FactCheckOutlinedIcon color="success" fontSize="small" />
                <Typography variant="subtitle1" fontWeight={700}>
                  How Validation Is Done — 4-Layer Offline &amp; Runtime Verification Architecture
                </Typography>
              </Stack>

              <TableContainer sx={{ border: 1, borderColor: "divider", borderRadius: 2 }}>
                <Table size="small" aria-label="4-layer validation architecture">
                  <TableHead>
                    <TableRow>
                      <TableCell>Validation Layer</TableCell>
                      <TableCell>Scope</TableCell>
                      <TableCell>Verification Method</TableCell>
                      <TableCell>Acceptance Gate</TableCell>
                      <TableCell>Evidence Artifact</TableCell>
                    </TableRow>
                  </TableHead>
                  <TableBody>
                    {crew.validation_layers.map((vl) => (
                      <TableRow key={vl.layer}>
                        <TableCell sx={{ fontWeight: 600, whiteSpace: "nowrap" }}>{vl.layer}</TableCell>
                        <TableCell>{vl.scope}</TableCell>
                        <TableCell>{vl.method}</TableCell>
                        <TableCell sx={{ fontWeight: 500 }}>{vl.acceptance_gate}</TableCell>
                        <TableCell sx={{ fontFamily: MONO_FONT, fontSize: "0.72rem" }}>
                          {vl.evidence_artifact}
                        </TableCell>
                      </TableRow>
                    ))}
                  </TableBody>
                </Table>
              </TableContainer>
            </Box>
          </>
        )}
      </Stack>
    </Paper>
  );
}
