import { useEffect, useState } from "react";
import {
  Alert,
  Box,
  Button,
  Chip,
  CircularProgress,
  Divider,
  Paper,
  Stack,
  TextField,
  Typography,
} from "@mui/material";
import BuildCircleOutlinedIcon from "@mui/icons-material/BuildCircleOutlined";
import SendIcon from "@mui/icons-material/Send";
import SmartToyOutlinedIcon from "@mui/icons-material/SmartToyOutlined";
import { useAdvisorQuery } from "../api/client";
import { MONO_FONT } from "../theme";
import type { AdvisorQueryResponse } from "../types/api";

const STARTER_PROMPTS = [
  "What's wrong with these logs?",
  "Explain the root cause & cascade",
  "Which fix is safest and why?",
];

interface AdvisorChatProps {
  caseId: string | null;
  windowIndex: number;
  onSelectCitedLogIds: (ids: string[]) => void;
}

export function AdvisorChat({ caseId, windowIndex, onSelectCitedLogIds }: AdvisorChatProps) {
  const [question, setQuestion] = useState("");
  const [history, setHistory] = useState<AdvisorQueryResponse[]>([]);
  const advisorMutation = useAdvisorQuery();

  useEffect(() => {
    setHistory([]);
  }, [caseId]);

  const ask = (qText: string) => {
    const clean = qText.trim();
    if (!caseId || !clean || advisorMutation.isPending) return;
    setQuestion("");
    advisorMutation.mutate(
      { caseId, question: clean, windowIndex },
      {
        onSuccess: (res) => {
          setHistory((prev) => [...prev, res]);
        },
      }
    );
  };

  return (
    <Paper sx={{ p: 2.5, display: "flex", flexDirection: "column", height: "100%", minHeight: 540 }}>
      <Stack direction="row" justifyContent="space-between" alignItems="center" sx={{ mb: 1.5 }}>
        <Stack direction="row" spacing={1} alignItems="center">
          <SmartToyOutlinedIcon color="primary" />
          <Box>
            <Typography variant="h6">Agent 5: Local Ollama AI Advisor</Typography>
            <Typography variant="caption" color="text.secondary">
              Role: Principal Incident Remediation &amp; NL SRE Advisor · Grounded in SQLite, RCA, TreeSHAP &amp; Runbooks (W{windowIndex})
            </Typography>
          </Box>
        </Stack>
      </Stack>

      <Stack direction="row" spacing={1} flexWrap="wrap" useFlexGap sx={{ mb: 2 }}>
        {STARTER_PROMPTS.map((prompt) => (
          <Chip
            key={prompt}
            size="small"
            variant="outlined"
            color="primary"
            label={prompt}
            onClick={() => ask(prompt)}
            disabled={!caseId || advisorMutation.isPending}
          />
        ))}
      </Stack>

      <Divider sx={{ mb: 2 }} />

      <Box sx={{ flexGrow: 1, overflowY: "auto", pr: 0.5, mb: 2 }}>
        {history.length === 0 && !advisorMutation.isPending ? (
          <Box sx={{ py: 6, px: 2, textAlign: "center", bgcolor: "action.hover", borderRadius: 2 }}>
            <Typography variant="body2" color="text.secondary">
              Ask a question or click one of the starter prompts above to query logs, causal RCA,
              TreeSHAP drivers, and safety-checked playbooks.
            </Typography>
          </Box>
        ) : (
          <Stack spacing={2}>
            {history.map((item, idx) => (
              <Paper key={`msg-${idx}`} variant="outlined" sx={{ p: 2, bgcolor: "background.default" }}>
                <Stack spacing={1.25}>
                  <Stack direction="row" justifyContent="space-between" alignItems="center" gap={1}>
                    <Typography variant="subtitle2" color="primary.main">
                      Q: {item.question}
                    </Typography>
                    <Chip
                      size="small"
                      color={item.source_tier === "local_ollama" ? "success" : "default"}
                      label={
                        item.source_tier === "local_ollama"
                          ? `${item.llm_model || "Ollama"} · ${item.latency_ms.toFixed(0)}ms`
                          : `Offline Fallback · ${item.latency_ms.toFixed(0)}ms`
                      }
                    />
                  </Stack>

                  {item.validation_summary && (
                    <Typography variant="caption" color="success.main" sx={{ fontSize: "0.7rem" }}>
                      ✓ Validation ({item.system_prompt_id || "advisor_agent_v2"}): {item.validation_summary}
                    </Typography>
                  )}

                  <Stack direction="row" spacing={0.75} flexWrap="wrap" useFlexGap>
                    {item.tools_used.map((tool) => (
                      <Chip
                        key={tool}
                        size="small"
                        variant="outlined"
                        icon={<BuildCircleOutlinedIcon sx={{ fontSize: 14 }} />}
                        label={tool}
                        sx={{ height: 22, fontSize: "0.7rem" }}
                      />
                    ))}
                  </Stack>

                  <Box sx={{ "& p": { m: 0 } }}>
                    {item.answer.split("\n").map((line, lIdx) => (
                      <Typography
                        key={lIdx}
                        variant="body2"
                        sx={{
                          mb: 0.5,
                          whiteSpace: "pre-wrap",
                        }}
                      >
                        {line.replace(/\*\*/g, "")}
                      </Typography>
                    ))}
                  </Box>

                  {item.cited_log_ids.length > 0 && (
                    <Stack direction="row" spacing={0.75} flexWrap="wrap" useFlexGap alignItems="center">
                      <Typography variant="caption" color="text.secondary">
                        Citations:
                      </Typography>
                      {item.cited_log_ids.slice(0, 4).map((lid) => (
                        <Chip
                          key={lid}
                          size="small"
                          color="info"
                          variant="outlined"
                          label={lid.length > 26 ? `${lid.slice(0, 24)}…` : lid}
                          onClick={() => onSelectCitedLogIds([lid])}
                          sx={{ fontFamily: MONO_FONT, fontSize: "0.68rem", height: 22 }}
                        />
                      ))}
                    </Stack>
                  )}
                </Stack>
              </Paper>
            ))}

            {advisorMutation.isPending && (
              <Stack direction="row" spacing={1.25} alignItems="center" sx={{ p: 1.5 }}>
                <CircularProgress size={18} />
                <Typography variant="body2" color="text.secondary">
                  Running read-only tools and synthesizing grounded answer...
                </Typography>
              </Stack>
            )}
          </Stack>
        )}

        {advisorMutation.error && (
          <Alert severity="error" sx={{ mt: 1.5 }}>
            {(advisorMutation.error as Error).message}
          </Alert>
        )}
      </Box>

      <Stack
        component="form"
        direction="row"
        spacing={1.25}
        onSubmit={(e) => {
          e.preventDefault();
          ask(question);
        }}
      >
        <TextField
          size="small"
          fullWidth
          placeholder="Ask about logs, root cause, TreeSHAP, or safe fixes..."
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          disabled={!caseId || advisorMutation.isPending}
          aria-label="Ask AI Advisor"
        />
        <Button
          type="submit"
          variant="contained"
          endIcon={<SendIcon />}
          disabled={!caseId || !question.trim() || advisorMutation.isPending}
        >
          Ask
        </Button>
      </Stack>
    </Paper>
  );
}
