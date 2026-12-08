import React from "react";
import {
  AppBar,
  Box,
  Button,
  Chip,
  Container,
  IconButton,
  Stack,
  Tab,
  Tabs,
  Toolbar,
  Tooltip,
  Typography,
  type PaletteMode,
} from "@mui/material";
import CloudOffIcon from "@mui/icons-material/CloudOff";
import DarkModeIcon from "@mui/icons-material/DarkMode";
import LightModeIcon from "@mui/icons-material/LightMode";
import MonitorHeartIcon from "@mui/icons-material/MonitorHeart";
import SmartToyIcon from "@mui/icons-material/SmartToy";
import UploadFileIcon from "@mui/icons-material/UploadFile";
import type { HealthResponse } from "../types/api";

interface AppShellProps {
  activeTab: number;
  onTabChange: (tab: number) => void;
  mode: PaletteMode;
  onToggleMode: () => void;
  onOpenUpload: () => void;
  health?: HealthResponse;
  children: React.ReactNode;
}

export function AppShell({
  activeTab,
  onTabChange,
  mode,
  onToggleMode,
  onOpenUpload,
  health,
  children,
}: AppShellProps) {
  const isAirGap = health?.air_gap_mode ?? false;
  const ollamaUp = health?.ollama_reachable ?? false;

  return (
    <Box sx={{ minHeight: "100vh", display: "flex", flexDirection: "column", bgcolor: "background.default" }}>
      <AppBar
        position="sticky"
        color="inherit"
        elevation={0}
        sx={{
          borderBottom: 1,
          borderColor: "divider",
          bgcolor: "background.paper",
        }}
      >
        <Container maxWidth="xl">
          <Toolbar disableGutters sx={{ gap: 2, minHeight: { xs: 56, sm: 64 } }}>
            <Stack direction="row" alignItems="center" spacing={1.25} sx={{ mr: 1 }}>
              <MonitorHeartIcon color="primary" fontSize="medium" />
              <Box>
                <Typography variant="h6" sx={{ lineHeight: 1.15 }}>
                  LogPulse
                </Typography>
                <Typography variant="caption" color="text.secondary" sx={{ display: { xs: "none", md: "block" } }}>
                  Predictive Incident Intelligence
                </Typography>
              </Box>
            </Stack>

            <Tabs
              value={activeTab}
              onChange={(_, val: number) => onTabChange(val)}
              aria-label="LogPulse navigation tabs"
              sx={{ flexGrow: 1, ml: { xs: 0, md: 2 } }}
            >
              <Tab label="1. Incident Demo" id="tab-demo" aria-controls="panel-demo" />
              <Tab label="2. Logs & AI Advisor" id="tab-logs" aria-controls="panel-logs" />
              <Tab label="3. Benchmarks" id="tab-benchmarks" aria-controls="panel-benchmarks" />
            </Tabs>

            <Stack direction="row" alignItems="center" spacing={1.25}>
              <Tooltip
                title={
                  isAirGap
                    ? "Air-Gap Mode active — 100% offline deterministic advisor"
                    : ollamaUp
                      ? `Local Ollama connected (${health?.ollama_model})`
                      : "Local Ollama offline — deterministic offline advisor active"
                }
              >
                <Chip
                  size="small"
                  icon={isAirGap ? <CloudOffIcon /> : <SmartToyIcon />}
                  label={isAirGap ? "Air-Gap Mode" : ollamaUp ? "Ollama Live" : "Offline Advisor"}
                  color={isAirGap ? "warning" : ollamaUp ? "success" : "default"}
                  variant={isAirGap || ollamaUp ? "filled" : "outlined"}
                  sx={{ display: { xs: "none", sm: "inline-flex" } }}
                />
              </Tooltip>

              <Button
                variant="outlined"
                size="small"
                startIcon={<UploadFileIcon />}
                onClick={onOpenUpload}
                aria-label="Upload custom logs"
              >
                Upload Logs
              </Button>

              <Tooltip title={mode === "light" ? "Switch to dark mode" : "Switch to light mode"}>
                <IconButton onClick={onToggleMode} size="small" aria-label="Toggle light and dark theme">
                  {mode === "light" ? <DarkModeIcon fontSize="small" /> : <LightModeIcon fontSize="small" />}
                </IconButton>
              </Tooltip>
            </Stack>
          </Toolbar>
        </Container>
      </AppBar>

      <Container maxWidth="xl" sx={{ py: 3, flexGrow: 1 }}>
        {children}
      </Container>
    </Box>
  );
}
