import { useEffect, useState } from "react";
import {
  Alert,
  Box,
  Button,
  Chip,
  FormControl,
  FormControlLabel,
  InputLabel,
  MenuItem,
  Paper,
  Select,
  Skeleton,
  Stack,
  Switch,
  Table,
  TableBody,
  TableCell,
  TableContainer,
  TableHead,
  TablePagination,
  TableRow,
  TextField,
  Typography,
} from "@mui/material";
import Grid from "@mui/material/Grid2";
import ClearIcon from "@mui/icons-material/Clear";
import { useLogSearch } from "../api/client";
import { AdvisorChat } from "../components/AdvisorChat";
import { MONO_FONT } from "../theme";
import type { CaseSummary, SeverityLevel } from "../types/api";

interface LogsAdvisorPageProps {
  caseId: string | null;
  selectedCase?: CaseSummary;
  windowIndex: number;
  citedLogIds: string[];
  onClearCitedLogIds: () => void;
  onSetCitedLogIds: (ids: string[]) => void;
}

function severityColor(sev: SeverityLevel) {
  if (sev === "FATAL" || sev === "ERROR") return "error" as const;
  if (sev === "WARN") return "warning" as const;
  if (sev === "DEBUG") return "default" as const;
  return "info" as const;
}

export function LogsAdvisorPage({
  caseId,
  selectedCase,
  windowIndex,
  citedLogIds,
  onClearCitedLogIds,
  onSetCitedLogIds,
}: LogsAdvisorPageProps) {
  const [searchText, setSearchText] = useState("");
  const [serviceFilter, setServiceFilter] = useState("");
  const [severityFilter, setSeverityFilter] = useState("");
  const [templateFilter, setTemplateFilter] = useState("");
  const [currentWindowOnly, setCurrentWindowOnly] = useState(false);
  const [page, setPage] = useState(0);
  const [rowsPerPage, setRowsPerPage] = useState(15);

  useEffect(() => {
    setPage(0);
    setServiceFilter("");
    setSeverityFilter("");
    setTemplateFilter("");
    setSearchText("");
  }, [caseId]);

  useEffect(() => {
    setPage(0);
  }, [citedLogIds, serviceFilter, severityFilter, templateFilter, searchText, currentWindowOnly]);

  const { data, isLoading, error } = useLogSearch(caseId, {
    window: currentWindowOnly ? windowIndex : null,
    service: serviceFilter || undefined,
    severity: severityFilter || undefined,
    templateId: templateFilter || undefined,
    q: searchText || undefined,
    logIds: citedLogIds.length > 0 ? citedLogIds : undefined,
    limit: 200,
  });

  const items = data?.items ?? [];
  const pagedItems = items.slice(page * rowsPerPage, page * rowsPerPage + rowsPerPage);
  const citedSet = new Set(citedLogIds);

  return (
    <Grid container spacing={2.5} role="tabpanel" id="panel-logs" aria-labelledby="tab-logs">
      {/* Left 7 cols: Log Explorer */}
      <Grid size={{ xs: 12, lg: 7 }}>
        <Paper sx={{ p: 2.5 }}>
          <Stack spacing={2}>
            <Stack
              direction={{ xs: "column", sm: "row" }}
              justifyContent="space-between"
              alignItems={{ xs: "flex-start", sm: "center" }}
              gap={1}
            >
              <Box>
                <Typography variant="h6">Log Explorer (SQLite WAL + Drain3)</Typography>
                <Typography variant="caption" color="text.secondary">
                  {selectedCase?.title || caseId || "Select a case"} · Showing {items.length} of{" "}
                  {data?.total ?? 0} matching events
                </Typography>
              </Box>
              <FormControlLabel
                control={
                  <Switch
                    size="small"
                    checked={currentWindowOnly}
                    onChange={(e) => setCurrentWindowOnly(e.target.checked)}
                    disabled={citedLogIds.length > 0}
                  />
                }
                label={<Typography variant="caption">Window W{windowIndex} only</Typography>}
              />
            </Stack>

            {citedLogIds.length > 0 && (
              <Alert
                severity="info"
                action={
                  <Button
                    color="inherit"
                    size="small"
                    startIcon={<ClearIcon />}
                    onClick={onClearCitedLogIds}
                  >
                    Clear Citation Filter
                  </Button>
                }
              >
                Viewing <strong>{citedLogIds.length}</strong> exact SQLite-verified cited log(s).
              </Alert>
            )}

            <Stack direction={{ xs: "column", sm: "row" }} spacing={1.5}>
              <TextField
                size="small"
                label="Search logs"
                placeholder="timeout, deadlock, SQLSTATE, HTTP_503..."
                value={searchText}
                onChange={(e) => setSearchText(e.target.value)}
                disabled={citedLogIds.length > 0}
                fullWidth
              />

              <FormControl size="small" sx={{ minWidth: 155 }}>
                <InputLabel id="log-svc-label">Service</InputLabel>
                <Select
                  labelId="log-svc-label"
                  label="Service"
                  value={serviceFilter}
                  onChange={(e) => setServiceFilter(e.target.value)}
                  disabled={citedLogIds.length > 0}
                >
                  <MenuItem value="">All Services</MenuItem>
                  {(selectedCase?.services ?? []).map((svc) => (
                    <MenuItem key={svc} value={svc}>
                      {svc}
                    </MenuItem>
                  ))}
                </Select>
              </FormControl>

              <FormControl size="small" sx={{ minWidth: 125 }}>
                <InputLabel id="log-sev-label">Severity</InputLabel>
                <Select
                  labelId="log-sev-label"
                  label="Severity"
                  value={severityFilter}
                  onChange={(e) => setSeverityFilter(e.target.value)}
                  disabled={citedLogIds.length > 0}
                >
                  <MenuItem value="">All</MenuItem>
                  <MenuItem value="FATAL">FATAL</MenuItem>
                  <MenuItem value="ERROR">ERROR</MenuItem>
                  <MenuItem value="WARN">WARN</MenuItem>
                  <MenuItem value="INFO">INFO</MenuItem>
                  <MenuItem value="DEBUG">DEBUG</MenuItem>
                </Select>
              </FormControl>
            </Stack>

            {/* Drain3 Top Template Chips */}
            {(data?.top_templates ?? []).length > 0 && citedLogIds.length === 0 && (
              <Stack direction="row" spacing={0.75} flexWrap="wrap" useFlexGap alignItems="center">
                <Typography variant="caption" color="text.secondary">
                  Drain3 Templates:
                </Typography>
                {data!.top_templates.slice(0, 6).map((tpl) => {
                  const selected = templateFilter === tpl.template_id;
                  return (
                    <Chip
                      key={tpl.template_id}
                      size="small"
                      color={selected ? "primary" : "default"}
                      variant={selected ? "filled" : "outlined"}
                      label={`${tpl.template_id} (${tpl.count})`}
                      title={tpl.template_text}
                      onClick={() => setTemplateFilter(selected ? "" : tpl.template_id)}
                      sx={{ fontFamily: MONO_FONT, fontSize: "0.72rem" }}
                    />
                  );
                })}
                {templateFilter && (
                  <Chip
                    size="small"
                    label="Clear template"
                    onDelete={() => setTemplateFilter("")}
                  />
                )}
              </Stack>
            )}

            {error && <Alert severity="error">{(error as Error).message}</Alert>}

            {isLoading && items.length === 0 ? (
              <Skeleton variant="rounded" height={340} />
            ) : (
              <>
                <TableContainer sx={{ maxHeight: 460, border: 1, borderColor: "divider", borderRadius: 2 }}>
                  <Table size="small" stickyHeader aria-label="Normalized logs table">
                    <TableHead>
                      <TableRow>
                        <TableCell sx={{ width: 92 }}>Time</TableCell>
                        <TableCell sx={{ width: 130 }}>Service</TableCell>
                        <TableCell sx={{ width: 82 }}>Level</TableCell>
                        <TableCell sx={{ width: 78 }}>Template</TableCell>
                        <TableCell>Message</TableCell>
                      </TableRow>
                    </TableHead>
                    <TableBody>
                      {pagedItems.length === 0 ? (
                        <TableRow>
                          <TableCell colSpan={5} align="center" sx={{ py: 4 }}>
                            <Typography variant="body2" color="text.secondary">
                              No logs matched the active filter.
                            </Typography>
                          </TableCell>
                        </TableRow>
                      ) : (
                        pagedItems.map((row) => {
                          const isCited = citedSet.has(row.log_id);
                          const isErr = row.severity === "ERROR" || row.severity === "FATAL";
                          return (
                            <TableRow
                              key={row.log_id}
                              hover
                              sx={{
                                bgcolor: isCited
                                  ? "action.selected"
                                  : isErr
                                    ? (theme) =>
                                        theme.palette.mode === "light"
                                          ? "rgba(198, 40, 40, 0.05)"
                                          : "rgba(239, 83, 80, 0.08)"
                                    : undefined,
                              }}
                            >
                              <TableCell sx={{ fontFamily: MONO_FONT, fontSize: "0.74rem", whiteSpace: "nowrap" }}>
                                {new Date(row.timestamp).toISOString().slice(11, 19)}
                              </TableCell>
                              <TableCell sx={{ fontSize: "0.78rem", fontWeight: 500 }}>
                                {row.service}
                              </TableCell>
                              <TableCell>
                                <Chip
                                  size="small"
                                  color={severityColor(row.severity)}
                                  label={row.severity}
                                  sx={{ height: 20, fontSize: "0.68rem" }}
                                />
                              </TableCell>
                              <TableCell sx={{ fontFamily: MONO_FONT, fontSize: "0.74rem" }}>
                                {row.template_id}
                              </TableCell>
                              <TableCell>
                                <Typography
                                  variant="body2"
                                  sx={{
                                    fontFamily: MONO_FONT,
                                    fontSize: "0.76rem",
                                    wordBreak: "break-word",
                                  }}
                                >
                                  {row.raw_message}
                                </Typography>
                                <Typography variant="caption" color="text.secondary">
                                  id: {row.log_id}
                                  {row.latency_ms !== null ? ` · ${row.latency_ms.toFixed(1)}ms` : ""}
                                </Typography>
                              </TableCell>
                            </TableRow>
                          );
                        })
                      )}
                    </TableBody>
                  </Table>
                </TableContainer>

                <TablePagination
                  component="div"
                  count={items.length}
                  page={page}
                  onPageChange={(_, p) => setPage(p)}
                  rowsPerPage={rowsPerPage}
                  onRowsPerPageChange={(e) => {
                    setRowsPerPage(parseInt(e.target.value, 10));
                    setPage(0);
                  }}
                  rowsPerPageOptions={[10, 15, 25, 50]}
                />
              </>
            )}
          </Stack>
        </Paper>
      </Grid>

      {/* Right 5 cols: Local Ollama AI Advisor */}
      <Grid size={{ xs: 12, lg: 5 }}>
        <AdvisorChat
          caseId={caseId}
          windowIndex={windowIndex}
          onSelectCitedLogIds={onSetCitedLogIds}
        />
      </Grid>
    </Grid>
  );
}
