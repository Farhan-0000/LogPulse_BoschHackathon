import React, { useState } from "react";
import {
  Alert,
  Button,
  Dialog,
  DialogActions,
  DialogContent,
  DialogTitle,
  Stack,
  TextField,
  Typography,
} from "@mui/material";
import UploadFileIcon from "@mui/icons-material/UploadFile";
import { useUploadCase } from "../api/client";
import { MONO_FONT } from "../theme";
import type { CaseSummary } from "../types/api";

const MAX_BYTES = 5 * 1024 * 1024;

interface UploadDialogProps {
  open: boolean;
  onClose: () => void;
  onUploaded: (created: CaseSummary) => void;
}

export function UploadDialog({ open, onClose, onUploaded }: UploadDialogProps) {
  const [title, setTitle] = useState("");
  const [filename, setFilename] = useState("custom_trace.log");
  const [rawText, setRawText] = useState("");
  const [localError, setLocalError] = useState<string | null>(null);
  const uploadMutation = useUploadCase();

  const handleFileChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    setLocalError(null);
    const file = e.target.files?.[0];
    if (!file) return;
    if (file.size > MAX_BYTES) {
      setLocalError("Selected file exceeds the 5 MB limit.");
      return;
    }
    const text = await file.text();
    setFilename(file.name);
    if (!title.trim()) {
      setTitle(file.name.replace(/\.[^.]+$/, ""));
    }
    setRawText(text);
  };

  const handleSubmit = () => {
    setLocalError(null);
    if (!rawText.trim()) {
      setLocalError("Please choose a log file or paste raw log lines first.");
      return;
    }
    if (new Blob([rawText]).size > MAX_BYTES) {
      setLocalError("Log payload exceeds 5 MB.");
      return;
    }
    uploadMutation.mutate(
      {
        title: title.trim() || filename,
        raw_text: rawText,
        filename,
      },
      {
        onSuccess: (created) => {
          setTitle("");
          setRawText("");
          setFilename("custom_trace.log");
          onUploaded(created);
          onClose();
        },
      }
    );
  };

  return (
    <Dialog open={open} onClose={onClose} maxWidth="md" fullWidth aria-labelledby="upload-dialog-title">
      <DialogTitle id="upload-dialog-title">Upload Custom Logs</DialogTitle>
      <DialogContent>
        <Stack spacing={2.5} sx={{ mt: 1 }}>
          <Typography variant="body2" color="text.secondary">
            Upload a <code>.log</code>, <code>.txt</code>, <code>.jsonl</code>, or <code>.csv</code> file
            (up to 5 MB) or paste raw lines below. Agent 1 mines Drain3 templates and builds a dense
            1-minute telemetry grid automatically without modifying bundled cases.
          </Typography>

          {(localError || uploadMutation.error) && (
            <Alert severity="error">
              {localError || (uploadMutation.error as Error).message}
            </Alert>
          )}

          <Stack direction={{ xs: "column", sm: "row" }} spacing={2} alignItems="center">
            <TextField
              label="Case Title"
              size="small"
              fullWidth
              value={title}
              onChange={(e) => setTitle(e.target.value)}
              placeholder="e.g., Prod Payment Outage Slice"
            />
            <Button
              component="label"
              variant="outlined"
              startIcon={<UploadFileIcon />}
              sx={{ whiteSpace: "nowrap", minWidth: 180 }}
            >
              Choose File
              <input
                type="file"
                hidden
                accept=".log,.txt,.jsonl,.csv"
                onChange={handleFileChange}
              />
            </Button>
          </Stack>

          <TextField
            label="Raw Log Lines"
            multiline
            minRows={8}
            maxRows={14}
            fullWidth
            value={rawText}
            onChange={(e) => setRawText(e.target.value)}
            placeholder="2026-12-07T12:00:05Z [ERROR] service=checkout-api latency_ms=820.0 connection pool exhausted HTTP_503"
            slotProps={{
              input: {
                sx: { fontFamily: MONO_FONT, fontSize: "0.82rem" },
              },
            }}
          />
        </Stack>
      </DialogContent>
      <DialogActions sx={{ px: 3, pb: 2.5 }}>
        <Button onClick={onClose} disabled={uploadMutation.isPending}>
          Cancel
        </Button>
        <Button
          variant="contained"
          onClick={handleSubmit}
          disabled={uploadMutation.isPending || !rawText.trim()}
        >
          {uploadMutation.isPending ? "Ingesting with Drain3..." : "Ingest & Analyze"}
        </Button>
      </DialogActions>
    </Dialog>
  );
}
