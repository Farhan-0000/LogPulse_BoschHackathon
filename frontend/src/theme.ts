import { createTheme, type PaletteMode } from "@mui/material/styles";

export function buildLogPulseTheme(mode: PaletteMode) {
  const isLight = mode === "light";

  return createTheme({
    palette: {
      mode,
      primary: {
        main: isLight ? "#1565c0" : "#64b5f6",
      },
      secondary: {
        main: isLight ? "#5e35b1" : "#b39ddb",
      },
      error: {
        main: isLight ? "#c62828" : "#ef5350",
      },
      warning: {
        main: isLight ? "#ed6c02" : "#ffa726",
      },
      info: {
        main: isLight ? "#0288d1" : "#29b6f6",
      },
      success: {
        main: isLight ? "#2e7d32" : "#66bb6a",
      },
      background: {
        default: isLight ? "#f5f7fa" : "#0f1419",
        paper: isLight ? "#ffffff" : "#171d24",
      },
      divider: isLight ? "rgba(15, 23, 42, 0.1)" : "rgba(255, 255, 255, 0.12)",
    },
    shape: {
      borderRadius: 12,
    },
    typography: {
      fontFamily: '"Inter", "Roboto", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif',
      h4: {
        fontWeight: 700,
        letterSpacing: "-0.02em",
      },
      h6: {
        fontWeight: 600,
        fontSize: "1.05rem",
        letterSpacing: "-0.01em",
      },
      subtitle2: {
        fontWeight: 600,
      },
      body2: {
        lineHeight: 1.55,
      },
      caption: {
        fontSize: "0.78rem",
      },
    },
    components: {
      MuiPaper: {
        defaultProps: {
          variant: "outlined",
        },
        styleOverrides: {
          root: {
            backgroundImage: "none",
          },
        },
      },
      MuiButton: {
        styleOverrides: {
          root: {
            textTransform: "none",
            fontWeight: 600,
          },
        },
      },
      MuiTab: {
        styleOverrides: {
          root: {
            textTransform: "none",
            fontWeight: 600,
            minHeight: 52,
          },
        },
      },
      MuiChip: {
        styleOverrides: {
          root: {
            fontWeight: 600,
          },
        },
      },
    },
  });
}

export const MONO_FONT =
  '"JetBrains Mono", ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace';
