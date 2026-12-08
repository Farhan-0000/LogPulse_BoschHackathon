import { useMemo } from "react";
import {
  Background,
  Controls,
  Handle,
  MarkerType,
  Position,
  ReactFlow,
  type Edge,
  type Node,
  type NodeProps,
} from "@xyflow/react";
import "@xyflow/react/dist/style.css";
import dagre from "@dagrejs/dagre";
import { Box, Chip, Paper, Stack, Typography, useTheme } from "@mui/material";
import type { CorrelationResult, ServiceNodeHealth } from "../types/api";

const NODE_WIDTH = 200;
const NODE_HEIGHT = 104;

type ServiceNodeData = {
  health: ServiceNodeHealth;
};

function ServiceCardNode({ data }: NodeProps<Node<ServiceNodeData>>) {
  const theme = useTheme();
  const h = data.health;

  const borderColor = h.is_root_cause
    ? theme.palette.error.main
    : h.status === "CRITICAL" || h.status === "SILENT"
      ? theme.palette.error.light
      : h.status === "DEGRADED"
        ? theme.palette.warning.main
        : theme.palette.divider;

  const statusColor =
    h.status === "CRITICAL" || h.status === "SILENT"
      ? "error"
      : h.status === "DEGRADED"
        ? "warning"
        : "success";

  return (
    <Paper
      variant="outlined"
      sx={{
        width: NODE_WIDTH,
        minHeight: NODE_HEIGHT,
        p: 1.25,
        borderWidth: h.is_root_cause ? 2.5 : 1.5,
        borderColor,
        bgcolor: "background.paper",
        boxShadow: h.is_root_cause ? 3 : 0,
      }}
    >
      <Handle type="target" position={Position.Left} style={{ opacity: 0.6 }} />
      <Stack spacing={0.5}>
        <Stack direction="row" justifyContent="space-between" alignItems="center" spacing={0.5}>
          <Typography
            variant="subtitle2"
            noWrap
            title={h.service}
            sx={{ fontSize: "0.82rem", maxWidth: 120 }}
          >
            {h.service}
          </Typography>
          <Chip
            size="small"
            label={h.is_root_cause ? "ROOT" : h.status}
            color={h.is_root_cause ? "error" : statusColor}
            sx={{ height: 20, fontSize: "0.66rem" }}
          />
        </Stack>

        <Stack direction="row" justifyContent="space-between" alignItems="center">
          <Typography variant="caption" color="text.secondary">
            Tier {h.tier} · Score {(h.anomaly_score * 100).toFixed(0)}%
          </Typography>
          {h.heartbeat_missing && (
            <Chip size="small" label="SILENT" color="error" variant="outlined" sx={{ height: 18, fontSize: "0.64rem" }} />
          )}
        </Stack>

        <Typography
          variant="caption"
          color="text.secondary"
          noWrap
          title={`${h.environment} · ${h.version}`}
          sx={{ fontSize: "0.7rem", opacity: 0.85 }}
        >
          {h.environment} · {h.version}
        </Typography>

        <Typography variant="caption" color="text.secondary" noWrap>
          Err {(h.error_rate * 100).toFixed(1)}%
          {h.p95_latency_ms !== null ? ` · p95 ${h.p95_latency_ms.toFixed(0)}ms` : ""}
        </Typography>
      </Stack>
      <Handle type="source" position={Position.Right} style={{ opacity: 0.6 }} />
    </Paper>
  );
}

const nodeTypes = { serviceCard: ServiceCardNode };

interface CausalGraphProps {
  correlation?: CorrelationResult;
}

export function CausalGraph({ correlation }: CausalGraphProps) {
  const theme = useTheme();

  const { nodes, edges } = useMemo(() => {
    const svcNodes = correlation?.nodes ?? [];
    const causalEdges = correlation?.causal_edges ?? [];
    if (svcNodes.length === 0) {
      return { nodes: [] as Node<ServiceNodeData>[], edges: [] as Edge[] };
    }

    const g = new dagre.graphlib.Graph();
    g.setDefaultEdgeLabel(() => ({}));
    g.setGraph({ rankdir: "LR", ranksep: 72, nodesep: 34, marginx: 16, marginy: 16 });

    for (const n of svcNodes) {
      g.setNode(n.service, { width: NODE_WIDTH, height: NODE_HEIGHT });
    }
    const nodeIds = new Set(svcNodes.map((n) => n.service));
    for (const e of causalEdges) {
      if (nodeIds.has(e.source) && nodeIds.has(e.target)) {
        g.setEdge(e.source, e.target);
      }
    }
    dagre.layout(g);

    const affectedSet = new Set(correlation?.affected_services ?? []);

    const flowNodes: Node<ServiceNodeData>[] = svcNodes.map((n) => {
      const pos = g.node(n.service) || { x: 0, y: 0 };
      return {
        id: n.service,
        type: "serviceCard",
        position: { x: pos.x - NODE_WIDTH / 2, y: pos.y - NODE_HEIGHT / 2 },
        data: { health: n },
      };
    });

    const flowEdges: Edge[] = causalEdges
      .filter((e) => nodeIds.has(e.source) && nodeIds.has(e.target))
      .map((e, idx) => {
        const isActive = affectedSet.has(e.source) && affectedSet.has(e.target);
        const lagSec = Math.round(e.lag_minutes * 60);
        const lagLabel =
          lagSec > 0 ? `+${lagSec}s` : e.shared_traces > 0 ? `${e.shared_traces} traces` : e.edge_source;

        return {
          id: `e-${idx}-${e.source}-${e.target}`,
          source: e.source,
          target: e.target,
          animated: isActive,
          label: lagLabel,
          labelStyle: {
            fontSize: 11,
            fontWeight: 600,
            fill: isActive ? theme.palette.error.main : theme.palette.text.secondary,
          },
          labelBgStyle: {
            fill: theme.palette.background.paper,
            fillOpacity: 0.9,
          },
          style: {
            stroke: isActive ? theme.palette.error.main : theme.palette.text.disabled,
            strokeWidth: isActive ? 2.4 : 1.4,
          },
          markerEnd: {
            type: MarkerType.ArrowClosed,
            color: isActive ? theme.palette.error.main : theme.palette.text.disabled,
          },
        };
      });

    return { nodes: flowNodes, edges: flowEdges };
  }, [correlation, theme]);

  return (
    <Paper sx={{ p: 2.5 }}>
      <Stack direction="row" justifyContent="space-between" alignItems="center" sx={{ mb: 1.5 }}>
        <Box>
          <Typography variant="h6">Service Impact & Root-Cause Graph</Typography>
          <Typography variant="caption" color="text.secondary" sx={{ display: "block" }}>
            {correlation?.summary || "Auto-laid-out causal propagation graph (dependency → caller)."}
          </Typography>
          {correlation && correlation.propagation_path.length > 1 && (
            <Typography variant="caption" color="error.main" sx={{ display: "block", fontWeight: 600, mt: 0.25 }}>
              Propagation: {correlation.propagation_path.join(" → ")}
            </Typography>
          )}
        </Box>
        {correlation?.root_cause_service && (
          <Chip
            size="small"
            color="error"
            label={`Root Cause: ${correlation.root_cause_service} (${Math.round(correlation.root_cause_confidence * 100)}%)`}
          />
        )}
      </Stack>

      <Box
        sx={{
          height: 340,
          borderRadius: 2,
          border: 1,
          borderColor: "divider",
          overflow: "hidden",
          bgcolor: theme.palette.mode === "light" ? "#fafbfd" : "#11161c",
        }}
      >
        {nodes.length === 0 ? (
          <Stack height="100%" alignItems="center" justifyContent="center">
            <Typography variant="body2" color="text.secondary">
              No service topology nodes for this window.
            </Typography>
          </Stack>
        ) : (
          <ReactFlow
            nodes={nodes}
            edges={edges}
            nodeTypes={nodeTypes}
            fitView
            fitViewOptions={{ padding: 0.2 }}
            nodesDraggable={false}
            proOptions={{ hideAttribution: true }}
          >
            <Background gap={18} size={1} color={theme.palette.divider} />
            <Controls showInteractive={false} />
          </ReactFlow>
        )}
      </Box>
    </Paper>
  );
}
