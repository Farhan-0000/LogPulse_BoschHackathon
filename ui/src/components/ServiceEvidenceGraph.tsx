import React, { useMemo } from "react";
import {
  ReactFlow,
  Background,
  Controls,
  MarkerType,
  Node,
  Edge,
  Position,
} from "@xyflow/react";
import "@xyflow/react/dist/style.css";
import { CorrelationResult } from "../types";

interface Props {
  correlation: CorrelationResult;
}

const FIXED_COORDS: Record<string, { x: number; y: number }> = {
  "postgres-state-db": { x: 40, y: 55 },
  "redis-session-cache": { x: 40, y: 215 },
  "neutron-network": { x: 310, y: 20 },
  "nova-compute": { x: 310, y: 120 },
  "auth-keycloak": { x: 310, y: 220 },
  "telemetry-ingest": { x: 310, y: 315 },
  "api-gateway": { x: 590, y: 165 },
};

export const ServiceEvidenceGraph: React.FC<Props> = ({ correlation }) => {
  const { nodes, edges } = useMemo(() => {
    const activeEdgeMap = new Map<string, (typeof correlation.causal_edges)[0]>();
    for (const ce of correlation.causal_edges) {
      activeEdgeMap.set(`${ce.source_service}->${ce.target_service}`, ce);
    }

    const flowNodes: Node[] = correlation.service_nodes.map((sn, idx) => {
      const pos = FIXED_COORDS[sn.service] ?? {
        x: 60 + (idx % 3) * 250,
        y: 50 + Math.floor(idx / 3) * 110,
      };

      let border = "1px solid #334155";
      let bg = "#0f172a";
      let badge = "HEALTHY";
      let badgeColor = "#10b981";

      if (sn.is_root_cause) {
        border = "2px solid #f43f5e";
        bg = "#2a0a18";
        badge = "ROOT CAUSE";
        badgeColor = "#fb7185";
      } else if (sn.status === "critical") {
        border = "2px solid #ef4444";
        bg = "#250f15";
        badge = "CASCADE IMPACT";
        badgeColor = "#f87171";
      } else if (sn.status === "degraded") {
        border = "2px solid #f59e0b";
        bg = "#231a09";
        badge = "EARLY WARNING";
        badgeColor = "#fbbf24";
      } else if (sn.status === "benign_spike") {
        border = "2px dashed #38bdf8";
        bg = "#082032";
        badge = "BENIGN BURST";
        badgeColor = "#38bdf8";
      }

      return {
        id: sn.service,
        position: pos,
        sourcePosition: Position.Right,
        targetPosition: Position.Left,
        style: {
          background: bg,
          border,
          borderRadius: 10,
          padding: "8px 10px",
          width: 210,
          color: "#f8fafc",
          boxShadow: sn.is_root_cause
            ? "0 0 18px rgba(244,63,94,0.45)"
            : "0 4px 10px rgba(0,0,0,0.35)",
        },
        data: {
          label: (
            <div className="text-left font-sans">
              <div className="flex items-center justify-between gap-1">
                <span className="text-xs font-bold tracking-tight text-slate-100 truncate">
                  {sn.service}
                </span>
                <span
                  style={{ color: badgeColor }}
                  className="text-[9px] font-extrabold uppercase tracking-wider"
                >
                  {badge}
                </span>
              </div>
              <div className="text-[10px] text-slate-400 mt-0.5">
                T{sn.tier} • {sn.version}
              </div>
              <div className="flex items-center justify-between text-[10px] mt-1.5 pt-1 border-t border-slate-800 text-slate-300">
                <span>Err {(sn.error_rate * 100).toFixed(0)}%</span>
                <span>p95 {sn.p95_latency_ms.toFixed(0)}ms</span>
                <span>Mem {sn.mem_pct.toFixed(0)}%</span>
              </div>
            </div>
          ),
        },
      };
    });

    const flowEdges: Edge[] = [];
    const seenPairs = new Set<string>();

    // Base static dependency edges (upstream -> downstream propagation direction)
    for (const sn of correlation.service_nodes) {
      for (const up of sn.upstream) {
        const key = `${up}->${sn.service}`;
        seenPairs.add(key);
        const ce = activeEdgeMap.get(key);
        flowEdges.push({
          id: key,
          source: up,
          target: sn.service,
          animated: Boolean(ce),
          label: ce
            ? `+${ce.lag_seconds.toFixed(0)}s (${(ce.correlation_weight * 100).toFixed(0)}%)`
            : undefined,
          labelStyle: { fill: "#fda4af", fontSize: 10, fontWeight: 700 },
          labelBgStyle: { fill: "#1e293b", fillOpacity: 0.9 },
          style: {
            stroke: ce ? "#f43f5e" : "#334155",
            strokeWidth: ce ? 2.6 : 1.2,
          },
          markerEnd: {
            type: MarkerType.ArrowClosed,
            color: ce ? "#f43f5e" : "#475569",
          },
        });
      }
    }

    // Any dynamic transitive causal edges not in direct upstream list
    for (const ce of correlation.causal_edges) {
      const key = `${ce.source_service}->${ce.target_service}`;
      if (!seenPairs.has(key)) {
        flowEdges.push({
          id: key,
          source: ce.source_service,
          target: ce.target_service,
          animated: true,
          label: `+${ce.lag_seconds.toFixed(0)}s`,
          labelStyle: { fill: "#fda4af", fontSize: 10, fontWeight: 700 },
          style: { stroke: "#f43f5e", strokeWidth: 2.5 },
          markerEnd: { type: MarkerType.ArrowClosed, color: "#f43f5e" },
        });
      }
    }

    return { nodes: flowNodes, edges: flowEdges };
  }, [correlation]);

  return (
    <div className="h-[365px] w-full rounded-xl border border-slate-800 bg-slate-950/90 overflow-hidden">
      <ReactFlow
        nodes={nodes}
        edges={edges}
        fitView
        fitViewOptions={{ padding: 0.14 }}
        proOptions={{ hideAttribution: true }}
        nodesDraggable={true}
        nodesConnectable={false}
      >
        <Background color="#1e293b" gap={18} />
        <Controls className="!bg-slate-900 !border-slate-700 !fill-slate-200" />
      </ReactFlow>
    </div>
  );
};
