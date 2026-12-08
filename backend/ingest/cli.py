"""Checkpointed CLI for LogPulse Phase 1R ingestion (`--smoke` and `--all`).

Ingests all 15 cases:
- 5 deterministic validation scenarios
- 4 AIOpsArena cases (`aiops_single_case1`, `aiops_single_case2`, `aiops_complex_case1`, `aiops_complex_case2`)
- 3 OpenStack traces (`openstack_normal1`, `openstack_normal2`, `openstack_abnormal`)
- Full BGL (`bgl_full`), full HDFS_v1 (`hdfs_v1`), and full Hadoop (`hadoop_jobs`)

Usage:
    python -m backend.ingest.cli --smoke --force
    python -m backend.ingest.cli --all
    python -m backend.ingest.cli --all --force
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any

import pandas as pd

from backend.config import Settings, get_settings
from backend.ingest.features import (
    build_aiops_case_features,
    build_bgl_stream_features,
    build_entity_sessions_df,
    build_hadoop_stream_features,
    build_hdfs_stream_features,
    build_telemetry_windows_df,
    events_to_dataframe,
    sample_logs_for_sqlite,
)
from backend.ingest.parsers import DrainTemplateMiner, LogParserAgent
from backend.ingest.scenarios import generate_all_scenarios
from backend.ingest.store import LogPulseStore
from backend.schemas import CaseSummary

logger = logging.getLogger("backend.ingest.cli")
SCHEMA_VERSION = 3


def _write_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, engine="pyarrow", compression="zstd", index=False)


def _read_manifest(case_dir: Path) -> dict[str, Any] | None:
    manifest_path = case_dir / "manifest.json"
    if not manifest_path.exists():
        return None
    try:
        return json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _write_manifest(case_dir: Path, payload: dict[str, Any]) -> None:
    case_dir.mkdir(parents=True, exist_ok=True)
    (case_dir / "manifest.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _checkpoint_ready(case_dir: Path, required_files: list[str], mode: str) -> bool:
    manifest = _read_manifest(case_dir)
    if not manifest:
        return False
    if manifest.get("schema_version") != SCHEMA_VERSION or manifest.get("mode") != mode:
        return False
    return all((case_dir / fname).exists() for fname in required_files)


def _load_summary_from_manifest(case_dir: Path) -> CaseSummary:
    manifest = _read_manifest(case_dir)
    assert manifest is not None and "summary" in manifest
    return CaseSummary.model_validate(manifest["summary"])


def _resume_sqlite_from_parquet(
    cid: str,
    cdir: Path,
    store: LogPulseStore,
    has_edges: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    summary = _load_summary_from_manifest(cdir)
    windows_df = pd.read_parquet(cdir / "telemetry_windows.parquet")
    logs_df = pd.read_parquet(cdir / "normalized_logs.parquet")
    edges_df = pd.read_parquet(cdir / "service_edges.parquet") if has_edges and (cdir / "service_edges.parquet").exists() else None
    store.replace_case_data(summary, logs_df, windows_df, edges_df)
    return {
        "case_id": cid,
        "status": "resumed_sqlite_from_parquet",
        "logs_indexed": len(logs_df),
        "windows": len(windows_df),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def _save_template_vocab(miner: DrainTemplateMiner, dest: Path) -> None:
    vocab = {f"T{c.cluster_id:04d}": c.get_template() for c in miner.miner.drain.clusters}
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(vocab, indent=2), encoding="utf-8")


def _ingest_scenarios(
    out_dir: Path,
    store: LogPulseStore,
    mode: str,
    force: bool,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    scenarios_root = out_dir / "scenarios"
    bundles = generate_all_scenarios()

    for bundle in bundles:
        cid = bundle.summary.case_id
        cdir = scenarios_root / cid
        required = ["telemetry_windows.parquet", "normalized_logs.parquet", "service_edges.parquet"]

        if not force and _checkpoint_ready(cdir, required, mode):
            if store.has_case(cid):
                results.append({"case_id": cid, "status": "skipped_cached", "windows": len(bundle.windows_df)})
                continue
            results.append(_resume_sqlite_from_parquet(cid, cdir, store, has_edges=True))
            continue

        t0 = time.perf_counter()
        _write_parquet(bundle.windows_df, cdir / "telemetry_windows.parquet")
        _write_parquet(bundle.logs_df, cdir / "normalized_logs.parquet")
        _write_parquet(bundle.edges_df, cdir / "service_edges.parquet")
        if not bundle.entity_sessions_df.empty:
            _write_parquet(bundle.entity_sessions_df, cdir / "entity_sessions.parquet")

        store.replace_case_data(bundle.summary, bundle.logs_df, bundle.windows_df, bundle.edges_df)
        _write_manifest(
            cdir,
            {
                "schema_version": SCHEMA_VERSION,
                "mode": mode,
                "rows_logs": len(bundle.logs_df),
                "rows_windows": len(bundle.windows_df),
                "rows_edges": len(bundle.edges_df),
                "summary": bundle.summary.model_dump(),
            },
        )
        elapsed = round(time.perf_counter() - t0, 2)
        results.append(
            {
                "case_id": cid,
                "status": "built",
                "logs_indexed": len(bundle.logs_df),
                "windows": len(bundle.windows_df),
                "edges": len(bundle.edges_df),
                "elapsed_s": elapsed,
            }
        )
    return results


def _ingest_aiops_cases(
    settings: Settings,
    out_dir: Path,
    store: LogPulseStore,
    mode: str,
    max_rows: int | None,
    force: bool,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    specs = [
        (
            "aiops_single_case1",
            Path("single") / "Case-1",
            "AIOpsArena Single Case-1 (Online Boutique Microservices)",
            "Real multimodal microservice logs, cAdvisor container metrics, Istio metrics, and distributed traces from AIOpsArena single/Case-1.",
        ),
        (
            "aiops_single_case2",
            Path("single") / "Case-2",
            "AIOpsArena Single Case-2 (Online Boutique Pod Failures)",
            "Real multimodal microservice logs, container/Istio metrics, and traces from AIOpsArena single/Case-2 including pod heartbeat silence windows.",
        ),
        (
            "aiops_complex_case1",
            Path("complex") / "Case-1",
            "AIOpsArena Complex Case-1 (Multi-Fault Microservice Cascade)",
            "Real complex multi-fault microservice logs, cAdvisor container metrics, Istio metrics, and distributed traces from AIOpsArena complex/Case-1.",
        ),
        (
            "aiops_complex_case2",
            Path("complex") / "Case-2",
            "AIOpsArena Complex Case-2 (Compound Microservice Faults)",
            "Real complex compound-fault microservice logs, container/Istio metrics, and distributed traces from AIOpsArena complex/Case-2.",
        ),
    ]

    for cid, rel_path, title, desc in specs:
        src_dir = settings.raw_slices_dir / "AIOpsArena" / rel_path
        if not src_dir.exists() and rel_path.parts[0] == "single":
            fallback_dir = settings.raw_slices_dir / "AIOpsArena" / rel_path.parts[1]
            if fallback_dir.exists():
                src_dir = fallback_dir
        if not src_dir.exists():
            results.append({"case_id": cid, "status": "missing_raw_source"})
            continue

        cdir = out_dir / cid
        required = ["telemetry_windows.parquet", "normalized_logs.parquet", "service_edges.parquet"]

        if not force and _checkpoint_ready(cdir, required, mode):
            if store.has_case(cid):
                m = _read_manifest(cdir) or {}
                results.append(
                    {"case_id": cid, "status": "skipped_cached", "windows": m.get("rows_windows", 0)}
                )
                continue
            results.append(_resume_sqlite_from_parquet(cid, cdir, store, has_edges=True))
            continue

        t0 = time.perf_counter()
        logger.info("Ingesting %s (%s, max_rows=%s)...", cid, src_dir, max_rows)
        windows_df, logs_df, edges_df = build_aiops_case_features(
            case_dir=src_dir,
            case_id=cid,
            max_rows=max_rows,
        )
        services = sorted(windows_df["service"].unique().tolist()) if not windows_df.empty else []
        total_windows = int(windows_df["window_index"].nunique()) if not windows_df.empty else 0
        summary = CaseSummary(
            case_id=cid,
            title=title,
            kind="real",
            dataset_source=f"AIOpsArena/{rel_path.as_posix()}",
            description=desc,
            total_windows=total_windows,
            services=services,
            failure_window_index=None,
        )

        _write_parquet(windows_df, cdir / "telemetry_windows.parquet")
        _write_parquet(logs_df, cdir / "normalized_logs.parquet")
        _write_parquet(edges_df, cdir / "service_edges.parquet")
        store.replace_case_data(summary, logs_df, windows_df, edges_df)
        _write_manifest(
            cdir,
            {
                "schema_version": SCHEMA_VERSION,
                "mode": mode,
                "rows_logs": len(logs_df),
                "rows_windows": len(windows_df),
                "rows_edges": len(edges_df),
                "silent_windows": int(windows_df["heartbeat_missing"].sum()) if not windows_df.empty else 0,
                "summary": summary.model_dump(),
            },
        )
        elapsed = round(time.perf_counter() - t0, 2)
        results.append(
            {
                "case_id": cid,
                "status": "built",
                "logs_indexed": len(logs_df),
                "windows": len(windows_df),
                "silent_windows": int(windows_df["heartbeat_missing"].sum()) if not windows_df.empty else 0,
                "edges": len(edges_df),
                "elapsed_s": elapsed,
            }
        )
    return results


def _ingest_openstack_cases(
    settings: Settings,
    out_dir: Path,
    store: LogPulseStore,
    mode: str,
    max_lines: int | None,
    force: bool,
) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    os_dir = settings.raw_slices_dir / "OpenStack"
    specs = [
        ("openstack_normal1", "openstack_normal1.log", "OpenStack Normal Trace 1 (LogHub)", True),
        ("openstack_normal2", "openstack_normal2.log", "OpenStack Normal Trace 2 (LogHub)", True),
        ("openstack_abnormal", "openstack_abnormal.log", "OpenStack Abnormal Trace (LogHub)", False),
    ]

    required = ["telemetry_windows.parquet", "normalized_logs.parquet", "entity_sessions.parquet"]
    all_parquet_ready = all(
        (not force) and _checkpoint_ready(out_dir / cid, required, mode)
        for cid, fname, _, _ in specs
        if (os_dir / fname).exists()
    )
    if all_parquet_ready:
        for cid, fname, _, _ in specs:
            if not (os_dir / fname).exists():
                results.append({"case_id": cid, "status": "missing_raw_source"})
                continue
            cdir = out_dir / cid
            if store.has_case(cid):
                m = _read_manifest(cdir) or {}
                results.append({"case_id": cid, "status": "skipped_cached", "windows": m.get("rows_windows", 0)})
            else:
                results.append(_resume_sqlite_from_parquet(cid, cdir, store, has_edges=False))
        return results

    # Shared Drain3 miner across normal1 -> normal2 -> abnormal guarantees identical template_id space
    shared_miner = DrainTemplateMiner()
    parser = LogParserAgent(template_miner=shared_miner)

    for cid, fname, title, downsample in specs:
        src_path = os_dir / fname
        if not src_path.exists():
            results.append({"case_id": cid, "status": "missing_raw_source"})
            continue

        cdir = out_dir / cid
        t0 = time.perf_counter()
        logger.info("Ingesting %s (%s, max_lines=%s)...", cid, src_path, max_lines)
        events = parser.parse_file(src_path, case_id=cid, format_hint="openstack", max_lines=max_lines)
        full_logs_df = events_to_dataframe(events)
        windows_df = build_telemetry_windows_df(full_logs_df)
        min_min = windows_df["window_start"].min() if not windows_df.empty else None
        sessions_df = build_entity_sessions_df(full_logs_df, case_start_minute=min_min)

        indexed_logs_df = (
            sample_logs_for_sqlite(full_logs_df, windows_df, max_total_per_bucket=24, max_info_per_bucket=8)
            if downsample and max_lines is None
            else full_logs_df
        )

        services = sorted(windows_df["service"].unique().tolist()) if not windows_df.empty else []
        total_windows = int(windows_df["window_index"].nunique()) if not windows_df.empty else 0
        summary = CaseSummary(
            case_id=cid,
            title=title,
            kind="real",
            dataset_source=f"LogHub/OpenStack/{fname}",
            description=f"LogHub OpenStack Nova trace ({fname}) with Drain3 templates, HTTP latency/status extraction, and instance entity sessions.",
            total_windows=total_windows,
            services=services,
            failure_window_index=None,
        )

        _write_parquet(windows_df, cdir / "telemetry_windows.parquet")
        _write_parquet(indexed_logs_df, cdir / "normalized_logs.parquet")
        _write_parquet(sessions_df, cdir / "entity_sessions.parquet")
        store.replace_case_data(summary, indexed_logs_df, windows_df, edges_df=None)
        _write_manifest(
            cdir,
            {
                "schema_version": SCHEMA_VERSION,
                "mode": mode,
                "rows_raw_logs": len(full_logs_df),
                "rows_logs": len(indexed_logs_df),
                "rows_windows": len(windows_df),
                "rows_sessions": len(sessions_df),
                "summary": summary.model_dump(),
            },
        )
        elapsed = round(time.perf_counter() - t0, 2)
        results.append(
            {
                "case_id": cid,
                "status": "built",
                "logs_raw": len(full_logs_df),
                "logs_indexed": len(indexed_logs_df),
                "windows": len(windows_df),
                "sessions": len(sessions_df),
                "elapsed_s": elapsed,
            }
        )

    _save_template_vocab(shared_miner, out_dir / "openstack_templates.json")
    return results


def _ingest_bgl_full(
    settings: Settings,
    out_dir: Path,
    store: LogPulseStore,
    mode: str,
    max_lines: int | None,
    force: bool,
) -> dict[str, Any]:
    cid = "bgl_full"
    src_path = settings.raw_slices_dir / "BGL" / "BGL.log"
    if not src_path.exists():
        return {"case_id": cid, "status": "missing_raw_source"}

    cdir = out_dir / cid
    required = ["telemetry_windows.parquet", "normalized_logs.parquet"]
    if not force and _checkpoint_ready(cdir, required, mode):
        if store.has_case(cid):
            m = _read_manifest(cdir) or {}
            return {"case_id": cid, "status": "skipped_cached", "windows": m.get("rows_windows", 0)}
        return _resume_sqlite_from_parquet(cid, cdir, store, has_edges=False)

    t0 = time.perf_counter()
    logger.info("Streaming %s (%s, max_lines=%s)...", cid, src_path, max_lines)
    miner = DrainTemplateMiner()
    windows_df, logs_df = build_bgl_stream_features(
        log_path=src_path,
        case_id=cid,
        template_miner=miner,
        max_lines=max_lines,
        max_dense_minutes=10_080,
    )

    services = sorted(windows_df["service"].unique().tolist()) if not windows_df.empty else []
    total_windows = int(windows_df["window_index"].nunique()) if not windows_df.empty else 0
    summary = CaseSummary(
        case_id=cid,
        title="BGL Supercomputer Full Log (LogHub)",
        kind="real",
        dataset_source="LogHub/BGL/BGL.log",
        description="Full BlueGene/L (BGL) supercomputer system log streamed via Drain3 with sparse-span active minute indexing (alert column excluded).",
        total_windows=total_windows,
        services=services,
        failure_window_index=None,
    )

    _write_parquet(windows_df, cdir / "telemetry_windows.parquet")
    _write_parquet(logs_df, cdir / "normalized_logs.parquet")
    _save_template_vocab(miner, out_dir / "bgl_templates.json")
    store.replace_case_data(summary, logs_df, windows_df, edges_df=None)
    _write_manifest(
        cdir,
        {
            "schema_version": SCHEMA_VERSION,
            "mode": mode,
            "rows_logs": len(logs_df),
            "rows_windows": len(windows_df),
            "drain_clusters": miner.cluster_count,
            "summary": summary.model_dump(),
        },
    )
    elapsed = round(time.perf_counter() - t0, 2)
    return {
        "case_id": cid,
        "status": "built",
        "logs_indexed": len(logs_df),
        "windows": len(windows_df),
        "drain_clusters": miner.cluster_count,
        "elapsed_s": elapsed,
    }


def _ingest_hdfs_v1(
    settings: Settings,
    out_dir: Path,
    store: LogPulseStore,
    mode: str,
    max_lines: int | None,
    force: bool,
) -> dict[str, Any]:
    cid = "hdfs_v1"
    src_path = settings.raw_slices_dir / "HDFS_v1" / "HDFS.log"
    if not src_path.exists():
        return {"case_id": cid, "status": "missing_raw_source"}

    cdir = out_dir / cid
    required = ["telemetry_windows.parquet", "normalized_logs.parquet", "entity_sessions.parquet"]
    if not force and _checkpoint_ready(cdir, required, mode):
        if store.has_case(cid):
            m = _read_manifest(cdir) or {}
            return {
                "case_id": cid,
                "status": "skipped_cached",
                "windows": m.get("rows_windows", 0),
                "sessions": m.get("rows_sessions", 0),
            }
        return _resume_sqlite_from_parquet(cid, cdir, store, has_edges=False)

    t0 = time.perf_counter()
    logger.info("Streaming %s (%s, max_lines=%s)...", cid, src_path, max_lines)
    miner = DrainTemplateMiner()
    windows_df, logs_df, sessions_df = build_hdfs_stream_features(
        log_path=src_path,
        case_id=cid,
        template_miner=miner,
        max_lines=max_lines,
    )

    services = sorted(windows_df["service"].unique().tolist()) if not windows_df.empty else []
    total_windows = int(windows_df["window_index"].nunique()) if not windows_df.empty else 0
    summary = CaseSummary(
        case_id=cid,
        title="HDFS_v1 Distributed Filesystem Full Log (LogHub)",
        kind="real",
        dataset_source="LogHub/HDFS_v1/HDFS.log",
        description="Full 38.7-hour HDFS_v1 log streamed via single Drain3 miner into dense 1-minute windows and per-block (blk_*) entity sessions.",
        total_windows=total_windows,
        services=services,
        failure_window_index=None,
    )

    _write_parquet(windows_df, cdir / "telemetry_windows.parquet")
    _write_parquet(logs_df, cdir / "normalized_logs.parquet")
    _write_parquet(sessions_df, cdir / "entity_sessions.parquet")
    _save_template_vocab(miner, out_dir / "hdfs_templates.json")
    store.replace_case_data(summary, logs_df, windows_df, edges_df=None)
    _write_manifest(
        cdir,
        {
            "schema_version": SCHEMA_VERSION,
            "mode": mode,
            "rows_logs": len(logs_df),
            "rows_windows": len(windows_df),
            "rows_sessions": len(sessions_df),
            "drain_clusters": miner.cluster_count,
            "summary": summary.model_dump(),
        },
    )
    elapsed = round(time.perf_counter() - t0, 2)
    return {
        "case_id": cid,
        "status": "built",
        "logs_indexed": len(logs_df),
        "windows": len(windows_df),
        "sessions": len(sessions_df),
        "drain_clusters": miner.cluster_count,
        "elapsed_s": elapsed,
    }


def _ingest_hadoop_jobs(
    settings: Settings,
    out_dir: Path,
    store: LogPulseStore,
    mode: str,
    max_lines: int | None,
    force: bool,
) -> dict[str, Any]:
    cid = "hadoop_jobs"
    src_dir = settings.raw_slices_dir / "Hadoop"
    if not src_dir.exists() or not any(src_dir.glob("application_*")):
        return {"case_id": cid, "status": "missing_raw_source"}

    cdir = out_dir / cid
    required = ["telemetry_windows.parquet", "normalized_logs.parquet", "entity_sessions.parquet"]
    if not force and _checkpoint_ready(cdir, required, mode):
        if store.has_case(cid):
            m = _read_manifest(cdir) or {}
            return {
                "case_id": cid,
                "status": "skipped_cached",
                "windows": m.get("rows_windows", 0),
                "sessions": m.get("rows_sessions", 0),
            }
        return _resume_sqlite_from_parquet(cid, cdir, store, has_edges=False)

    t0 = time.perf_counter()
    logger.info("Streaming %s (%s, max_lines=%s)...", cid, src_dir, max_lines)
    miner = DrainTemplateMiner()
    windows_df, logs_df, sessions_df = build_hadoop_stream_features(
        hadoop_root=src_dir,
        case_id=cid,
        template_miner=miner,
        max_lines=max_lines,
    )

    services = sorted(windows_df["service"].unique().tolist()) if not windows_df.empty else []
    total_windows = int(windows_df["window_index"].nunique()) if not windows_df.empty else 0
    summary = CaseSummary(
        case_id=cid,
        title="Hadoop MapReduce Applications (LogHub)",
        kind="real",
        dataset_source="LogHub/Hadoop",
        description="55 MapReduce application_* container logs parsed via Hadoop Log4j parser with multiline Java stack trace handling and job entity sessions.",
        total_windows=total_windows,
        services=services,
        failure_window_index=None,
    )

    _write_parquet(windows_df, cdir / "telemetry_windows.parquet")
    _write_parquet(logs_df, cdir / "normalized_logs.parquet")
    _write_parquet(sessions_df, cdir / "entity_sessions.parquet")
    _save_template_vocab(miner, out_dir / "hadoop_templates.json")
    store.replace_case_data(summary, logs_df, windows_df, edges_df=None)
    _write_manifest(
        cdir,
        {
            "schema_version": SCHEMA_VERSION,
            "mode": mode,
            "rows_logs": len(logs_df),
            "rows_windows": len(windows_df),
            "rows_sessions": len(sessions_df),
            "drain_clusters": miner.cluster_count,
            "summary": summary.model_dump(),
        },
    )
    elapsed = round(time.perf_counter() - t0, 2)
    return {
        "case_id": cid,
        "status": "built",
        "logs_indexed": len(logs_df),
        "windows": len(windows_df),
        "sessions": len(sessions_df),
        "drain_clusters": miner.cluster_count,
        "elapsed_s": elapsed,
    }


def run_ingest(
    smoke: bool = False,
    force: bool = False,
    settings: Settings | None = None,
    out_dir: Path | None = None,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Execute checkpointed ingestion across all 5 scenarios and 5 real domains (15 total cases)."""
    cfg = settings or get_settings()
    mode = "smoke" if smoke else "full"
    max_rows = 500 if smoke else None

    target_out = out_dir or (cfg.data_dir / "processed" / "v2_smoke" if smoke else cfg.processed_dir)
    target_db = db_path or (cfg.data_dir / "processed" / "logpulse_v2_smoke.db" if smoke else cfg.db_path)

    target_out.mkdir(parents=True, exist_ok=True)
    store = LogPulseStore(target_db)

    t_start = time.perf_counter()
    report: dict[str, Any] = {
        "mode": mode,
        "out_dir": str(target_out),
        "db_path": str(target_db),
        "datasets": [],
    }
    report["datasets"].extend(_ingest_scenarios(target_out, store, mode=mode, force=force))
    report["datasets"].extend(_ingest_openstack_cases(cfg, target_out, store, mode=mode, max_lines=max_rows, force=force))
    report["datasets"].append(_ingest_hadoop_jobs(cfg, target_out, store, mode=mode, max_lines=max_rows, force=force))
    report["datasets"].append(_ingest_bgl_full(cfg, target_out, store, mode=mode, max_lines=max_rows, force=force))
    report["datasets"].append(_ingest_hdfs_v1(cfg, target_out, store, mode=mode, max_lines=max_rows, force=force))
    report["datasets"].extend(_ingest_aiops_cases(cfg, target_out, store, mode=mode, max_rows=max_rows, force=force))
    report["total_elapsed_s"] = round(time.perf_counter() - t_start, 2)
    report["cases_in_db"] = len(store.list_cases())
    db_size_bytes = sum(p.stat().st_size for p in target_db.parent.glob(f"{target_db.name}*") if p.is_file())
    report["db_size_mb"] = round(db_size_bytes / (1024 * 1024), 2)
    return report


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    logging.getLogger("drain3").setLevel(logging.WARNING)
    parser = argparse.ArgumentParser(description="LogPulse Phase 1R Checkpointed Ingestion CLI")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--smoke",
        action="store_true",
        help="Fast smoke run (first 1,000 rows/lines per real dataset + 5 scenarios -> <10s)",
    )
    group.add_argument(
        "--all",
        action="store_true",
        help="Full checkpointed streaming ingestion of all 5 real domains + 5 scenarios (15 cases)",
    )
    parser.add_argument("--force", action="store_true", help="Rebuild all Parquet/SQLite artifacts even if checkpoints exist")
    args = parser.parse_args()

    report = run_ingest(smoke=args.smoke, force=args.force)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
