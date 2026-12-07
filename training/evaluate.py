"""Held-out evaluation and evidence generation using previously saved models only."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from tqdm import tqdm

from training.detectors import consolidate, numeric_features, statistical_scores, template_scores
from training.prepare import ROOT, SPLITS
from training.train import ARTIFACTS, datasets

OUT = ROOT / "data" / "processed" / "training"
RAW = ROOT / "data" / "raw_slices"
SEVERITY_THRESHOLDS = {"high_vote_count": 3, "medium_vote_count": 2}


def labels_for(base: Path, split: str) -> np.ndarray:
    frame = pd.read_parquet(base / f"{split}_labels.parquet")
    column = "is_fault" if "is_fault" in frame else "is_anomaly"
    return frame[column].astype(int).to_numpy()


def binary_metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    y, pred = np.asarray(y, dtype=bool), np.asarray(pred, dtype=bool)
    tp = int((y & pred).sum()); fp = int((~y & pred).sum())
    tn = int((~y & ~pred).sum()); fn = int((y & ~pred).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": precision, "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
            "accuracy": (tp + tn) / max(1, tp + fp + tn + fn),
            "false_positive_rate": fp / (fp + tn) if fp + tn else 0.0,
            "true_positives": tp, "false_positives": fp, "true_negatives": tn, "false_negatives": fn,
            "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp}}


def select_threshold(scores: np.ndarray, y: np.ndarray) -> tuple[float, str]:
    if not len(scores):
        return 0.0, "no_validation_rows"
    if np.asarray(y).sum() > 0:
        candidates = np.unique(np.quantile(scores, np.linspace(0, 1, min(101, len(scores)))))
        best = max(candidates, key=lambda threshold: (binary_metrics(y, scores >= threshold)["f1"],
                                                       -binary_metrics(y, scores >= threshold)["false_positive_rate"],
                                                       binary_metrics(y, scores >= threshold)["precision"]))
        return float(best), "validation_f1"
    return float(np.quantile(scores, .95)), "validation_95th_percentile_normal"


def _saved_run(dataset: str, scenario: str) -> tuple[Path, dict]:
    # `--dataset all` stores artifacts under models/anomaly/all; standalone runs
    # use the dataset name. Select newest exact scenario metadata, never retrain.
    runs = []
    for parent in (ARTIFACTS / dataset, ARTIFACTS / "all"):
        if parent.exists():
            for path in parent.glob("run_*"):
                metadata_path = path / "metadata.json"
                if metadata_path.exists():
                    meta = json.loads(metadata_path.read_text(encoding="utf-8"))
                    if meta.get("scenario") == scenario:
                        runs.append((meta.get("trained_at", path.name), path, meta))
    if not runs:
        raise FileNotFoundError(f"No saved {dataset}/{scenario} Isolation Forest found. Explicitly train it first.")
    _, path, meta = max(runs, key=lambda item: item[0])
    return path, meta


def _choose_combined_votes(val_scores: dict[str, np.ndarray], y_val: np.ndarray) -> int:
    votes = np.column_stack([val_scores[k] for k in ("statistical", "isolation_forest", "template")])
    if not np.asarray(y_val).sum():
        return min((1, 2, 3), key=lambda n: (binary_metrics(y_val, votes.sum(axis=1) >= n)["false_positive_rate"], -n))
    return max((1, 2, 3), key=lambda n: (binary_metrics(y_val, votes.sum(axis=1) >= n)["f1"],
                                          -binary_metrics(y_val, votes.sum(axis=1) >= n)["false_positive_rate"], n))


def _raw_aiops_logs(case: str, log_ids: set[str]) -> dict[str, str]:
    if not log_ids:
        return {}
    path = RAW / "AIOpsArena" / case.replace("case", "Case-") / "log" / "log.csv"
    if not path.exists():
        return {}
    found = {}
    for chunk in pd.read_csv(path, chunksize=100_000, dtype={"log_id": "string"}):
        matches = chunk[chunk["log_id"].isin(log_ids)]
        found.update({str(row.log_id): str(row.message) for row in matches.itertuples()})
        if len(found) == len(log_ids):
            break
    return found


def _group_findings(findings: list[dict], window_minutes: int = 1) -> list[dict]:
    """Merge same service/entity/category alerts in adjacent windows; retain all votes/evidence."""
    findings.sort(key=lambda f: (f["dataset"], f["scenario"], str(f["service"]), str(f["entity_ids"]), f["category"], f["window_start"]))
    merged: list[dict] = []
    for finding in findings:
        try:
            entities = json.dumps(finding.get("entity_ids"), sort_keys=True)
        except TypeError:
            entities = str(finding.get("entity_ids"))
        key = (finding["dataset"], finding["scenario"], finding.get("service"), finding.get("component"), entities, finding["category"])
        start = pd.Timestamp(finding["window_start"])
        previous = merged[-1] if merged else None
        pstart = pd.Timestamp(previous["window_start"]) if previous else None
        same = previous is not None and previous["_group_key"] == key and start - pd.Timestamp(previous["window_end"]) <= pd.Timedelta(minutes=window_minutes)
        if same:
            previous["window_end"] = max(pd.Timestamp(previous["window_end"]), start + pd.Timedelta(minutes=1)).isoformat()
            previous["detector_results"].append(finding["detectors"])
            previous["supporting_logs"] = _unique(previous["supporting_logs"] + finding["supporting_logs"])
            previous["trace_ids"] = _unique(previous["trace_ids"] + finding["trace_ids"])
            previous["source_record_ids"] = _unique(previous["source_record_ids"] + finding["source_record_ids"])
            previous["contributing_features"] = sorted(set(previous["contributing_features"] + finding["contributing_features"]))
            previous["anomaly_score"] = max(previous["anomaly_score"], finding["anomaly_score"])
            previous["severity"] = max((previous["severity"], finding["severity"]), key=lambda x: {"LOW": 1, "MEDIUM": 2, "HIGH": 3}[x])
            previous["window_count"] += 1
            previous["explanation"] = f"Persistent {finding['category'].lower().replace('_',' ')} across {previous['window_count']} adjacent windows; peak score {previous['anomaly_score']:.2f}."
        else:
            obj = {**finding, "window_end": (start + pd.Timedelta(minutes=1)).isoformat(), "window_count": 1,
                   "detector_results": [finding["detectors"]], "_group_key": key}
            merged.append(obj)
    for index, finding in enumerate(merged):
        finding["anomaly_id"] = f"{finding['dataset']}-{finding['scenario']}-{index:06d}-{pd.Timestamp(finding['window_start']).strftime('%Y%m%d%H%M')}"
        finding.pop("_group_key", None)
    return merged


def _unique(items: list) -> list:
    seen, result = set(), []
    for item in items:
        key = json.dumps(item, sort_keys=True, default=str) if isinstance(item, (dict, list)) else str(item)
        if item is not None and key not in seen:
            seen.add(key); result.append(item)
    return result


def evaluate_one(name: str, base: Path, dataset: str) -> dict:
    tr = pd.read_parquet(base / "train.parquet"); va = pd.read_parquet(base / "validation.parquet"); te = pd.read_parquet(base / "test.parquet")
    yv, yt = labels_for(base, "validation"), labels_for(base, "test")
    if len(va) != len(yv) or len(te) != len(yt):
        raise ValueError(f"Feature/label length mismatch: {dataset}/{name}")
    # These detectors are causal: sorting by timestamp and using prior rows only.
    context = pd.concat([tr, va, te], ignore_index=True)
    stat, stat_ev = statistical_scores(context); tpl, tpl_ev = template_scores(context)
    train_end, val_end = len(tr), len(tr) + len(va)
    stat_val, stat_test = stat[train_end:val_end], stat[val_end:]
    tpl_val, tpl_test = tpl[train_end:val_end], tpl[val_end:]
    stat_th, stat_rule = select_threshold(stat_val, yv); tpl_th, tpl_rule = select_threshold(tpl_val, yv)

    artifact, meta = _saved_run(dataset, "openstack" if dataset == "openstack" else name)
    model = joblib.load(artifact / "isolation_forest.joblib"); imputer = joblib.load(artifact / "preprocessor.joblib")
    feature_cols = meta["feature_columns"]
    val_x = numeric_features(va, feature_cols); test_x = numeric_features(te, feature_cols)
    if_val = -model.decision_function(imputer.transform(val_x)); if_test = -model.decision_function(imputer.transform(test_x))
    if_th = float(meta["threshold"])
    thresholds = {"statistical": stat_th, "isolation_forest": if_th, "template": tpl_th}
    val_scores = {"statistical": stat_val, "isolation_forest": if_val, "template": tpl_val}
    required_votes = _choose_combined_votes(val_scores, yv)
    predictions = {"statistical": stat_test >= stat_th, "isolation_forest": if_test >= if_th, "template": tpl_test >= tpl_th}
    vote_matrix = np.column_stack([predictions[k] for k in predictions])
    predictions["combined"] = vote_matrix.sum(axis=1) >= required_votes
    reports = {name: binary_metrics(yt, pred) for name, pred in predictions.items()}

    offset = val_end
    raw_findings = consolidate(te.reset_index(drop=True), stat_test, if_test, tpl_test, stat_ev[offset:], tpl_ev[offset:],
        {"stat": stat_th, "isolation_forest": if_th, "template": tpl_th, "combined": required_votes / 3})
    for finding in raw_findings:
        row = te.iloc[finding.pop("_row_index")]
        baseline_observed = finding["detectors"]["statistical"]["baseline_vs_observed"]
        if not baseline_observed:
            observed = {c: _decode_scalar(row.get(c)) for c in ("log_volume", "error_count", "warning_count", "error_rate", "latency_mean_ms", "latency_p95_ms", "trace_error_count", "trace_latency_p95_ms")
                        if c in row.index and pd.notna(row.get(c))}
            baseline_observed = {"baseline": None, "observed": observed,
                                 "note": "No past-only statistical deviation baseline was available for this finding."}
        finding.update({"dataset": dataset, "scenario": name,
                        "component": row.get("component"), "entity_ids": _decode(row.get("instance_ids", row.get("cmdb_ids_x", row.get("cmdb_ids")))),
                        "source_record_ids": _decode(row.get("log_ids")), "supporting_logs": _decode(row.get("supporting_logs")),
                        "trace_ids": _decode(row.get("trace_ids")), "time_window": {"start": finding["window_start"], "end": (pd.Timestamp(finding["window_start"])+pd.Timedelta(minutes=1)).isoformat()},
                        "baseline_vs_observed": baseline_observed,
                        "evidence_source": "Phase 3 aggregated feature row; logs are source records, not inferred causes"})
    # AIOpsArena log IDs are resolved back to original message text. OpenStack
    # source tables carry a small exact message sample and complete source IDs.
    if dataset == "aiopsarena":
        ids = {str(log_id) for f in raw_findings for log_id in (f["source_record_ids"] or [])}
        raw_lookup = _raw_aiops_logs(name, ids)
        for finding in raw_findings:
            finding["supporting_logs"] = [{"log_id": lid, "message": raw_lookup[lid]} for lid in (finding["source_record_ids"] or []) if lid in raw_lookup][:8]
    findings = _group_findings(raw_findings)

    # A fault lead is counted only when an alert for that affected service occurs
    # strictly before injection onset. Post-onset detections are not early warnings.
    lead = []
    if dataset == "aiopsarena":
        mapping_path = base / "ground_truth_mapping.parquet"
        if mapping_path.exists():
            for fault in pd.read_parquet(mapping_path).to_dict("records"):
                onset = pd.Timestamp(fault["start"])
                combined_times = pd.to_datetime(te.loc[predictions["combined"] & te["service"].eq(fault["service"]), "timestamp" if "timestamp" in te else "window_start"], utc=True)
                prior = [t for t in combined_times if t < onset]
                if prior:
                    lead.append({"service": fault["service"], "failure_type": fault["failure_type"], "onset": onset.isoformat(), "lead_minutes": (onset-min(prior)).total_seconds()/60})

    dest = OUT / "predictions" / dataset / name; dest.mkdir(parents=True, exist_ok=True)
    pred_frame = pd.DataFrame({"window_start": te["timestamp"] if "timestamp" in te else te["window_start"],
        "service": te["service"], "is_fault": yt, "statistical_score": stat_test, "statistical_alert": predictions["statistical"],
        "isolation_forest_score": if_test, "isolation_forest_alert": predictions["isolation_forest"],
        "template_score": tpl_test, "template_alert": predictions["template"], "combined_alert": predictions["combined"]})
    pred_frame.to_parquet(dest / "test_predictions.parquet", index=False)
    (dest / "consolidated_findings.json").write_text(json.dumps(findings, indent=2, default=str), encoding="utf-8")
    (dest / "evidence.json").write_text(json.dumps({"dataset": dataset, "scenario": name, "finding_evidence": findings}, indent=2, default=str), encoding="utf-8")
    prep_path = SPLITS / "preparation_report.json"
    prep_report = json.loads(prep_path.read_text(encoding="utf-8")) if prep_path.exists() else {}
    return {"dataset": dataset, "scenario": name, "evaluation_unit": "service-minute" if dataset == "aiopsarena" else "service-minute window with instance-level positive label if any labeled instance is present",
            "test_rows": len(te), "positive_labels": int(yt.sum()), "thresholds_selected_on_validation": {**{k: {"value": float(v), "method": stat_rule if k == "statistical" else tpl_rule if k == "template" else meta["threshold_source"]} for k, v in thresholds.items()}, "combined_votes_required": required_votes},
            "metrics": reports, "raw_alert_rows": len(raw_findings), "consolidated_findings": len(findings), "fault_lead_time": lead,
            "model_artifact": str(artifact.relative_to(ROOT)) if artifact.is_relative_to(ROOT) else str(artifact),
            "split_limitations": prep_report.get("OpenStack" if dataset == "openstack" else "AIOpsArena", {})}


def _decode(value):
    if value is None or value is pd.NA or (isinstance(value, float) and np.isnan(value)):
        return []
    if isinstance(value, list):
        return value
    try:
        return json.loads(value)
    except (ValueError, TypeError):
        return [str(value)]


def _decode_scalar(value):
    if value is None or value is pd.NA or (isinstance(value, float) and np.isnan(value)):
        return None
    return value.item() if isinstance(value, np.generic) else value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["all", "openstack", "aiopsarena"], default="all")
    args = parser.parse_args()
    results = []
    for name, base in tqdm(datasets(args.dataset), desc="Evaluate saved models", unit="dataset"):
        results.append(evaluate_one(name, base, "openstack" if name == "openstack" else "aiopsarena"))
    OUT.mkdir(parents=True, exist_ok=True)
    all_findings = []
    for item in results:
        path = OUT / "predictions" / item["dataset"] / item["scenario"] / "consolidated_findings.json"
        if path.exists():
            all_findings.extend(json.loads(path.read_text(encoding="utf-8")))
    comparison = {method: {"precision": float(np.mean([r["metrics"][method]["precision"] for r in results])),
                           "recall": float(np.mean([r["metrics"][method]["recall"] for r in results])),
                           "f1": float(np.mean([r["metrics"][method]["f1"] for r in results])),
                           "accuracy": float(np.mean([r["metrics"][method]["accuracy"] for r in results])),
                           "false_positive_rate": float(np.mean([r["metrics"][method]["false_positive_rate"] for r in results]))}
                   for method in ("statistical", "isolation_forest", "template", "combined")}
    report = {"datasets": results, "detector_comparison_macro_average": comparison, "training_performed": False,
              "finding_count": len(all_findings), "limitations": json.loads((SPLITS / "preparation_report.json").read_text(encoding="utf-8"))}
    latest = {"generated_at": pd.Timestamp.now(tz="UTC").isoformat(), "findings": all_findings,
              "counts": {"total": len(all_findings), **{s.lower(): sum(f["severity"] == s for f in all_findings) for s in ("HIGH", "MEDIUM", "LOW")}}}
    (OUT / "findings_latest.json").write_text(json.dumps(latest, indent=2, default=str), encoding="utf-8")
    (OUT / "evaluation_report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    (OUT / f"evaluation_{args.dataset}.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
