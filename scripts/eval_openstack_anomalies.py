"""Evaluate OpenStack anomaly detection against normal traces and held-out labels.

The anomaly label file is used only to compute metrics; it is never passed to
the parser or detector. Baseline templates are learned from normal1/normal2.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core.anomaly import AnomalyAgent
from src.ingest.parser import ParserAgent

DATA = ROOT / "data" / "raw_slices" / "OpenStack"


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--threshold", type=float, default=0.45)
    cli.add_argument("--max-windows", type=int, default=180)
    cli.add_argument("--output", type=Path, default=ROOT / "data" / "processed" / "openstack_anomaly_eval.json")
    args = cli.parse_args()

    parser = ParserAgent()
    normal = []
    for filename in ("openstack_normal1.log", "openstack_normal2.log"):
        with (DATA / filename).open(encoding="utf-8", errors="replace") as stream:
            normal.extend(parser.parse_lines(stream, source_prefix=filename[:6].upper()))
    with (DATA / "openstack_abnormal.log").open(encoding="utf-8", errors="replace") as stream:
        abnormal = parser.parse_lines(stream, source_prefix="OSABN")

    normal_windows, _ = parser.build_windows(normal, window_seconds=60, max_windows=args.max_windows)
    windows, events_by_step = parser.build_windows(
        abnormal, window_seconds=60, max_windows=args.max_windows, baseline_events=normal
    )
    labels = {
        value.strip().lower()
        for value in (DATA / "anomaly_labels.txt").read_text(encoding="utf-8").splitlines()
        if len(value.strip()) == 36 and value.strip().count("-") == 4
    }
    # Labels are used exclusively here, after predictions, to form held-out ground truth.
    truth = {
        idx for idx, events in events_by_step.items()
        if any(any(uid in event.raw_message.lower() for uid in labels) for event in events)
    }
    agent = AnomalyAgent(score_threshold=args.threshold)
    agent.fit([window for step in normal_windows[:4] for window in step])
    findings = [agent.evaluate_step(step) for step in windows]
    predicted = {
        idx for idx, row in enumerate(findings)
        if any(f.is_anomalous for f in row)
    }
    tp = len(truth & predicted)
    precision = tp / len(predicted) if predicted else 0.0
    recall = tp / len(truth) if truth else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    report = {
        "dataset": "LogHub OpenStack abnormal (held-out labels)",
        "training_datasets": ["openstack_normal1.log", "openstack_normal2.log"],
        "label_leakage": False,
        "events": len(abnormal),
        "normal_training_events": len(normal),
        "windows": len(windows),
        "window_max_seconds": max((w.end_time - w.start_time).total_seconds() for step in windows for w in step) if windows else 0,
        "ground_truth_windows": len(truth),
        "predicted_windows": len(predicted),
        "true_positives": tp,
        "false_positives": len(predicted - truth),
        "false_negatives": len(truth - predicted),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "early_warning_findings": sum(f.early_warning for step in findings for f in step),
        "threshold": args.threshold,
        "evidence_examples": [
            {
                "window_id": f.window_id,
                "score": f.anomaly_score,
                "summary": f.summary,
                "log_ids": f.evidence_log_ids,
                "metrics": f.metric_evidence,
            }
            for step in findings for f in step if f.is_anomalous
        ][:10],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Saved report: {args.output}")


if __name__ == "__main__":
    main()
