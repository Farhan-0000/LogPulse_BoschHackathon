"""Create chronological training/validation/test feature splits and isolated labels."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
FEATURE_ROOT = ROOT / "data" / "processed" / "features"
OUT = ROOT / "data" / "processed" / "splits"
RAW = ROOT / "data" / "raw_slices"


def write(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False, engine="pyarrow", compression="zstd")


def load_fault_intervals(case_dir: Path) -> list[dict]:
    path = case_dir / "groundtruth" / "groundtruth.json"
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    intervals = []
    for i, timestamp in enumerate(data.get("timestamp", [])):
        service = data.get("service", [None] * len(data["timestamp"]))[i]
        cmdb = data.get("cmdb_id", [None] * len(data["timestamp"]))[i]
        duration = float(data.get("duration", [0] * len(data["timestamp"]))[i])
        intervals.append({"start": pd.to_datetime(timestamp, unit="s", utc=True),
                          "end": pd.to_datetime(timestamp + duration, unit="s", utc=True),
                          "service": service, "cmdb_id": cmdb,
                          "failure_type": data.get("failure_type", [None] * len(data["timestamp"]))[i]})
    return intervals


def prepare_aiops(case_dir: Path, split_root: Path, min_baseline_minutes: int = 30) -> dict:
    case = case_dir.name.lower().replace("-", "")
    path = FEATURE_ROOT / "aiopsarena" / f"{case}_features.parquet"
    if not path.exists():
        return {"status": "missing_features", "path": str(path)}
    df = pd.read_parquet(path)
    time_col = "timestamp"
    df[time_col] = pd.to_datetime(df[time_col], utc=True)
    intervals = load_fault_intervals(case_dir)
    if not intervals:
        return {"status": "missing_ground_truth", "records": len(df)}
    labels = pd.Series(False, index=df.index)
    expected_fault_rows = 0
    mapped_fault_rows = 0
    for fault in intervals:
        # Labels are aligned at service/minute granularity because Phase 3's
        # combined table groups by service. Never append labels to feature files.
        fault_rows = df["service"].eq(fault["service"]) & df[time_col].ge(fault["start"].floor("min")) & df[time_col].lt(fault["end"].ceil("min"))
        expected_fault_rows += max(1, int((fault["end"].ceil("min") - fault["start"].floor("min")).total_seconds() // 60))
        mapped_fault_rows += int(fault_rows.sum())
        labels |= fault_rows
    df["_label"] = labels.astype("int8")
    times = sorted(df[time_col].dropna().unique())
    first_fault = min(x["start"] for x in intervals)
    baseline_times = [t for t in times if t < first_fault.floor("min")]
    baseline_minutes = len(baseline_times)
    clean_train = df[df[time_col] < first_fault.floor("min")].copy()
    post = df[df[time_col] >= first_fault.floor("min")].copy()
    post_times = sorted(post[time_col].unique())
    if len(post_times) >= 3:
        val_pos = max(1, min(len(post_times) - 2, int(len(post_times) * .4)))
        val_boundary = pd.Timestamp(post_times[val_pos])
        # Purge one complete minute on each side of the validation/test boundary.
        validation = post[post[time_col] < val_boundary - pd.Timedelta(minutes=1)].copy()
        test = post[post[time_col] >= val_boundary + pd.Timedelta(minutes=1)].copy()
        purged = post[post[time_col].between(val_boundary - pd.Timedelta(minutes=1), val_boundary + pd.Timedelta(minutes=1), inclusive="both")]
    else:
        validation, test, purged = post.iloc[0:0].copy(), post.iloc[0:0].copy(), post.copy()
    clean_labels = clean_train.pop("_label").astype("int8")
    val_labels = validation.pop("_label").astype("int8")
    test_labels = test.pop("_label").astype("int8")
    base = split_root / "aiopsarena" / case
    write(clean_train, base / "train.parquet")
    write(validation, base / "validation.parquet")
    write(test, base / "test.parquet")
    def label_sidecar(frame: pd.DataFrame, values: pd.Series) -> pd.DataFrame:
        sidecar = frame[[time_col, "service", "component"]].copy()
        sidecar["is_fault"] = values.to_numpy(dtype="int8")
        return sidecar
    write(label_sidecar(clean_train, clean_labels), base / "train_labels.parquet")
    write(label_sidecar(validation, val_labels), base / "validation_labels.parquet")
    write(label_sidecar(test, test_labels), base / "test_labels.parquet")
    write(pd.DataFrame([{**x, "start": x["start"], "end": x["end"]} for x in intervals]), base / "ground_truth_mapping.parquet")
    overlap = set(clean_train[time_col]).intersection(validation[time_col]) | set(validation[time_col]).intersection(test[time_col]) | set(clean_train[time_col]).intersection(test[time_col])
    coverage = mapped_fault_rows / max(1, expected_fault_rows)
    limitations = []
    if baseline_minutes < min_baseline_minutes:
        limitations.append(f"Only {baseline_minutes} clean pre-fault minutes; below configured {min_baseline_minutes}-minute baseline minimum.")
    if coverage < 0.9:
        limitations.append(f"Only {mapped_fault_rows}/{expected_fault_rows} expected service-minute fault windows have feature records.")
    if overlap:
        limitations.append(f"Found {len(overlap)} overlapping timestamps between splits.")
    return {"status": "valid" if not limitations else "limitations",
            "source": str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path), "granularity": "service-minute",
            "fault_intervals": [{"start": x["start"].isoformat(), "end": x["end"].isoformat(), "service": x["service"], "cmdb_id": x["cmdb_id"], "failure_type": x["failure_type"]} for x in intervals],
            "baseline_minutes": baseline_minutes, "minimum_baseline_minutes": min_baseline_minutes,
            "train": {"rows": len(clean_train), "start": clean_train[time_col].min().isoformat() if len(clean_train) else None, "end": clean_train[time_col].max().isoformat() if len(clean_train) else None, "positive_labels": int(clean_labels.sum())},
            "validation": {"rows": len(validation), "positive_labels": int(val_labels.sum())},
            "test": {"rows": len(test), "positive_labels": int(test_labels.sum())},
            "purged_boundary_rows": len(purged), "overlapping_timestamps": len(overlap),
            "label_coverage": round(coverage, 4),
            "limitations": limitations,
            "feature_columns_exclude_labels": True}


def check_openstack_duplicates() -> dict:
    root = RAW / "OpenStack"
    seen: dict[str, str] = {}
    duplicates = Counter()
    records = {}
    for name in ("openstack_normal1.log", "openstack_normal2.log", "openstack_abnormal.log"):
        path = root / name
        count = 0
        if not path.exists():
            continue
        with path.open(encoding="utf-8", errors="replace") as f:
            for line in f:
                fingerprint = hashlib.sha256(line.rstrip("\r\n").encode("utf-8")).hexdigest()
                if fingerprint in seen:
                    duplicates[name] += 1
                else:
                    seen[fingerprint] = name
                count += 1
        records[name] = count
    return {"records_by_source": records, "cross_source_duplicate_lines": dict(duplicates), "unique_raw_lines": len(seen)}


def prepare_openstack(split_root: Path) -> dict:
    base = FEATURE_ROOT / "openstack"
    sources = {"train": "openstack_normal1", "validation": "openstack_normal2", "test": "openstack_abnormal"}
    labels_path = RAW / "OpenStack" / "anomaly_labels.txt"
    labels = {line.strip().lower() for line in labels_path.read_text(encoding="utf-8").splitlines()
              if len(line.strip()) == 36 and line.strip().count("-") == 4} if labels_path.exists() else set()
    source_status = {}
    out = split_root / "openstack"
    for split, source in sources.items():
        feature_path = base / f"{source}_features.parquet"
        if not feature_path.exists():
            source_status[split] = {"status": "missing_features", "source": source}
            continue
        df = pd.read_parquet(feature_path)
        df["window_start"] = pd.to_datetime(df["window_start"], utc=True)
        if split == "test":
            def contains_label(value: str | None) -> bool:
                try:
                    return bool(labels.intersection(str(v).lower() for v in json.loads(value or "[]")))
                except (ValueError, TypeError):
                    return False
            is_anomaly = df["instance_ids"].map(contains_label)
            label_frame = df[["window_start", "service", "instance_ids"]].copy()
            label_frame["is_anomaly"] = is_anomaly.astype("int8")
            label_frame["label_source"] = "OpenStack anomaly_labels.txt"
            write(label_frame, out / "test_labels.parquet")
            found = set()
            for value in df["instance_ids"].dropna():
                try:
                    found.update(str(v).lower() for v in json.loads(value))
                except (ValueError, TypeError):
                    pass
            matched = labels & found
        else:
            label_frame = pd.DataFrame({"window_start": df["window_start"], "is_anomaly": pd.Series([0] * len(df), dtype="int8"), "label_source": "normal source assumption"})
            write(label_frame, out / f"{split}_labels.parquet")
            matched = set()
        write(df, out / f"{split}.parquet")
        source_status[split] = {"source": source, "rows": len(df), "timestamp_start": df["window_start"].min().isoformat() if len(df) else None,
                                "timestamp_end": df["window_start"].max().isoformat() if len(df) else None,
                                "positive_windows": int(label_frame["is_anomaly"].sum()), "matched_labeled_instances": len(matched)}
    duplicate_report = check_openstack_duplicates()
    boundary_sets = {}
    for split in sources:
        p = out / f"{split}.parquet"
        if p.exists():
            boundary_sets[split] = set(pd.read_parquet(p, columns=["window_start"])["window_start"].astype(str))
    overlap = {f"{a}_{b}": len(boundary_sets.get(a, set()) & boundary_sets.get(b, set())) for a, b in (("train", "validation"), ("train", "test"), ("validation", "test"))}
    labels_available = len(labels)
    test_matched = source_status.get("test", {}).get("matched_labeled_instances", 0)
    return {"source_splits": source_status, "raw_duplicate_check": duplicate_report, "overlapping_window_timestamps": overlap,
            "label_instances_available": labels_available, "label_instances_matched": test_matched,
            "chronological_source_order": (source_status.get("train", {}).get("timestamp_end") or "") < (source_status.get("validation", {}).get("timestamp_start") or "") < (source_status.get("test", {}).get("timestamp_start") or ""),
            "status": "valid" if not any(overlap.values()) and labels_available > 0 and test_matched == labels_available and (source_status.get("train", {}).get("timestamp_end") or "") < (source_status.get("validation", {}).get("timestamp_start") or "") < (source_status.get("test", {}).get("timestamp_start") or "") else "limitations",
            "limitations": ([] if labels_available == test_matched else [f"Only {test_matched}/{labels_available} supplied anomaly instances occur in the test feature rows."]) + ([] if (source_status.get("train", {}).get("timestamp_end") or "") < (source_status.get("validation", {}).get("timestamp_start") or "") < (source_status.get("test", {}).get("timestamp_start") or "") else ["Source timestamps are not chronologically ordered across the mandated normal1/normal2/abnormal roles; strict temporal holdout cannot be guaranteed."]),
            "feature_columns_exclude_labels": True}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--min-baseline-minutes", type=int, default=30)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    report = {"AIOpsArena": {}, "OpenStack": prepare_openstack(OUT)}
    for case in sorted((RAW / "AIOpsArena").glob("Case-*")):
        report["AIOpsArena"][case.name] = prepare_aiops(case, OUT, args.min_baseline_minutes)
    (OUT / "preparation_report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    (OUT / "split_metadata.json").write_text(json.dumps({"split_policy": "chronological; no shuffle; one-minute purge at validation/test boundary", "openstack_policy": "normal1=train, normal2=validation, abnormal=test; source chronology validated separately", "label_columns_are_sidecars": True, "model_input_exclude_columns": ["timestamp", "service", "component", "cmdb_ids", "cmdb_ids_x", "cmdb_ids_y", "instance_ids", "request_ids", "tenant_ids", "user_ids", "trace_ids", "log_ids", "span_ids", "dataset_source", "sources"], "preprocessing_fit": "none; no fitted transformation applied", "report": "preparation_report.json"}, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
