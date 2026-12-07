"""Parse the bundled LogHub OpenStack logs into a flat, labeled CSV.

Attribution: LogHub OpenStack dataset (Zhu et al., IEEE ISSRE 2023).
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import re
import sys
from typing import Iterable

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ingest.parser import ParserAgent

DATA_DIR = ROOT / "data" / "raw_slices" / "OpenStack"
DEFAULT_OUTPUT = ROOT / "data" / "processed" / "openstack_logs.csv"
INSTANCE_RE = re.compile(r"\[instance:\s*([0-9a-fA-F-]{36})\]")
CONTEXT_RE = re.compile(
    r"\[(req-[0-9a-fA-F-]+)\s+([0-9a-fA-F-]{32,36})\s+([0-9a-fA-F-]{32,36})\b"
)
HTTP_RE = re.compile(
    r'"([A-Z]+)\s+(\S+)\s+HTTP/([0-9.]+)"\s+status:\s*(\d{3})\s+'
    r"len:\s*(\d+)\s+time:\s*(\d+(?:\.\d+)?)"
)
COLUMNS = [
    "dataset", "log_id", "timestamp", "service", "component", "severity",
    "error_code", "template_id", "template_text", "raw_message", "trace_id",
    "latency_ms", "cpu_pct", "mem_pct", "request_id", "tenant_id", "user_id",
    "instance_id", "http_method", "http_path", "http_version", "http_status",
    "response_bytes", "anomalous_instance",
]


def _labelled_instances(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {
        value.strip().lower()
        for value in path.read_text(encoding="utf-8", errors="replace").splitlines()
        if re.fullmatch(r"[0-9a-fA-F-]{36}", value.strip())
    }


def _chunks(lines: Iterable[str], size: int = 5000):
    batch: list[str] = []
    for line in lines:
        batch.append(line)
        if len(batch) >= size:
            yield batch
            batch = []
    if batch:
        yield batch


def export(output: Path, inputs: list[Path] | None = None) -> int:
    inputs = inputs or [
        DATA_DIR / "openstack_normal1.log",
        DATA_DIR / "openstack_normal2.log",
        DATA_DIR / "openstack_abnormal.log",
    ]
    missing = [path for path in inputs if not path.is_file()]
    if missing:
        raise FileNotFoundError("OpenStack input file(s) not found: " + ", ".join(map(str, missing)))

    labels = _labelled_instances(DATA_DIR / "anomaly_labels.txt")
    output.parent.mkdir(parents=True, exist_ok=True)
    parser = ParserAgent()
    total = 0
    with output.open("w", newline="", encoding="utf-8-sig") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for input_path in inputs:
            with input_path.open("r", encoding="utf-8", errors="replace") as source:
                for batch_number, lines in enumerate(_chunks(source)):
                    events = parser.parse_lines(
                        lines, source_prefix=f"{input_path.stem.upper()}-{batch_number:04d}"
                    )
                    for event in events:
                        message = event.raw_message
                        context = CONTEXT_RE.search(message)
                        instance = INSTANCE_RE.search(message)
                        response = HTTP_RE.search(message)
                        row = event.model_dump(mode="json")
                        row["dataset"] = input_path.stem
                        row["request_id"] = context.group(1) if context else ""
                        row["tenant_id"] = context.group(2) if context else ""
                        row["user_id"] = context.group(3) if context else ""
                        row["instance_id"] = instance.group(1) if instance else ""
                        row["http_method"] = response.group(1) if response else ""
                        row["http_path"] = response.group(2) if response else ""
                        row["http_version"] = response.group(3) if response else ""
                        row["http_status"] = response.group(4) if response else ""
                        row["response_bytes"] = response.group(5) if response else ""
                        row["anomalous_instance"] = bool(
                            input_path.stem == "openstack_abnormal"
                            and instance
                            and instance.group(1).lower() in labels
                        )
                        writer.writerow(row)
                    total += len(events)
    return total


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    cli.add_argument(
        "--input", type=Path, action="append", dest="inputs",
        help="OpenStack log file to include; repeat to select files (defaults to normal1, normal2, abnormal).",
    )
    args = cli.parse_args()
    count = export(args.output, args.inputs)
    print(f"Wrote {count:,} parsed OpenStack events to {args.output}")


if __name__ == "__main__":
    main()
