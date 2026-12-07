"""Validate Phase 4 datasets without fitting or saving any model."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import pandas as pd
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT / "data" / "processed" / "splits"

def validate(dataset: str) -> dict:
    targets = ["openstack"] if dataset == "openstack" else ["aiopsarena"] if dataset == "aiopsarena" else ["openstack", "aiopsarena"]
    report = json.loads((SPLITS / "preparation_report.json").read_text(encoding="utf-8"))
    checks = []
    for target in tqdm(targets, desc="Validating datasets", unit="dataset"):
        cases = [SPLITS / target] if target == "openstack" else sorted((SPLITS / target).glob("case*"))
        for case in cases:
            for split in ("train", "validation", "test"):
                path = case / f"{split}.parquet"
                label_path = case / f"{split}_labels.parquet"
                if not path.exists() or not label_path.exists():
                    checks.append({"path": str(path.relative_to(ROOT)), "status": "missing"})
                    continue
                frame = pd.read_parquet(path)
                labels = pd.read_parquet(label_path)
                checks.append({"path": str(path.relative_to(ROOT)), "rows": len(frame), "labels": len(labels),
                               "label_feature_leakage": bool({"is_fault", "is_anomaly"}.intersection(frame.columns)),
                               "status": "ready" if len(frame) == len(labels) and len(frame) > 0 else "invalid_count"})
    readiness=[]
    if "openstack" in targets and report.get("OpenStack",{}).get("status") != "valid": readiness.extend(report.get("OpenStack",{}).get("limitations",["OpenStack split has limitations."]))
    if "aiopsarena" in targets:
        for scenario, details in report.get("AIOpsArena",{}).items():
            if details.get("status") != "valid": readiness.extend([f"{scenario}: {x}" for x in details.get("limitations",[details.get("status","not ready")])])
    checks_ok=all(c["status"] == "ready" and not c.get("label_feature_leakage", False) for c in checks)
    return {"dataset": dataset, "checks": checks, "phase4_readiness_limitations": readiness,
            "phase4_report": report, "training_started": False, "ready": checks_ok and not readiness}

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("--dataset",choices=["all","openstack","aiopsarena"],default="all"); a=p.parse_args()
    result=validate(a.dataset); dest=ROOT/"data"/"processed"/"training"; dest.mkdir(parents=True,exist_ok=True)
    (dest/f"preparation_{a.dataset}.json").write_text(json.dumps(result,indent=2,default=str),encoding="utf-8")
    print(json.dumps({"ready":result["ready"],"checks":result["checks"],"training_started":False},indent=2))
    if not result["ready"]: raise SystemExit(2)
if __name__=="__main__": main()
