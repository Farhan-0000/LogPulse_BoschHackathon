"""Explicit Isolation Forest training. This module is never imported by the API."""
from __future__ import annotations
import argparse, json, time, uuid
from datetime import datetime, timezone
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from tqdm import tqdm
from training.prepare import ROOT, SPLITS
from training.detectors import ID_COLUMNS, numeric_features

ARTIFACTS=ROOT/"models"/"anomaly"

def datasets(dataset: str):
    if dataset=="openstack": return [("openstack",SPLITS/"openstack")]
    if dataset=="aiopsarena": return [(p.name,SPLITS/"aiopsarena"/p.name) for p in (SPLITS/"aiopsarena").glob("case*")]
    return [("openstack",SPLITS/"openstack")]+[(p.name,SPLITS/"aiopsarena"/p.name) for p in (SPLITS/"aiopsarena").glob("case*")]

def train_one(name: str, base: Path, dataset: str) -> dict:
    start=time.perf_counter(); train=pd.read_parquet(base/"train.parquet"); valid=pd.read_parquet(base/"validation.parquet")
    label_frame=pd.read_parquet(base/"validation_labels.parquet")
    label_column="is_fault" if "is_fault" in label_frame else "is_anomaly"
    y_valid=label_frame[label_column].astype(int).to_numpy()
    x=numeric_features(train); x=x.loc[:,x.notna().any()]; features=list(x.columns)
    if len(x)<10 or not features: raise ValueError(f"Insufficient numeric training data in {name}: rows={len(x)}, features={len(features)}")
    pbar=tqdm(total=5,desc=f"{dataset}/{name} IsolationForest",unit="stage")
    try:
        pbar.set_postfix_str("loading split data"); pbar.update(1)
        imputer=SimpleImputer(strategy="median",keep_empty_features=True); x_train=imputer.fit_transform(x)
        pbar.set_postfix_str("fit train-only imputer"); pbar.update(1)
        model=IsolationForest(n_estimators=160,contamination="auto",random_state=42,n_jobs=-1)
        pbar.set_postfix_str(f"fit CPU model ({len(x):,} rows)"); model.fit(x_train); pbar.update(1)
        vx=numeric_features(valid,features); vscore=-model.decision_function(imputer.transform(vx))
        candidates=np.unique(np.quantile(vscore,np.linspace(.80,.995,40))) if len(vscore) else np.array([])
        if len(y_valid)==len(vscore) and y_valid.sum()>0 and len(candidates):
            best=(0.0,float(np.quantile(vscore,.95)))
            for threshold in candidates:
                pred=vscore>=threshold; tp=int((pred & (y_valid==1)).sum()); fp=int((pred & (y_valid==0)).sum()); fn=int((~pred & (y_valid==1)).sum())
                f1=2*tp/max(1,2*tp+fp+fn)
                if f1>best[0]: best=(f1,float(threshold))
            threshold=best[1]; threshold_source="validation_f1"
        else:
            threshold=float(np.quantile(vscore,.95)) if len(vscore) else 0.0; threshold_source="validation_normal_95th_percentile"
        pbar.set_postfix_str("select validation threshold"); pbar.update(1)
        run=ARTIFACTS/dataset/f"run_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:6]}"; run.mkdir(parents=True)
        # Artifacts are written into a unique run directory; prior runs are never overwritten.
        joblib.dump(model,run/"isolation_forest.joblib.tmp"); (run/"isolation_forest.joblib.tmp").replace(run/"isolation_forest.joblib")
        joblib.dump(imputer,run/"preprocessor.joblib.tmp"); (run/"preprocessor.joblib.tmp").replace(run/"preprocessor.joblib")
        metadata={"dataset":dataset,"scenario":name,"trained_at":datetime.now(timezone.utc).isoformat(),"rows":len(train),"feature_columns":features,"threshold":threshold,"threshold_source":threshold_source,"validation_rows":len(valid),"validation_positives":int(y_valid.sum()),"device":"CPU","training_seconds":round(time.perf_counter()-start,3),"configuration":{"n_estimators":160,"contamination":"auto","random_state":42}}
        (run/"metadata.json").write_text(json.dumps(metadata,indent=2),encoding="utf-8")
        pbar.set_postfix_str("artifacts saved"); pbar.update(1)
        artifact_ref=str(run.relative_to(ROOT)) if run.is_relative_to(ROOT) else str(run)
        return {**metadata,"artifact_dir":artifact_ref,"status":"trained"}
    finally: pbar.close()

def main():
    import os
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("--dataset",choices=["all","openstack","aiopsarena"],required=True); a=p.parse_args()
    ARTIFACTS.mkdir(parents=True,exist_ok=True); lock=ARTIFACTS/".training.lock"
    try:
        fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
    except FileExistsError as exc:
        stale=False
        try:
            owner=json.loads(lock.read_text(encoding="utf-8")); os.kill(int(owner["pid"]),0)
        except ProcessLookupError:
            stale=True
        except (OSError, ValueError, KeyError, TypeError):
            stale=False
        if stale:
            lock.unlink(missing_ok=True)
            try: fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
            except FileExistsError as active_exc: raise RuntimeError(f"A training run is already active (lock: {lock})") from active_exc
        else:
            raise RuntimeError(f"A training run is already active (lock: {lock})") from exc
    try:
        with os.fdopen(fd,"w",encoding="utf-8") as handle: handle.write(json.dumps({"pid":os.getpid(),"dataset":a.dataset,"started_at":datetime.now(timezone.utc).isoformat()}))
        started=time.perf_counter(); results=[]
        for name,base in tqdm(datasets(a.dataset),desc="Training models",unit="model"):
            results.append(train_one(name,base,a.dataset))
        result={"dataset":a.dataset,"models":results,"duration_seconds":round(time.perf_counter()-started,3),"device":"CPU","failed_or_skipped":[]}
        dest=ROOT/"data"/"processed"/"training";dest.mkdir(parents=True,exist_ok=True);(dest/f"training_{a.dataset}.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
        print(json.dumps(result,indent=2))
    finally:
        lock.unlink(missing_ok=True)
if __name__=="__main__": main()
