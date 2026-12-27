"""Score the XGBoost model trained on dataset v2 on the runs simulated in MATLAB.

Needs data/synthetic/pv_fault_dataset_matlab.csv (from matlab/run_pv_simulation.m) and
models/xgboost_v2.joblib (from scripts/compare_models.py).

    python scripts/score_matlab_dataset.py [--model path/to/xgboost_v2.joblib]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
from sklearn.metrics import classification_report

from pvfd.datagen.generate_dataset import CLASSES
from pvfd.ml.preprocessing import FEATURES_V2, add_features_v2, load_dataset

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "synthetic" / "pv_fault_dataset_matlab.csv")
    ap.add_argument("--model", type=Path, default=ROOT / "models" / "xgboost_v2.joblib")
    a = ap.parse_args()
    for path in (a.data, a.model):
        if not path.exists():
            ap.error(f"{path} not found, see the notes at the top of this script")
    df = add_features_v2(load_dataset(a.data))
    pred = joblib.load(a.model).predict(df[FEATURES_V2])
    report = classification_report(df.fault_class, pred, target_names=CLASSES, digits=3)
    print(report)
    (ROOT / "reports" / "metrics" / "matlab_xgboost_score.txt").write_text(
        "XGBoost trained on dataset v2 (Python), scored on 800 new runs simulated with the MATLAB code\n\n" + report)


if __name__ == "__main__":
    main()
