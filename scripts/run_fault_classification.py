"""Stages 4-5: generate the simulated fault dataset, train and evaluate
Random Forest and XGBoost, and write all results.

Run from the repository root (virtual environment active):
    python scripts/run_fault_classification.py            # uses existing CSV if present
    python scripts/run_fault_classification.py --regenerate
    python scripts/run_fault_classification.py --no-tune  # fast, default hyperparameters

Writes:
    data/synthetic/pv_fault_dataset.csv, run_metadata.csv
    reports/metrics/fault_classification_metrics.json
    reports/metrics/fault_classification_summary.csv
    reports/metrics/fault_classification_report.md
    reports/figures/fault_cm_<model>.png, fault_feature_importance.png
    models/<model>_v1.joblib + .json

ALL RESULTS ARE ON SIMULATED DATA, not on measurements from a physical panel.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import joblib
import pandas as pd

from pvfd.datagen.generate_dataset import CLASSES, DEFAULT_OUT, generate
from pvfd.ml.evaluate import episode_vote, metrics, plot_confusion, plot_importance
from pvfd.ml.preprocessing import FEATURES, RAW_FEATURES, add_features, load_dataset
from pvfd.ml.train import SEED, split_by_episode, tune_and_fit

ROOT = Path(__file__).resolve().parents[1]
FIG, MET, MOD = ROOT / "reports" / "figures", ROOT / "reports" / "metrics", ROOT / "models"
PRETTY = {"random_forest": "Random Forest", "xgboost": "XGBoost"}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--regenerate", action="store_true")
    ap.add_argument("--no-tune", action="store_true")
    a = ap.parse_args(argv)
    for d in (FIG, MET, MOD):
        d.mkdir(parents=True, exist_ok=True)

    if a.regenerate or not a.data.exists():
        data, meta = generate(seed=SEED)
        a.data.parent.mkdir(parents=True, exist_ok=True)
        data.to_csv(a.data, index=False)
        meta.to_csv(a.data.with_name("run_metadata.csv"), index=False)
    data_hash = hashlib.sha256(a.data.read_bytes()).hexdigest()[:16]
    df = add_features(load_dataset(a.data))
    tr, te = split_by_episode(df)
    y = df.fault_class.to_numpy()
    print(f"rows {len(df)} | train {len(tr)} rows / {df.episode.iloc[tr].nunique()} episodes"
          f" | test {len(te)} rows / {df.episode.iloc[te].nunique()} episodes")

    out = {"data_file": str(a.data.relative_to(ROOT)), "data_sha256_16": data_hash,
           "data_source": "simulated", "classes": list(CLASSES), "seed": SEED,
           "split": {"method": "StratifiedGroupKFold by episode, 1 of 4 folds held out",
                     "train_rows": int(len(tr)), "test_rows": int(len(te)),
                     "train_episodes": int(df.episode.iloc[tr].nunique()),
                     "test_episodes": int(df.episode.iloc[te].nunique()),
                     "test_rows_per_class": df.fault_name.iloc[te].value_counts().to_dict()},
           "experiments": {}}
    summary, importances = [], {}
    for name in ("random_forest", "xgboost"):
        for fset, cols, tune in (("raw_5", RAW_FEATURES, False),
                                 ("engineered", FEATURES, not a.no_tune)):
            t0 = time.time()
            model, cv = tune_and_fit(name, df[cols].iloc[tr], y[tr],
                                     df.episode.iloc[tr].to_numpy(), tune=tune)
            pred = model.predict(df[cols].iloc[te])
            m = metrics(y[te], pred, CLASSES)
            ev_t, ev_p = episode_vote(df.episode.iloc[te].to_numpy(), y[te], pred)
            m_ep = metrics(ev_t, ev_p, CLASSES)
            key = f"{name}__{fset}"
            out["experiments"][key] = {"features": cols, "cv": cv, "test_rows": m,
                                       "test_episodes_majority_vote": m_ep,
                                       "seconds": round(time.time() - t0, 1)}
            summary.append({"model": PRETTY[name], "features": f"{fset} ({len(cols)})",
                            "cv_f1_macro": f"{cv['cv_f1_macro_mean']:.3f} ± {cv['cv_f1_macro_std']:.3f}",
                            "test_accuracy": round(m["accuracy"], 4),
                            "test_f1_macro": round(m["f1_macro"], 4),
                            "episode_vote_accuracy": round(m_ep["accuracy"], 4)})
            print(f"{key:32s} cv F1 {cv['cv_f1_macro_mean']:.3f}  test acc {m['accuracy']:.4f}"
                  f"  F1 {m['f1_macro']:.4f}  episode acc {m_ep['accuracy']:.4f}  ({time.time()-t0:.0f}s)")
            if fset == "engineered":
                plot_confusion(m["confusion_matrix"], list(CLASSES),
                               f"{PRETTY[name]}, held-out test episodes (simulated data)",
                               FIG / f"fault_cm_{name}.png")
                importances[PRETTY[name]] = pd.Series(model.feature_importances_, index=cols)
                joblib.dump(model, MOD / f"{name}_v1.joblib")
                (MOD / f"{name}_v1.json").write_text(json.dumps(
                    {"features": cols, "classes": list(CLASSES), "data_sha256_16": data_hash,
                     "data_source": "simulated", "params": cv["best_params"],
                     "test_accuracy": m["accuracy"], "test_f1_macro": m["f1_macro"]}, indent=2))
    plot_importance(importances, FIG / "fault_feature_importance.png")
    (MET / "fault_classification_metrics.json").write_text(json.dumps(out, indent=2, default=str))
    s = pd.DataFrame(summary)
    s.to_csv(MET / "fault_classification_summary.csv", index=False)
    write_report(out, s)
    print(s.to_string(index=False))


def write_report(out: dict, summary: pd.DataFrame) -> None:
    lines = ["# Fault classification results (SIMULATED data)", "",
             "Generated by `scripts/run_fault_classification.py`. All numbers come from the "
             "simulated dataset described in `docs/fault_models.md`; they are not measurements "
             "from a physical PV panel and are an upper bound for real-world performance.", "",
             f"Dataset: `{out['data_file']}` (sha256 prefix `{out['data_sha256_16']}`). "
             f"Split: {out['split']['method']}: {out['split']['train_episodes']} training episodes "
             f"({out['split']['train_rows']} rows), {out['split']['test_episodes']} test episodes "
             f"({out['split']['test_rows']} rows).", "", "## Summary", "",
             summary.to_markdown(index=False), ""]
    for key, e in out["experiments"].items():
        if not key.endswith("engineered"):
            continue
        model = PRETTY[key.split("__")[0]]
        lines += [f"## {model}, engineered features: per-class test metrics", "",
                  f"Best hyperparameters (grouped 5-fold CV, macro F1): `{e['cv']['best_params']}`", "",
                  "| Class | Precision | Recall | F1 | Support (rows) |", "| --- | --- | --- | --- | --- |"]
        for c in out["classes"]:
            r = e["test_rows"]["per_class"][c]
            lines.append(f"| {c} | {r['precision']:.3f} | {r['recall']:.3f} | {r['f1-score']:.3f} | {int(r['support'])} |")
        lines += ["", "Confusion matrix (rows = true, columns = predicted):", "",
                  "| | " + " | ".join(out["classes"]) + " |",
                  "| --- " * (len(out["classes"]) + 1) + "|"]
        for c, row in zip(out["classes"], e["test_rows"]["confusion_matrix"]):
            lines.append(f"| **{c}** | " + " | ".join(map(str, row)) + " |")
        lines.append("")
    (MET / "fault_classification_report.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
