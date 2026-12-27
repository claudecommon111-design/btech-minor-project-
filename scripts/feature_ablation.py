"""Effect of the feature set on dataset v2: 5 raw readings, the 19 features of v1 and
all 32, for Random Forest and XGBoost with the settings chosen in compare_models.py.

    python scripts/feature_ablation.py      # after compare_models.py, ~2 min on 4 cores

Writes reports/metrics/feature_ablation_v2.json and
reports/figures/v2/feature_importance.png. SIMULATED DATA ONLY.
"""
from __future__ import annotations

import json

import joblib
import pandas as pd
from compare_models import FIG, MET, MOD, PRETTY, RESULTS, fit_model, load

from pvfd.datagen.generate_dataset import CLASSES, V2
from pvfd.ml.evaluate import metrics, plot_importance, run_vote
from pvfd.ml.preprocessing import FEATURES, FEATURES_V2, RAW_FEATURES
from pvfd.ml.train import run_folds


def main() -> None:
    df, _ = load(V2)
    tr, te = run_folds(df, 4)[0]
    y = df.fault_class.to_numpy()
    params = json.loads(RESULTS.read_text())["models"]
    out, importance = {}, {}
    for name in ("random_forest", "xgboost"):
        for cols in (RAW_FEATURES, FEATURES, FEATURES_V2):
            best = params[name]["cv"]["best_params"]
            if len(cols) == len(FEATURES_V2):
                model = joblib.load(MOD / f"{name}_v2.joblib")
                importance[PRETTY[name]] = pd.Series(model.feature_importances_, index=cols)
            else:
                model = fit_model(name, best, df.iloc[tr], y[tr], cols=cols)
            p = model.predict(df[cols].iloc[te])
            m = metrics(y[te], p, CLASSES)
            run = metrics(*run_vote(df.episode.to_numpy()[te], y[te], p), CLASSES)
            out[f"{name}__{len(cols)}"] = {
                "accuracy": m["accuracy"], "f1_macro": m["f1_macro"], "run_accuracy": run["accuracy"],
                "f1_per_class": {c: m["per_class"][c]["f1-score"] for c in CLASSES}}
            print(name, len(cols), {k: round(v, 4) for k, v in out[f"{name}__{len(cols)}"].items()
                                    if k != "f1_per_class"}, flush=True)
    out["importance"] = {k: (v / v.sum()).sort_values(ascending=False).round(4).to_dict()
                         for k, v in importance.items()}
    (MET / "feature_ablation_v2.json").write_text(json.dumps(out, indent=2))
    plot_importance(importance, FIG / "feature_importance.png")


if __name__ == "__main__":
    main()
