"""Dataset v2: tune, train and compare logistic regression, Random Forest, XGBoost
and a 1D-CNN on the same held-out runs, minute by minute.

Run from the repository root (virtual environment active):
    pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU build
    python scripts/compare_models.py                 # everything
    python scripts/compare_models.py --step train    # tuning and training only
    python scripts/compare_models.py --step report   # tables and figures only

Fair comparison: every model is tuned on the same 5 folds of the training runs, uses
only the last 30 minutes, has the same class weights, and predicts the class of every
minute of the same test runs. The test runs are not used for any choice.

Writes:
    data/synthetic/pv_fault_dataset_v2.csv, run_metadata_v2.csv   (if missing)
    models/<model>_v2.joblib or .pt + .json, models/test_probabilities_v2.npz
    reports/metrics/model_comparison_v2.json, model_comparison_v2.md
    reports/figures/v2/*.png

ALL RESULTS ARE ON SIMULATED DATA, not on measurements from a physical panel.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from pvfd.datagen.generate_dataset import CLASSES, V1, V2, generate
from pvfd.ml.evaluate import (bootstrap_f1, confidence_table, detection_delay, false_alarm_rate,
                              metrics, plot_confusion, run_vote)
from pvfd.ml.preprocessing import FEATURES, FEATURES_V2, add_features_v2, load_dataset
from pvfd.ml.train import (SEED, fit_weighted, make_model, run_folds, split_by_episode,
                           tune_on_folds)
from pvfd.plotting import CATEGORICAL, INK, apply_style

# scikit-learn 1.10 renames C to alpha; C works on every version in requirements.txt.
warnings.filterwarnings("ignore", message="'C' was deprecated", category=FutureWarning)

ROOT = Path(__file__).resolve().parents[1]
SYN, MET, MOD = ROOT / "data" / "synthetic", ROOT / "reports" / "metrics", ROOT / "models"
FIG = ROOT / "reports" / "figures" / "v2"
RESULTS, PROBA = MET / "model_comparison_v2.json", MOD / "test_probabilities_v2.npz"
PRETTY = {"logistic_regression": "Logistic regression", "random_forest": "Random Forest",
          "xgboost": "XGBoost", "cnn1d": "1D-CNN"}
SEEDS = (SEED, 1, 2)      # SEED gives the reported model; the others show the spread


def fit_model(name, params, df, y, seed=SEED, cols=FEATURES_V2):
    """Train one model with fixed hyperparameters."""
    if name == "cnn1d":
        from pvfd.ml.cnn import CNN1D
        return CNN1D(**params, seed=seed).fit(df, y)
    return fit_weighted(make_model(name, seed).set_params(**params), df[cols], y)


def inputs(name, df, cols=FEATURES_V2):
    return df if name == "cnn1d" else df[cols]


def macro_f1(name, model, df, y, cols=FEATURES_V2) -> float:
    return float(f1_score(y, model.predict(inputs(name, df, cols)), average="macro"))


def load(cfg):
    """Feature table of one dataset version, generating the CSV if it is missing."""
    path = SYN / cfg.csv_name
    if not path.exists():
        data, meta = generate(cfg=cfg)
        data.to_csv(path, index=False)
        meta.to_csv(SYN / cfg.meta_name, index=False)
    return add_features_v2(load_dataset(path)), hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def train() -> None:
    from pvfd.ml.cnn import tune_cnn
    df, data_hash = load(V2)
    tr, te = run_folds(df, 4)[0]
    tr_df, te_df = df.iloc[tr].reset_index(drop=True), df.iloc[te].reset_index(drop=True)
    y_tr, y_te = tr_df.fault_class.to_numpy(), te_df.fault_class.to_numpy()
    folds = run_folds(tr_df, 5)

    old, _ = load(V1)
    otr, ote = split_by_episode(old)          # the original v1 split
    old_tr, old_te = old.iloc[otr].reset_index(drop=True), old.iloc[ote].reset_index(drop=True)

    out = {"data_source": "simulated", "data_sha256_16": data_hash, "classes": list(CLASSES),
           "seed": SEED, "train_runs": int(tr_df.episode.nunique()), "train_rows": len(tr_df),
           "test_runs": int(te_df.episode.nunique()), "test_rows": len(te_df),
           "test_rows_per_class": te_df.fault_name.value_counts().to_dict(), "models": {}}
    proba = {}
    for name in PRETTY:
        t0 = time.time()
        if name == "cnn1d":
            model, cv = tune_cnn(tr_df, y_tr, folds)
        else:
            model, cv = tune_on_folds(name, tr_df[FEATURES_V2], y_tr, folds)
        r = {"cv": cv, "tune_seconds": round(time.time() - t0)}
        proba[name] = model.predict_proba(inputs(name, te_df))
        info = {"classes": list(CLASSES), "data_sha256_16": data_hash, "data_source": "simulated",
                "params": cv["best_params"], "test_f1_macro": macro_f1(name, model, te_df, y_te)}
        if name == "cnn1d":
            from pvfd.ml.cnn import CHANNELS
            r["n_parameters"] = model.n_parameters
            model.save(MOD / f"{name}_v2.pt")
            info["channels"] = CHANNELS
        else:
            joblib.dump(model, MOD / f"{name}_v2.joblib")
            info["features"] = FEATURES_V2
        (MOD / f"{name}_v2.json").write_text(json.dumps(info, indent=2))
        if name == "random_forest":
            r["importance"] = dict(zip(FEATURES_V2, map(float, model.feature_importances_)))

        best = cv["best_params"]
        r["f1_by_seed"] = [info["test_f1_macro"]]
        if name != "logistic_regression":     # no random part
            r["f1_by_seed"] += [macro_f1(name, fit_model(name, best, tr_df, y_tr, s), te_df, y_te)
                                for s in SEEDS[1:]]
        if name in ("random_forest", "xgboost"):
            m19 = fit_model(name, best, tr_df, y_tr, cols=FEATURES)
            r["f1_with_19_features"] = macro_f1(name, m19, te_df, y_te, FEATURES)
        # Same settings and inputs, only the training data differs.
        m_old = fit_model(name, best, old_tr, old_tr.fault_class.to_numpy())
        y_old = old_te.fault_class.to_numpy()
        r["f1_train_test"] = {"v1_v1": macro_f1(name, m_old, old_te, y_old),
                              "v1_v2": macro_f1(name, m_old, te_df, y_te),
                              "v2_v1": macro_f1(name, model, old_te, y_old),
                              "v2_v2": info["test_f1_macro"]}
        out["models"][name] = r
        print(f"{name:20s} {best}  cv {cv['cv_f1_macro_mean']:.4f}  test {info['test_f1_macro']:.4f}"
              f"  ({time.time() - t0:.0f}s)", flush=True)
    np.savez_compressed(PROBA, episode=te_df.episode, minute=te_df.groupby("episode").cumcount(),
                        y=y_te, **proba)
    RESULTS.write_text(json.dumps(out, indent=2))


def fault_mode(meta: pd.DataFrame) -> pd.Series:
    """Readable sub-type of each run's fault, for the error analysis only."""
    def one(m):
        if m.fault_name == "shading":
            return "shading, light (k < 0.5)" if m.severity < 0.5 else "shading, heavy (k >= 0.5)"
        if m.fault_name == "sensor_fault":
            if m.sub_mode == "G_gain":
                return "sensor, irradiance reads " + ("high" if m.severity > 1 else "low")
            return {"G_frozen": "sensor, irradiance frozen", "T_offset": "sensor, temperature offset",
                    "I_spikes": "sensor, current spikes"}[m.sub_mode]
        if m.fault_name == "degradation":
            return "degradation, " + ("mild (< 8 %)" if m.severity < 0.08 else "8 % or more")
        return m.fault_name.replace("_", " ")
    return meta.set_index("episode").apply(one, axis=1)


def evaluate() -> dict:
    out = json.loads(RESULTS.read_text())
    z = np.load(PROBA)
    ep, y = z["episode"], z["y"]
    preds = {n: z[n].argmax(axis=1) for n in PRETTY}
    boot = bootstrap_f1(ep, y, preds, len(CLASSES))
    mode = pd.Series(ep).map(fault_mode(pd.read_csv(SYN / V2.meta_name))).to_numpy()
    for name, p in preds.items():
        r = out["models"][name]
        r["minute"] = metrics(y, p, CLASSES)
        r["f1_ci95"] = np.percentile(boot[name], [2.5, 97.5]).tolist()
        r["run"] = metrics(*run_vote(ep, y, p), CLASSES)
        r["false_alarm_rate"] = false_alarm_rate(y, p)
        r["delay"] = {"all": detection_delay(ep, y, p)}
        for c in ("shading", "loose_connection", "sensor_fault"):
            k = np.isin(ep, np.unique(ep[y == CLASSES.index(c)]))
            r["delay"][c] = detection_delay(ep[k], y[k], p[k])
        r["confidence"] = confidence_table(y, z[name])
        fault = y != 0
        r["recall_by_fault_type"] = (pd.Series(p == y)[fault].groupby(mode[fault]).mean()).to_dict()
    names = list(PRETTY)
    out["paired_f1_difference"] = {
        f"{a} - {b}": {"mean": float((boot[a] - boot[b]).mean()),
                       "ci95": np.percentile(boot[a] - boot[b], [2.5, 97.5]).tolist()}
        for i, a in enumerate(names) for b in names[:i]}
    out["fault_type_runs"] = pd.Series(mode[y != 0], index=ep[y != 0]).groupby(level=0).first() \
        .value_counts().to_dict()
    RESULTS.write_text(json.dumps(out, indent=2))
    return out


def figures(out: dict) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    models = out["models"]
    for name, r in models.items():
        plot_confusion(r["minute"]["confusion_matrix"], list(CLASSES),
                       f"{PRETTY[name]}, dataset v2 test runs (simulated)", FIG / f"cm_{name}.png")
    apply_style()
    colors = dict(zip(PRETTY, CATEGORICAL))

    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    for i, (name, r) in enumerate(reversed(models.items())):
        lo, hi = r["f1_ci95"]
        ax.plot([lo, hi], [i, i], color=colors[name])
        ax.plot(r["minute"]["f1_macro"], i, "o", ms=9, color=colors[name], mec="white", mew=1.5)
        ax.annotate(f"{r['minute']['f1_macro']:.3f}", (r["minute"]["f1_macro"], i), (0, 9),
                    textcoords="offset points", ha="center", color=INK)
    ax.set_yticks(range(len(models)), [PRETTY[n] for n in reversed(models)])
    ax.set_ylim(-0.5, len(models) - 0.3)
    ax.set_xlabel("Macro F1 per minute (dot) with 95 % interval over test runs (line)")
    ax.set_title("Model comparison, dataset v2 (simulated)")
    ax.grid(axis="y", visible=False)
    fig.savefig(FIG / "model_comparison.png")
    plt.close(fig)

    # Per-class F1: one small panel per class, so each value can be labelled.
    fig, axes = plt.subplots(1, len(CLASSES), figsize=(12, 2.9), sharey=True, sharex=True)
    for ax, c in zip(axes, CLASSES):
        for i, name in enumerate(reversed(models)):
            f = models[name]["minute"]["per_class"][c]["f1-score"]
            ax.barh(i, f, height=0.6, color=colors[name])
            ax.text(f - 0.02, i, f"{f:.2f}", ha="right", va="center", fontsize=9, color=INK,
                    bbox=dict(fc="white", ec="none", pad=1.5))
        ax.set_title(c.replace("_", " "))
        ax.set_xlim(0, 1)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(models)), [PRETTY[n] for n in reversed(models)])
    fig.supxlabel("F1 per minute, dataset v2 test runs (simulated)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "f1_per_class.png")
    plt.close(fig)

    # Three mid-run faults as the sensors see them.
    df = pd.read_csv(SYN / V2.csv_name)
    meta = pd.read_csv(SYN / V2.meta_name).query("onset_minute > 30 and weather != 'cloudy'")
    picks = [("Light shading starts", meta[(meta.fault_name == "shading") & meta.severity.between(0.25, 0.45)]),
             ("Contact becomes loose", meta[meta.fault_name == "loose_connection"]),
             ("Irradiance sensor starts reading high",
              meta[(meta.sub_mode == "G_gain") & meta.severity.between(1.2, 1.6)])]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.2), sharey=True)
    for ax, (title, m) in zip(axes, picks):
        run = m.iloc[0]
        d = df[df.episode == run.episode].reset_index(drop=True)
        ax.plot(d.current / d.current[:20].mean(), color=CATEGORICAL[0], lw=1.6, label="Current")
        ax.plot(d.irradiance / d.irradiance[:20].mean(), color=CATEGORICAL[1], lw=1.6,
                label="Measured irradiance")
        ax.axvline(run.onset_minute, color=INK, lw=1, ls="--", label="Fault starts")
        ax.set_title(title)
        ax.set_xlabel("Minute of run")
    axes[0].set_ylabel("Relative to first 20 min")
    axes[0].legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "mid_run_faults.png")
    plt.close(fig)


def table(header, rows) -> list[str]:
    return ["| " + " | ".join(header) + " |", "| --- " * len(header) + "|",
            *("| " + " | ".join(map(str, r)) + " |" for r in rows), ""]


def write_report(out: dict) -> None:
    M = out["models"]
    pct = lambda x: f"{100 * x:.1f} %"  # noqa: E731
    f3 = lambda x: f"{x:.3f}"           # noqa: E731
    L = ["# Model comparison on dataset v2 (SIMULATED data)", "",
         "Generated by `scripts/compare_models.py`; the discussion is in "
         "`docs/model_comparison_v2.md`. These are not measurements from a physical PV panel.", "",
         f"Training: {out['train_runs']} runs ({out['train_rows']} minutes). Test: "
         f"{out['test_runs']} runs ({out['test_rows']} minutes), the same for every model.", "",
         "## Overall", ""]
    L += table(["Model", "CV macro F1", "Test macro F1", "95 % interval", "Test accuracy",
                "Run accuracy (last 30 min)", "False alarms on healthy minutes"],
               [[PRETTY[n], f"{r['cv']['cv_f1_macro_mean']:.3f} ± {r['cv']['cv_f1_macro_std']:.3f}",
                 f3(r["minute"]["f1_macro"]), f"{r['f1_ci95'][0]:.3f} to {r['f1_ci95'][1]:.3f}",
                 pct(r["minute"]["accuracy"]), pct(r["run"]["accuracy"]), pct(r["false_alarm_rate"])]
                for n, r in M.items()])
    L += ["Best settings and test macro F1 with three random seeds (the first is the reported model):", ""]
    L += table(["Model", "Best settings", "F1 by seed"],
               [[PRETTY[n], f"`{r['cv']['best_params']}`", ", ".join(map(f3, r["f1_by_seed"]))]
                for n, r in M.items()])
    L += ["## Is the difference real?", "",
          "Difference in macro F1 on 2,000 resamples of the test runs. If the interval contains 0, "
          "the test set cannot separate the two models.", ""]
    L += table(["Pair", "Mean difference", "95 % interval"],
               [[" minus ".join(PRETTY[x] for x in k.split(" - ")), f"{d['mean']:+.3f}",
                 f"{d['ci95'][0]:+.3f} to {d['ci95'][1]:+.3f}"]
                for k, d in out["paired_f1_difference"].items()])
    L += ["## F1 per class", ""]
    L += table(["Class", *(PRETTY[n] for n in M)],
               [[c, *(f3(r["minute"]["per_class"][c]["f1-score"]) for r in M.values())] for c in CLASSES])
    L += ["## Recall by type of fault", "", "Share of faulty minutes given the correct class.", ""]
    L += table(["Fault type", "Test runs", *(PRETTY[n] for n in M)],
               [[t, k, *(pct(r["recall_by_fault_type"][t]) for r in M.values())]
                for t, k in sorted(out["fault_type_runs"].items())])
    L += ["## Detection delay for faults that start mid-run", "",
          "An alarm is three consecutive minutes with the correct class, so 2 minutes is the minimum.", ""]
    L += table(["Fault", "Model", "Runs", "Detected", "Median delay (min)", "90th percentile (min)"],
               [[c, PRETTY[n], d["runs"], d["detected"], f"{d['median_delay_min']:.0f}",
                 f"{d['p90_delay_min']:.0f}"]
                for c in ("all", "shading", "loose_connection", "sensor_fault")
                for n, r in M.items() for d in [r["delay"][c]]])
    L += ["## Effect of the new dataset", "",
          "Test macro F1 with the same settings and inputs; only the training data differs. "
          "v2 has twice as many training runs as v1, so this is variety and size together.", ""]
    L += table(["Model", "Train v1, test v1", "Train v1, test v2", "Train v2, test v1", "Train v2, test v2"],
               [[PRETTY[n], *(f3(r["f1_train_test"][k]) for k in ("v1_v1", "v1_v2", "v2_v1", "v2_v2"))]
                for n, r in M.items()])
    L += [f"## Effect of the {len(FEATURES_V2) - len(FEATURES)} new features", ""]
    L += table(["Model", f"{len(FEATURES)} features (v1 set)", f"{len(FEATURES_V2)} features"],
               [[PRETTY[n], f3(M[n]["f1_with_19_features"]), f3(M[n]["minute"]["f1_macro"])]
                for n in ("random_forest", "xgboost")])
    L += ["## Answering \"uncertain\" below a confidence threshold", "",
          "Accuracy on the answered minutes (share of minutes answered).", ""]
    ths = [c["threshold"] for c in M["xgboost"]["confidence"]]
    L += table(["Threshold", *(PRETTY[n] for n in M)],
               [["none" if not t else t, *(f"{pct(r['confidence'][i]['accuracy_when_answered'])} "
                                           f"({pct(r['confidence'][i]['answered'])})" for r in M.values())]
                for i, t in enumerate(ths)])
    L += ["## Confusion matrices (rows = true, columns = predicted, minutes)", ""]
    for n, r in M.items():
        L += [f"**{PRETTY[n]}**", ""] + table(
            ["", *CLASSES], [[f"**{c}**", *row] for c, row in zip(CLASSES, r["minute"]["confusion_matrix"])])
    (MET / "model_comparison_v2.md").write_text("\n".join(L))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--step", choices=("all", "train", "report"), default="all")
    a = ap.parse_args(argv)
    if a.step in ("all", "train"):
        train()
    if a.step in ("all", "report"):
        out = evaluate()
        figures(out)
        write_report(out)
        print(f"wrote {MET / 'model_comparison_v2.md'}")


if __name__ == "__main__":
    main()
