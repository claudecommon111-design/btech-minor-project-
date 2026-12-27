"""PCA + K-Means on dataset v2, compared with the trained models.

Run after scripts/compare_models.py (it reads the models' saved test predictions):
    python scripts/cluster_analysis.py

Clusters are fitted on the 600 training runs without labels. The training labels then
name the clusters, and the 200 test runs used for the other models give the score.

Writes reports/metrics/clustering_v2.json, clustering_v2.md and
reports/figures/v2/pca_clusters.png, cluster_contents.png. SIMULATED DATA ONLY.
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from compare_models import FIG, MET, PRETTY, PROBA, f3, load, pct, table
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score

from pvfd.datagen.generate_dataset import CLASSES, V2
from pvfd.ml.clustering import (cluster_class_table, make_clusterer, map_majority,
                                map_one_to_one)
from pvfd.ml.evaluate import bootstrap_f1, false_alarm_rate, metrics, run_vote
from pvfd.ml.preprocessing import FEATURES_V2
from pvfd.ml.train import SEED, run_folds
from pvfd.plotting import CATEGORICAL, INK_2, apply_style

K = len(CLASSES)
SWEEP = (2, 3, 4, 5, 6, 8, 10, 15, 20, 30)


def score(ep, y, pred) -> dict:
    m = metrics(y, pred, CLASSES)
    return {"f1_macro": m["f1_macro"], "accuracy": m["accuracy"],
            "run_accuracy": metrics(*run_vote(ep, y, pred), CLASSES)["accuracy"],
            "false_alarm_rate": false_alarm_rate(y, pred),
            "f1_per_class": {c: m["per_class"][c]["f1-score"] for c in CLASSES}}


def main() -> None:
    df, _ = load(V2)
    tr, te = run_folds(df, 4)[0]
    X, X_te = df[FEATURES_V2].iloc[tr], df[FEATURES_V2].iloc[te]
    y, y_te = df.fault_class.to_numpy()[tr], df.fault_class.to_numpy()[te]
    ep = df.episode.to_numpy()[te]
    z = np.load(PROBA)
    if not (np.array_equal(z["episode"], ep) and np.array_equal(z["y"], y_te)):
        raise SystemExit("test runs differ from compare_models.py; run that script again")

    out = {"data_source": "simulated", "k": K, "clusterings": {}, "sweep": []}
    preds, tables = {}, {}
    for key, variance in (("pca_kmeans", 0.95), ("kmeans", None)):
        model = make_clusterer(K, variance).fit(X)
        c, c_te = model.predict(X), model.predict(X_te)
        t = cluster_class_table(c, y, K, K)
        r = {"train_table": t.tolist(),
             "ari": adjusted_rand_score(y_te, c_te), "nmi": normalized_mutual_info_score(y_te, c_te)}
        for how, fn in (("majority", map_majority), ("one_to_one", map_one_to_one)):
            names = fn(t)
            p = names[c_te]
            r[how] = {"cluster_class": [CLASSES[i] for i in names], **score(ep, y_te, p)}
            preds[f"{key}_{how}"] = p
        out["clusterings"][key] = r
        tables[key] = t
        if variance is not None:
            pca, pca_model, c_pca_te = model[1], model, c_te
            out["pca"] = {"components": int(pca.n_components_),
                          "explained": pca.explained_variance_ratio_.tolist(),
                          "top_features": [[FEATURES_V2[i] for i in np.argsort(-np.abs(v))[:5]]
                                           for v in pca.components_[:2]]}

    # Number of clusters: silhouette needs no labels; the F1 column is only a check.
    Z, Z_te = pca_model[:-1].transform(X), pca_model[:-1].transform(X_te)
    sample = np.random.default_rng(SEED).choice(len(Z), 10_000, replace=False)
    for k in SWEEP:
        km = make_clusterer(k)[-1].fit(Z)
        names = map_majority(cluster_class_table(km.labels_, y, k, K))
        out["sweep"].append({"k": k, "silhouette": float(silhouette_score(Z[sample], km.labels_[sample])),
                             "f1_macro": score(ep, y_te, names[km.predict(Z_te)])["f1_macro"]})

    out["trained_models"] = {}
    for n in PRETTY:
        p = z[n].argmax(axis=1)
        out["trained_models"][n] = {**score(ep, y_te, p), "ari": adjusted_rand_score(y_te, p),
                                    "nmi": normalized_mutual_info_score(y_te, p)}
        preds[n] = p
    boot = bootstrap_f1(ep, y_te, preds, K)
    out["f1_ci95"] = {n: np.percentile(b, [2.5, 97.5]).tolist() for n, b in boot.items()}
    (MET / "clustering_v2.json").write_text(json.dumps(out, indent=2))
    figures(out, Z_te, y_te, c_pca_te, tables["pca_kmeans"])
    write_report(out)
    print((MET / "clustering_v2.md").read_text())


def figures(out, Z, y, c, t) -> None:
    apply_style()
    # Five classes in one scatter are not separable by colour, so one panel per class.
    ev = out["pca"]["explained"]
    lim = [np.percentile(Z[:, i], [0.5, 99.5]) for i in (0, 1)]
    rng = np.random.default_rng(SEED)
    fig, axes = plt.subplots(2, K, figsize=(12.5, 5.6), sharex=True, sharey=True)
    for row, (labels, title, color) in enumerate((
            (y, lambda i: CLASSES[i].replace("_", " "), CATEGORICAL[0]),
            (c, lambda i: f"cluster {i + 1}", CATEGORICAL[1]))):
        for i, ax in enumerate(axes[row]):
            grey = rng.choice(len(Z), 3000, replace=False)
            idx = np.flatnonzero(labels == i)
            idx = rng.choice(idx, min(1200, len(idx)), replace=False)
            ax.scatter(*Z[grey, :2].T, s=3, color="#dddddd", lw=0, rasterized=True)
            ax.scatter(*Z[idx, :2].T, s=4, color=color, lw=0, rasterized=True)
            ax.set_title(title(i))
            ax.set_xlim(*lim[0])
            ax.set_ylim(*lim[1])
            ax.grid(False)
    axes[0, 0].set_ylabel("True class\nPC2")
    axes[1, 0].set_ylabel("K-Means cluster\nPC2")
    fig.supxlabel(f"PC1 ({100 * ev[0]:.0f} % of variance; PC2: {100 * ev[1]:.0f} %). "
                  "Grey: all test minutes (simulated)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "pca_clusters.png")
    plt.close(fig)

    share = t / t.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.imshow(share, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for i in range(K):
        for j in range(K):
            ax.text(j, i, f"{100 * share[i, j]:.0f} %", ha="center", va="center",
                    color="white" if share[i, j] > 0.6 else "#191919")
    ax.set_xticks(range(K), [n.replace("_", " ") for n in CLASSES])
    ax.set_yticks(range(K), [f"cluster {i + 1}  ({n:,} min)" for i, n in enumerate(t.sum(axis=1))])
    ax.tick_params(colors=INK_2)
    ax.grid(False)
    ax.set_title("What each PCA + K-Means cluster contains (training runs, simulated)")
    fig.savefig(FIG / "cluster_contents.png")
    plt.close(fig)


def write_report(out: dict) -> None:
    pca, C = out["pca"], out["clusterings"]
    L = ["# PCA + K-Means on dataset v2 (SIMULATED data)", "",
         "Generated by `scripts/cluster_analysis.py`. Discussion: `docs/clustering_v2.md`.", "",
         f"PCA keeps {pca['components']} of {len(FEATURES_V2)} components for 95 % of the variance. "
         f"PC1 holds {pct(pca['explained'][0])} and PC2 {pct(pca['explained'][1])}.", ""]
    L += table(["Component", "Largest weights"],
               [[f"PC{i + 1}", ", ".join(f"`{f}`" for f in fs)] for i, fs in enumerate(pca["top_features"])])
    L += ["## Comparison on the 200 test runs", ""]
    rows = []
    for key, label in (("pca_kmeans", "PCA + K-Means"), ("kmeans", "K-Means, no PCA")):
        for how, text in (("majority", "majority mapping"), ("one_to_one", "one-to-one mapping")):
            rows.append((f"{label}, {text}", C[key][how], C[key], f"{key}_{how}"))
    rows += [(PRETTY[n], r, r, n) for n, r in out["trained_models"].items()]
    L += table(["Method", "Macro F1", "95 % interval", "Accuracy per minute", "Accuracy per run",
                "False alarms", "ARI", "NMI"],
               [[label, f3(r["f1_macro"]), "{:.3f} to {:.3f}".format(*out["f1_ci95"][k]),
                 pct(r["accuracy"]), pct(r["run_accuracy"]), pct(r["false_alarm_rate"]),
                 f3(g["ari"]), f3(g["nmi"])] for label, r, g, k in rows])
    L += ["ARI and NMI compare the groups with the true classes without naming them: "
          "1 is a perfect match, and about 0 is chance.", "", "## F1 per class", ""]
    L += table(["Method", *CLASSES], [[label, *(f3(r["f1_per_class"][c]) for c in CLASSES)]
                                      for label, r, _, _ in rows])
    L += ["## Contents of each cluster (PCA + K-Means, training minutes)", ""]
    r = C["pca_kmeans"]
    L += table(["Cluster", *CLASSES, "Majority name", "One-to-one name"],
               [[i + 1, *row, r["majority"]["cluster_class"][i], r["one_to_one"]["cluster_class"][i]]
                for i, row in enumerate(r["train_table"])])
    L += ["## Number of clusters (after PCA)", ""]
    L += table(["k", "Silhouette (no labels)", "Test macro F1, majority mapping"],
               [[s["k"], f3(s["silhouette"]), f3(s["f1_macro"])] for s in out["sweep"]])
    (MET / "clustering_v2.md").write_text("\n".join(L))


if __name__ == "__main__":
    main()
