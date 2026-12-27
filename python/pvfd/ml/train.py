"""Tabular model training (Random Forest, XGBoost, logistic regression) with
episode-grouped splitting.

Why group by episode: the 120 samples of one episode share the same weather,
fault severity and noise realisation, and the rolling features overlap. A
random row split would put near-identical rows in both train and test and
inflate the score (data leakage). We therefore hold out whole episodes for
testing and use GroupKFold inside the training set for tuning.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

SEED = 42

PARAM_GRIDS = {
    "random_forest": {"max_depth": [None, 16], "min_samples_leaf": [1, 5],
                      "max_features": ["sqrt", 0.5]},
    "xgboost": {"max_depth": [4, 6], "learning_rate": [0.05, 0.15],
                "n_estimators": [200, 400]},
    "logistic_regression": {"logisticregression__C": [0.1, 1.0, 10.0]},
}


def make_model(name: str, seed: int = SEED):
    if name == "random_forest":
        return RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=seed)
    if name == "xgboost":
        return XGBClassifier(objective="multi:softprob", eval_metric="mlogloss",
                             subsample=0.9, colsample_bytree=0.9, tree_method="hist",
                             n_jobs=-1, random_state=seed)
    if name == "logistic_regression":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    raise ValueError(f"unknown model '{name}'")


def split_by_episode(df: pd.DataFrame, test_fraction: float = 0.25, seed: int = SEED):
    """Return (train_idx, test_idx), holding out whole episodes, stratified by class."""
    n_splits = round(1 / test_fraction)
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    tr, te = next(sgkf.split(df, df.fault_class, groups=df.episode))
    assert set(df.episode.iloc[tr]).isdisjoint(df.episode.iloc[te]), "episode leak"
    return tr, te


def tune_and_fit(name: str, X: pd.DataFrame, y: np.ndarray, groups: np.ndarray,
                 cv_folds: int = 5, tune: bool = True):
    """Grid-search hyperparameters with grouped CV (macro F1), refit on all of X.

    Returns (fitted_model, cv_summary dict)."""
    cv = StratifiedGroupKFold(n_splits=cv_folds, shuffle=True, random_state=SEED)
    grid = PARAM_GRIDS[name] if tune else {}
    search = GridSearchCV(make_model(name), {k: v for k, v in grid.items()} or [{}],
                          scoring="f1_macro", cv=cv, n_jobs=1, refit=True)
    search.fit(X, y, groups=groups)
    best = search.best_index_
    res = search.cv_results_
    summary = {"best_params": search.best_params_,
               "cv_f1_macro_mean": float(res["mean_test_score"][best]),
               "cv_f1_macro_std": float(res["std_test_score"][best]),
               "cv_folds": cv_folds, "grid_size": len(res["params"])}
    return search.best_estimator_, summary


# --- Dataset v2: labels can change inside a run, so splits are made on runs ---

def run_classes(df: pd.DataFrame) -> pd.Series:
    """Class of each run, indexed by episode: its fault, or 0 if it never has one."""
    return df.groupby("episode").fault_class.max()


def run_folds(df: pd.DataFrame, n_splits: int, seed: int = SEED):
    """Row-index (train, test) folds of whole runs, stratified by the run's class."""
    runs = run_classes(df)
    ep = df.episode.to_numpy()
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return [(np.flatnonzero(np.isin(ep, runs.index[a])), np.flatnonzero(np.isin(ep, runs.index[b])))
            for a, b in skf.split(runs, runs)]


def fit_weighted(model, X, y):
    """Fit with balanced class weights: in v2 "normal" has about twice the rows of
    each fault class, and without weights the models would favour it."""
    w = compute_sample_weight("balanced", y)
    key = "logisticregression__sample_weight" if hasattr(model, "steps") else "sample_weight"
    return model.fit(X, y, **{key: w})


def tune_on_folds(name: str, X: pd.DataFrame, y: np.ndarray, folds, seed: int = SEED):
    """Grid search over PARAM_GRIDS on fixed folds (macro F1), then refit on all of X.

    The forest is tuned with 100 trees to save time and refitted with 300; more
    trees only reduce variance, so the ranking of the other settings carries over.
    Returns (fitted_model, cv_summary dict)."""
    from sklearn.metrics import f1_score
    from sklearn.model_selection import ParameterGrid

    results = []
    for params in ParameterGrid(PARAM_GRIDS[name]):
        scores = []
        for a, b in folds:
            m = make_model(name, seed).set_params(**params)
            if name == "random_forest":
                m.set_params(n_estimators=100)
            fit_weighted(m, X.iloc[a], y[a])
            scores.append(f1_score(y[b], m.predict(X.iloc[b]), average="macro"))
        results.append((float(np.mean(scores)), float(np.std(scores)), params))
    mean, std, params = max(results, key=lambda r: r[0])
    model = fit_weighted(make_model(name, seed).set_params(**params), X, y)
    return model, {"best_params": params, "cv_f1_macro_mean": mean, "cv_f1_macro_std": std,
                   "cv_folds": len(folds), "grid_size": len(results)}
