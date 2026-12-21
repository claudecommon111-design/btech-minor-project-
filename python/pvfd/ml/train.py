"""Random Forest and XGBoost training with episode-grouped splitting.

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
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from xgboost import XGBClassifier

SEED = 42

PARAM_GRIDS = {
    "random_forest": {"max_depth": [None, 16], "min_samples_leaf": [1, 5],
                      "max_features": ["sqrt", 0.5]},
    "xgboost": {"max_depth": [4, 6], "learning_rate": [0.05, 0.15],
                "n_estimators": [200, 400]},
}


def make_model(name: str):
    if name == "random_forest":
        return RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=SEED)
    if name == "xgboost":
        return XGBClassifier(objective="multi:softprob", eval_metric="mlogloss",
                             subsample=0.9, colsample_bytree=0.9, tree_method="hist",
                             n_jobs=-1, random_state=SEED)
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
