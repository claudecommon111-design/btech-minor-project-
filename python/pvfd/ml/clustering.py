"""PCA + K-Means clustering of the fault features (unsupervised).

Fitting uses the features only. Clusters have no names, so scoring them as a
classifier needs a cluster -> class mapping; that step uses the TRAINING labels.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def make_clusterer(k: int, variance: float | None = 0.95, seed: int = 42):
    """Standardise -> PCA keeping `variance` of the variance -> K-Means.
    variance=None leaves PCA out. Standardising matters: both PCA and K-Means use
    squared distances, so irradiance (hundreds of W/m^2) would drown the ratios."""
    steps = [StandardScaler()]
    if variance is not None:
        steps.append(PCA(n_components=variance, svd_solver="full"))
    return make_pipeline(*steps, KMeans(n_clusters=k, n_init=10, random_state=seed))


def cluster_class_table(clusters, y, k: int, n_classes: int) -> np.ndarray:
    """Counts of rows, one line per cluster, one column per true class."""
    t = np.zeros((k, n_classes), int)
    np.add.at(t, (clusters, y), 1)
    return t


def map_majority(table: np.ndarray) -> np.ndarray:
    """Each cluster takes its most common class. Several clusters may share a class,
    and a class may get no cluster."""
    return table.argmax(axis=1)


def map_one_to_one(table: np.ndarray) -> np.ndarray:
    """Best pairing with every class used once (needs as many clusters as classes).
    Counts are divided by class size so that the larger normal class does not decide."""
    if table.shape[0] != table.shape[1]:
        raise ValueError("one-to-one mapping needs as many clusters as classes")
    rows, cols = linear_sum_assignment(-table / np.maximum(table.sum(axis=0), 1))
    return cols[np.argsort(rows)]
