"""PCA + K-Means helpers."""
import numpy as np
import pandas as pd
import pytest

from pvfd.ml.clustering import (cluster_class_table, make_clusterer, map_majority,
                                map_one_to_one)


def test_separate_groups_are_recovered():
    rng = np.random.default_rng(0)
    y = np.repeat([0, 1, 2], 100)
    centres = np.array([[0, 0, 0, 0], [900, 0, 5, 0], [0, 90, 0, 5]])   # very different units
    X = pd.DataFrame(centres[y] + rng.normal(0, 0.1, (300, 4)))
    for variance in (0.95, None):
        c = make_clusterer(3, variance).fit(X).predict(X)
        table = cluster_class_table(c, y, 3, 3)
        assert (map_majority(table)[c] == y).all()
        assert (map_one_to_one(table)[c] == y).all()


def test_mappings_differ_when_one_class_dominates():
    table = np.array([[90, 5], [80, 40]])      # both clusters are mostly class 0
    assert map_majority(table).tolist() == [0, 0]
    assert map_one_to_one(table).tolist() == [0, 1]
    with pytest.raises(ValueError):
        map_one_to_one(np.ones((3, 2)))
