"""Stages 4-5: fault dataset generator and classifier pipeline."""
import numpy as np
import pytest

from pvfd.datagen.generate_dataset import CLASSES, generate
from pvfd.ml.preprocessing import FEATURES, add_features
from pvfd.ml.train import split_by_episode, tune_and_fit


@pytest.fixture(scope="module")
def small():
    data, meta = generate(episodes_per_class=8, seed=1)
    return data, meta


def test_schema_and_balance(small):
    data, meta = small
    assert (data.source == "simulated").all()
    assert data.groupby("fault_class").episode.nunique().tolist() == [8] * 5
    assert len(meta) == 40
    assert not data.isna().any().any()


def test_generation_is_reproducible():
    a, _ = generate(episodes_per_class=2, seed=7)
    b, _ = generate(episodes_per_class=2, seed=7)
    assert a.equals(b)


def test_normal_class_matches_model(small):
    data, _ = small
    ratio = data[data.fault_name == "normal"].power_ratio
    assert 0.9 < ratio.median() < 1.05


def test_faults_reduce_power_as_modelled(small):
    data, _ = small
    med = data.groupby("fault_name").power_ratio.median()
    assert med["shading"] < med["degradation"] < med["normal"]


def test_features_are_finite_and_episode_local(small):
    data, _ = small
    d = add_features(data)
    assert np.isfinite(d[FEATURES].to_numpy()).all()
    first = d.groupby("episode").head(1)
    assert (first[["dI_dt", "dV_dt", "dG_dt"]] == 0).all().all()   # no carry-over between episodes


def test_split_has_no_episode_leak(small):
    data, _ = small
    tr, te = split_by_episode(data)
    assert set(data.episode.iloc[tr]).isdisjoint(data.episode.iloc[te])
    assert data.fault_class.iloc[te].nunique() == len(CLASSES)


def test_classifier_beats_chance(small):
    data, _ = small
    d = add_features(data)
    tr, te = split_by_episode(d)
    model, _ = tune_and_fit("random_forest", d[FEATURES].iloc[tr], d.fault_class.iloc[tr].to_numpy(),
                            d.episode.iloc[tr].to_numpy(), cv_folds=3, tune=False)
    acc = (model.predict(d[FEATURES].iloc[te]) == d.fault_class.iloc[te].to_numpy()).mean()
    assert acc > 0.5    # chance is 0.2
