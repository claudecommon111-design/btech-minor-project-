"""Dataset v2, its features and splits, the evaluation helpers and the 1D-CNN."""
import hashlib

import numpy as np
import pandas as pd
import pytest

from pvfd.config import REPO_ROOT
from pvfd.datagen.generate_dataset import CLASS_ID, V2, generate
from pvfd.ml.evaluate import (bootstrap_f1, confidence_table, detection_delay, false_alarm_rate,
                              run_vote)
from pvfd.ml.preprocessing import FEATURES_V2, add_features_v2
from pvfd.ml.train import run_classes, run_folds


@pytest.fixture(scope="module")
def v2():
    data, meta = generate(episodes_per_class=16, seed=3, cfg=V2)
    return add_features_v2(data), meta


def test_v1_dataset_is_unchanged(tmp_path):
    data, _ = generate()
    data.to_csv(tmp_path / "v1.csv", index=False)
    old = REPO_ROOT / "data" / "synthetic" / "pv_fault_dataset.csv"
    digest = [hashlib.sha256(p.read_bytes()).hexdigest() for p in (tmp_path / "v1.csv", old)]
    assert digest[0] == digest[1]


def test_v2_has_the_v1_columns():
    v1, _ = generate(episodes_per_class=1, seed=1)
    new, _ = generate(episodes_per_class=1, seed=1, cfg=V2)
    assert list(v1.columns) == list(new.columns)
    assert (new.source == "simulated").all()


def test_labels_switch_once_at_the_onset(v2):
    data, meta = v2
    for m in meta.itertuples():
        y = data.fault_class[data.episode == m.episode].to_numpy()
        if m.fault_name == "normal":
            assert (y == 0).all()
        else:
            onset = int(m.onset_minute)
            assert (y[:onset] == 0).all() and (y[onset:] == CLASS_ID[m.fault_name]).all()
    onsets = meta.groupby("fault_name").onset_minute.max()
    assert onsets["degradation"] == 0          # ageing never starts within two hours
    assert (onsets[["shading", "loose_connection", "sensor_fault"]] > 0).all()


def test_minutes_before_the_onset_are_healthy(v2):
    data, _ = v2
    healthy = data[data.fault_class == 0]
    assert healthy.power_ratio.between(0.85, 1.15).all()


def test_v2_features_finite_and_causal(v2):
    data, _ = v2
    assert np.isfinite(data[FEATURES_V2].to_numpy()).all()
    # Cutting off the future must not change the past.
    base = [c for c in data.columns if c not in FEATURES_V2 or c in (
        "voltage", "current", "power", "irradiance", "temperature", "expected_power", "power_ratio")]
    one = data[data.episode == 0]
    cut = add_features_v2(one[base].iloc[:50])
    pd.testing.assert_frame_equal(cut[FEATURES_V2], one[FEATURES_V2].iloc[:50])


def test_run_folds_keep_runs_whole_and_balanced(v2):
    data, _ = v2
    seen = []
    for tr, te in run_folds(data, 4):
        a, b = set(data.episode.iloc[tr]), set(data.episode.iloc[te])
        assert a.isdisjoint(b) and len(a | b) == 80
        assert run_classes(data.iloc[te]).value_counts().tolist() == [4] * 5
        seen += b
    assert len(seen) == len(set(seen)) == 80


def test_detection_delay_and_run_vote():
    y = np.array([0] * 10 + [1] * 20)
    p = y.copy()
    p[10:15] = 0                               # five minutes late
    p[3] = 2                                   # one false alarm before the fault
    ep = np.zeros(30, int)
    d = detection_delay(ep, y, p)
    assert (d["runs"], d["detected"], d["median_delay_min"]) == (1, 1, 7.0)   # 5 late + 2 to confirm
    assert detection_delay(ep, y, np.zeros(30, int))["detected"] == 0
    assert detection_delay(ep, np.ones(30, int), p)["runs"] == 0              # not a mid-run fault
    assert false_alarm_rate(y, p) == pytest.approx(0.1)
    t, v = run_vote(ep, y, p, last=10)
    assert t.tolist() == v.tolist() == [1]


def test_confidence_table():
    proba = np.array([[0.9, 0.1], [0.45, 0.55], [0.2, 0.8]])
    rows = confidence_table(np.array([0, 0, 1]), proba, thresholds=(0.0, 0.7))
    assert rows[0]["accuracy_when_answered"] == pytest.approx(2 / 3)
    assert rows[1] == {"threshold": 0.7, "answered": pytest.approx(2 / 3), "accuracy_when_answered": 1.0}


def test_bootstrap_brackets_the_score():
    rng = np.random.default_rng(0)
    ep, y = np.repeat(np.arange(50), 20), np.repeat(rng.integers(0, 3, 50), 20)
    p = np.where(rng.random(1000) < 0.8, y, rng.integers(0, 3, 1000))
    b = bootstrap_f1(ep, y, {"good": p, "perfect": y}, 3, n_boot=200)
    assert b["perfect"].min() == 1.0
    assert 0.75 < b["good"].mean() < 0.95 and b["good"].std() > 0


# --- 1D-CNN (skipped if PyTorch is not installed) ---

def test_cnn_windows_are_causal_and_stay_inside_a_run(v2):
    pytest.importorskip("torch")
    from pvfd.ml.cnn import CHANNELS, WINDOW, make_windows
    data = v2[0]
    d = data[data.episode < 2].reset_index(drop=True)
    X = make_windows(d, np.zeros(len(CHANNELS)), np.full(len(CHANNELS), 1000.0))
    assert X.shape == (240, len(CHANNELS) + 1, WINDOW)
    v = d.voltage.to_numpy() / 1000
    np.testing.assert_allclose(X[60, 0], v[31:61], rtol=1e-5)
    # First minute of run 1: only itself is visible, everything before is masked.
    assert X[120, -1].tolist() == [0.0] * (WINDOW - 1) + [1.0]
    assert X[120, 0, -1] == pytest.approx(v[120]) and (X[120, :, :-1] == 0).all()


def test_cnn_learns_and_survives_save_and_load(v2, tmp_path):
    pytest.importorskip("torch")
    from pvfd.ml.cnn import CNN1D
    data, _ = v2
    tr, te = run_folds(data, 4)[0]
    y = data.fault_class.to_numpy()
    m = CNN1D(filters=8, epochs=6).fit(data.iloc[tr], y[tr])
    assert (m.predict(data.iloc[te]) == y[te]).mean() > 0.6
    m.save(tmp_path / "m.pt")
    again = CNN1D.load(tmp_path / "m.pt")
    np.testing.assert_allclose(again.predict_proba(data.iloc[te]), m.predict_proba(data.iloc[te]), rtol=1e-5)
