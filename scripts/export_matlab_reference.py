"""Export dataset v2 runs, with every random number that made them, for the MATLAB tests.

MATLAB and NumPy have different random generators, so MATLAB cannot recreate the
dataset from its seed. This script regenerates dataset v2, records the random draws
of each run, and saves some runs as JSON. matlab/tests/run_matlab_tests.m
replays the draws through the MATLAB model and compares the result.

    python scripts/export_matlab_reference.py                   # the committed test file
    python scripts/export_matlab_reference.py --all --out f.json   # all 800 runs (large)
"""
from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

import numpy as np

from pvfd.datagen import generate_dataset as gd
from pvfd.pv.parameters import load_module_params

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "matlab" / "tests" / "reference" / "dataset_v2_runs.json"
OUTPUTS = ["voltage", "current", "irradiance", "temperature",
           "expected_voltage", "expected_current", "power_ratio", "fault_class"]


class RecordingRng:
    """Passes calls on to a NumPy generator and keeps the results in order."""

    def __init__(self, rng):
        self.rng, self.log = rng, []

    def __getattr__(self, name):
        def call(*args, **kwargs):
            out = getattr(self.rng, name)(*args, **kwargs)
            self.log.append(out)
            return out
        return call


def name_draws(label: str, log: list, g_true, ta_true) -> dict:
    """Give the recorded draws of one run the field names used by draw_run.m.
    The order follows make_episode()."""
    it = iter(log)
    d = dict(label=label, g_true=g_true, ta_true=ta_true, system_factor=next(it), onset=0)
    if label in gd.ONSET_CLASSES and next(it) < gd.V2.onset_fraction:
        d["onset"] = next(it)
    d["noise_g"], d["noise_ta"] = next(it), next(it)
    if label == "shading":
        d["k0"], d["k_drift"] = next(it), next(it)
        d["edge_minutes"] = next(it) if d["onset"] else 1
    elif label == "loose_connection":
        d["r_fraction"] = next(it)
        p_dip = next(it)
        d["dips"] = next(it) < p_dip
        d["dip_factor"] = next(it)
    elif label == "degradation":
        d["loss_i"], d["loss_v"] = next(it), next(it)
    elif label == "sensor_fault":
        d["mode"] = str(next(it))
        if d["mode"] == "G_frozen":
            d["stuck_minute"] = 0 if d["onset"] else next(it)
        elif d["mode"] == "G_gain":
            next(it), next(it)                       # the two candidate gains
            d["gain"] = next(it)
        elif d["mode"] == "T_offset":
            sign = next(it)
            d["offset"] = sign * next(it)
        else:
            u = next(it)
            d["spikes"] = u < next(it)
    d["noise_v"], d["noise_i"] = next(it), next(it)
    if d.get("mode") == "I_spikes":
        d["spike_gain"] = next(it)
    return d


def record_runs() -> list[dict]:
    cfg = gd.V2
    rng = np.random.default_rng(cfg.seed)
    table = gd.MPPTable(load_module_params())
    labels = [c for c in gd.CLASSES for _ in range(cfg.episodes_per_class)]
    rng.shuffle(labels)
    weather = {}
    for name in ("irradiance_profile", "ambient_profile"):   # keep the true weather, too
        def capture(*args, _f=getattr(gd, name), _name=name):
            rec = args[-1]
            weather[_name] = _f(*args)
            rec.log.clear()                                   # weather draws are not needed
            return weather[_name]
        setattr(gd, name, capture)
    runs = []
    for ep, label in enumerate(labels):
        rec = RecordingRng(rng)
        data = gd.make_episode(label, ep, table, rec, cfg=cfg).data
        draws = name_draws(label, rec.log, weather["irradiance_profile"], weather["ambient_profile"])
        runs.append(dict(episode=ep, draws=draws, expected={c: data[c].to_numpy() for c in OUTPUTS}))
    return runs


def select(runs: list[dict]) -> list[dict]:
    """First run of every class, sensor-fault mode and shading outcome, constant and mid-run."""
    chosen = {}
    for r in runs:
        d = r["draws"]
        key = (d["label"], d.get("mode"), d.get("k0", 0) > 0.5, d["onset"] > 0)
        chosen.setdefault(key, r)
    return sorted(chosen.values(), key=lambda r: r["episode"])


def to_json(x):
    if isinstance(x, np.ndarray):
        return x.astype(int).tolist() if x.dtype.kind in "biu" else [float(f"{v:.12g}") for v in x]
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError(type(x))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--all", action="store_true", help="export all 800 runs")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    a = ap.parse_args(argv)
    if a.all and a.out == DEFAULT_OUT:
        ap.error("--all needs --out, so that the small committed file is not overwritten")
    runs = record_runs()
    if not a.all:
        runs = select(runs)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(dict(config=dataclasses.asdict(gd.V2), runs=runs), default=to_json))
    print(f"wrote {len(runs)} runs to {a.out}")


if __name__ == "__main__":
    main()
