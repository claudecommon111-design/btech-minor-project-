"""Five-class synthetic PV fault dataset generator (SIMULATED data).

Pipeline for one episode (120 samples, 1 per minute):

1. Weather: true irradiance G and ambient temperature Ta (scenarios.py).
2. Cell temperature from the NOCT model  Tc = Ta + (NOCT - 20)/800 * G.
3. Healthy operating point = MPP of the Stage 2 single-diode model at (G, Tc),
   i.e. we assume the charge controller holds the panel at its MPP. The MPP is read from a
   pre-computed (G, Tc) lookup table with bilinear interpolation.
4. A per-episode "system factor" (0.95-1.03) multiplies the power of every
   class, standing in for soiling, mismatch and tracking losses. Without it a
   normal panel would match the model perfectly, which no real panel does.
5. The fault model for the episode's class is applied (see FAULT MODELS).
6. Sensor noise: 1 % on V, I and G, 0.3 degC on Ta.
7. expected_power is computed ONLY from the measured G and Ta (never from the
   true values), exactly as a real monitoring system would have to do it.

FAULT MODELS (all assumptions are logged in docs/fault_models.md)
------------------------------------------------------------------
shading           Shaded cells receive (1-k) of G. With bypass diodes the module
                  either stays current-limited (I x (1-k), V ~ unchanged) or the
                  shaded substring is bypassed (V x (1 - 1/n_sub), I ~ healthy);
                  the controller settles on whichever peak is higher. The irradiance
                  sensor is NOT shaded, so it still reads the full G.
loose_connection  Extra series contact resistance R: terminal V drops by I*R.
                  Intermittent contact: on 5-15 % of samples the current
                  collapses to 20-70 % and the voltage rises towards Voc.
degradation       Ageing (EVA browning, cracks, PID): steady current loss of
                  5-20 % and voltage loss of 1-4 %. No extra noise.
sensor_fault      The PV module is healthy; one sensor is wrong: irradiance
                  sensor frozen, irradiance gain error, temperature offset, or
                  current-sensor spikes.

Output schema (data/synthetic/pv_fault_dataset.csv), one row per minute:
    episode, timestamp, voltage [V], current [A], power [W], irradiance [W/m^2],
    temperature [degC ambient], expected_voltage [V], expected_current [A],
    expected_power [W], power_ratio [-],
    fault_class [0-4], fault_name, source ("simulated")
Fault parameters (severity, sub-mode, weather) go to run_metadata.csv and must
never be used as features.

TWO DATASET VERSIONS (same PV model, classes and CSV columns; see DatasetConfig)
------------------------------------------------------------------------------
v1   400 runs, three weather types, fault present for the whole run.
v2   800 runs, five weather types, milder faults included, and half of the
     shading / loose-connection / sensor-fault runs start healthy and develop
     the fault part-way. Rows before the onset are labelled "normal", so the
     label is per minute. Files: pv_fault_dataset_v2.csv, run_metadata_v2.csv.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator

from pvfd.config import REPO_ROOT, get_module
from pvfd.datagen.scenarios import (WEATHER_TYPES, WEATHER_TYPES_V2, ambient_profile,
                                    irradiance_profile)
from pvfd.pv.mpp import find_mpp
from pvfd.pv.parameters import SingleDiodeParams, load_module_params
from pvfd.pv.single_diode import open_circuit_voltage

CLASSES = ("normal", "shading", "loose_connection", "degradation", "sensor_fault")
CLASS_ID = {name: i for i, name in enumerate(CLASSES)}
SAMPLES_PER_EPISODE = 120
N_BYPASS_SUBSTRINGS = 2          # typical 36-cell module: 2 bypass diodes (assumption F-02)
DEFAULT_OUT = REPO_ROOT / "data" / "synthetic" / "pv_fault_dataset.csv"


@dataclass(frozen=True)
class DatasetConfig:
    """Everything that differs between dataset versions. Ranges are (low, high)
    of a uniform distribution."""
    name: str
    episodes_per_class: int
    seed: int
    csv_name: str
    meta_name: str
    weather: tuple[str, ...]
    shading_k: tuple[float, float]            # fraction of light lost by the shaded cells
    contact_r: tuple[float, float]            # contact resistance / (Vmp/Imp)
    dip_prob: tuple[float, float]             # share of minutes with an open contact
    degradation_i: tuple[float, float]        # current loss
    gain_low: tuple[float, float]             # irradiance sensor reads low
    gain_high: tuple[float, float]            # irradiance sensor reads high
    t_offset: tuple[float, float]             # degC, either sign
    spike_prob: tuple[float, float]
    spike_gain: tuple[float, float]
    onset_fraction: float = 0.0               # share of runs whose fault starts mid-run
    onset_minute: tuple[int, int] = (20, 91)  # [low, high) start minute of those faults
    shading_edge: tuple[int, int] = (3, 11)   # [low, high) minutes for a shadow to move in


V1 = DatasetConfig(
    name="v1", episodes_per_class=80, seed=42,
    csv_name="pv_fault_dataset.csv", meta_name="run_metadata.csv", weather=WEATHER_TYPES,
    shading_k=(0.2, 0.8), contact_r=(0.02, 0.08), dip_prob=(0.05, 0.15),
    degradation_i=(0.05, 0.20), gain_low=(0.55, 0.75), gain_high=(1.3, 1.6),
    t_offset=(15, 30), spike_prob=(0.05, 0.15), spike_gain=(1.6, 3.0))
V2 = DatasetConfig(
    name="v2", episodes_per_class=160, seed=2027,
    csv_name="pv_fault_dataset_v2.csv", meta_name="run_metadata_v2.csv",
    weather=WEATHER_TYPES_V2,
    shading_k=(0.1, 0.8), contact_r=(0.01, 0.08), dip_prob=(0.03, 0.15),
    degradation_i=(0.03, 0.20), gain_low=(0.55, 0.85), gain_high=(1.15, 1.6),
    t_offset=(10, 30), spike_prob=(0.03, 0.15), spike_gain=(1.3, 3.0),
    onset_fraction=0.5)
CONFIGS = {c.name: c for c in (V1, V2)}
ONSET_CLASSES = ("shading", "loose_connection", "sensor_fault")   # ageing takes years


class MPPTable:
    """Vmp, Imp, Voc of the single-diode model on a (G, Tc) grid."""

    def __init__(self, model: SingleDiodeParams,
                 g_grid=np.arange(25.0, 1251.0, 25.0), t_grid=np.arange(-10.0, 96.0, 5.0)):
        vmp = np.empty((len(g_grid), len(t_grid)))
        imp, voc = np.empty_like(vmp), np.empty_like(vmp)
        for a, g in enumerate(g_grid):
            for b, t in enumerate(t_grid):
                p = model.at(float(g), float(t))
                m = find_mpp(p)
                vmp[a, b], imp[a, b], voc[a, b] = m.v_mp, m.i_mp, open_circuit_voltage(p)
        kw = dict(bounds_error=False, fill_value=None)
        self._v = RegularGridInterpolator((g_grid, t_grid), vmp, **kw)
        self._i = RegularGridInterpolator((g_grid, t_grid), imp, **kw)
        self._voc = RegularGridInterpolator((g_grid, t_grid), voc, **kw)
        self.noct = float(get_module(model.spec.name)["noct_c"])   # degC
        self.r_ref = model.spec.v_mp / model.spec.i_mp      # Vmp/Imp at STC, ohm

    def cell_temperature(self, g, ta):
        return ta + (self.noct - 20.0) / 800.0 * g

    def __call__(self, g, ta):
        """Return (Vmp, Imp, Voc) arrays for irradiance g and ambient temperature ta."""
        pts = np.column_stack([np.asarray(g, float), self.cell_temperature(np.asarray(g, float), ta)])
        return (np.clip(self._v(pts), 0, None), np.clip(self._i(pts), 0, None),
                np.clip(self._voc(pts), 0, None))


@dataclass
class Episode:
    data: pd.DataFrame
    meta: dict


def make_episode(label: str, ep_id: int, table: MPPTable, rng: np.random.Generator,
                 n: int = SAMPLES_PER_EPISODE, start=pd.Timestamp("2026-06-01 10:00"),
                 cfg: DatasetConfig = V1) -> Episode:
    if label not in CLASS_ID:
        raise ValueError(f"unknown class '{label}'")
    weather = str(rng.choice(cfg.weather))
    g_true = irradiance_profile(n, weather, rng)
    ta_true = ambient_profile(n, rng)
    v, i, voc = table(g_true, ta_true)
    system_factor = rng.uniform(0.95, 1.03)
    i = i * system_factor
    meta = dict(episode=ep_id, fault_name=label, weather=weather,
                system_factor=round(system_factor, 4), sub_mode="", severity=np.nan)

    # Fault start. v1 draws nothing here, so its random stream (and CSV) is unchanged.
    onset = 0
    if cfg.onset_fraction > 0:
        if label in ONSET_CLASSES and rng.random() < cfg.onset_fraction:
            onset = int(rng.integers(*cfg.onset_minute))
        meta["onset_minute"] = np.nan if label == "normal" else onset
    active = np.arange(n) >= onset            # minutes on which the fault is present
    v_ok, i_ok = v, i                         # healthy operating point

    g_meas = g_true * (1 + rng.normal(0, 0.01, n))
    ta_meas = ta_true + rng.normal(0, 0.3, n)
    spikes = np.zeros(n, bool)

    if label == "shading":
        k = np.clip(rng.uniform(*cfg.shading_k) + np.linspace(0, rng.uniform(-0.1, 0.1), n), 0.05, 0.95)
        severity = float(k[active].mean())
        if onset:                             # the shadow edge moves in over a few minutes
            k = k * np.clip((np.arange(n) - onset + 1) / rng.integers(*cfg.shading_edge), 0, 1)
        current_limited = (1 - k) >= (1 - 1 / N_BYPASS_SUBSTRINGS)
        v = np.where(current_limited, v * 1.01, v * (1 - 1 / N_BYPASS_SUBSTRINGS))
        i = np.where(current_limited, i * (1 - k), i * 0.98)
        meta.update(severity=round(severity, 3),
                    sub_mode=f"current_limited_frac={current_limited[active].mean():.2f}")
    elif label == "loose_connection":
        r = rng.uniform(*cfg.contact_r) * table.r_ref
        v = v - i * r
        p_dip = rng.uniform(*cfg.dip_prob)
        dips = rng.random(n) < p_dip
        f = rng.uniform(0.2, 0.7, n)
        v = np.where(dips, v + (voc - v) * (1 - f) * 0.5, v)
        i = np.where(dips, i * f, i)
        meta.update(severity=round(r, 4), sub_mode=f"dip_prob={p_dip:.3f}")
    elif label == "degradation":
        d_i, d_v = rng.uniform(*cfg.degradation_i), rng.uniform(0.01, 0.04)
        i, v = i * (1 - d_i), v * (1 - d_v)
        meta.update(severity=round(d_i, 4), sub_mode=f"dV={d_v:.3f}")
    elif label == "sensor_fault":
        mode = str(rng.choice(["G_frozen", "G_gain", "T_offset", "I_spikes"]))
        if mode == "G_frozen":
            # v1: stuck at one of the first readings; mid-run: at the last good reading
            stuck = g_meas[onset - 1] if onset else g_meas[rng.integers(0, 10)]
            g_meas = np.where(active, stuck, g_meas)
        elif mode == "G_gain":
            gain = rng.choice([rng.uniform(*cfg.gain_low), rng.uniform(*cfg.gain_high)])
            g_meas = np.where(active, g_meas * gain, g_meas)
            meta["severity"] = round(float(gain), 3)
        elif mode == "T_offset":
            off = rng.choice([-1, 1]) * rng.uniform(*cfg.t_offset)
            ta_meas = np.where(active, ta_meas + off, ta_meas)
            meta["severity"] = round(float(off), 2)
        else:
            spikes = (rng.random(n) < rng.uniform(*cfg.spike_prob)) & active
        meta["sub_mode"] = mode

    v, i = np.where(active, v, v_ok), np.where(active, i, i_ok)
    names = np.where(active, label, "normal")

    v_meas = np.clip(v * (1 + rng.normal(0, 0.01, n)), 0, None)
    i_meas = np.clip(i * (1 + rng.normal(0, 0.01, n)), 0, None)
    i_meas = np.where(spikes, i_meas * rng.uniform(*cfg.spike_gain, n), i_meas)
    g_meas = np.clip(g_meas, 0, None)

    ve, ie, _ = table(g_meas, ta_meas)        # expected MPP from SENSOR readings only
    p_exp = ve * ie
    p = v_meas * i_meas
    day = start + pd.Timedelta(days=ep_id)
    df = pd.DataFrame(dict(
        episode=ep_id,
        timestamp=pd.date_range(day, periods=n, freq="min").strftime("%Y-%m-%d %H:%M:%S"),
        voltage=v_meas, current=i_meas, power=p, irradiance=g_meas, temperature=ta_meas,
        expected_voltage=ve, expected_current=ie,
        expected_power=p_exp, power_ratio=p / np.maximum(p_exp, 1e-6),
        fault_class=[CLASS_ID[c] for c in names], fault_name=names, source="simulated"))
    return Episode(df, meta)


def generate(episodes_per_class: int | None = None, seed: int | None = None,
             model: SingleDiodeParams | None = None,
             cfg: DatasetConfig = V1) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate one dataset version; returns (timeseries, run_metadata).

    Runs are balanced over the classes. In v2 the ROWS are not: minutes before a
    mid-run fault are normal, so "normal" is the largest class."""
    episodes_per_class = cfg.episodes_per_class if episodes_per_class is None else episodes_per_class
    seed = cfg.seed if seed is None else seed
    if episodes_per_class < 1:
        raise ValueError("episodes_per_class must be >= 1")
    rng = np.random.default_rng(seed)
    table = MPPTable(model or load_module_params())
    frames, metas = [], []
    labels = [c for c in CLASSES for _ in range(episodes_per_class)]
    rng.shuffle(labels)                        # episode id carries no class information
    for ep_id, label in enumerate(labels):
        e = make_episode(label, ep_id, table, rng, cfg=cfg)
        frames.append(e.data)
        metas.append(e.meta | {"seed": seed})
    data = pd.concat(frames, ignore_index=True).round(
        {"voltage": 3, "current": 4, "power": 3, "irradiance": 2, "temperature": 2,
         "expected_voltage": 3, "expected_current": 4, "expected_power": 3, "power_ratio": 4})
    return data, pd.DataFrame(metas)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--version", choices=sorted(CONFIGS), default="v1")
    ap.add_argument("--episodes-per-class", type=int, help="default: set by the version")
    ap.add_argument("--seed", type=int, help="default: set by the version")
    ap.add_argument("--out", type=Path, help="default: data/synthetic/<version file>")
    a = ap.parse_args(argv)
    cfg = CONFIGS[a.version]
    out = a.out or DEFAULT_OUT.with_name(cfg.csv_name)
    data, meta = generate(a.episodes_per_class, a.seed, cfg=cfg)
    out.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(out, index=False)
    meta.to_csv(out.with_name(cfg.meta_name), index=False)
    print(f"wrote {len(data)} rows ({data.episode.nunique()} episodes) to {out}")
    print(data.fault_name.value_counts().to_string())


if __name__ == "__main__":
    main()
