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
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator

from pvfd.config import REPO_ROOT, get_module
from pvfd.datagen.scenarios import WEATHER_TYPES, ambient_profile, irradiance_profile
from pvfd.pv.mpp import find_mpp
from pvfd.pv.parameters import SingleDiodeParams, load_module_params
from pvfd.pv.single_diode import open_circuit_voltage

CLASSES = ("normal", "shading", "loose_connection", "degradation", "sensor_fault")
CLASS_ID = {name: i for i, name in enumerate(CLASSES)}
SAMPLES_PER_EPISODE = 120
N_BYPASS_SUBSTRINGS = 2          # typical 36-cell module: 2 bypass diodes (assumption F-02)
DEFAULT_OUT = REPO_ROOT / "data" / "synthetic" / "pv_fault_dataset.csv"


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
                 n: int = SAMPLES_PER_EPISODE, start=pd.Timestamp("2026-06-01 10:00")) -> Episode:
    if label not in CLASS_ID:
        raise ValueError(f"unknown class '{label}'")
    weather = str(rng.choice(WEATHER_TYPES))
    g_true = irradiance_profile(n, weather, rng)
    ta_true = ambient_profile(n, rng)
    v, i, voc = table(g_true, ta_true)
    system_factor = rng.uniform(0.95, 1.03)
    i = i * system_factor
    meta = dict(episode=ep_id, fault_name=label, weather=weather,
                system_factor=round(system_factor, 4), sub_mode="", severity=np.nan)

    g_meas = g_true * (1 + rng.normal(0, 0.01, n))
    ta_meas = ta_true + rng.normal(0, 0.3, n)
    spikes = np.zeros(n, bool)

    if label == "shading":
        k = np.clip(rng.uniform(0.2, 0.8) + np.linspace(0, rng.uniform(-0.1, 0.1), n), 0.05, 0.95)
        current_limited = (1 - k) >= (1 - 1 / N_BYPASS_SUBSTRINGS)
        v = np.where(current_limited, v * 1.01, v * (1 - 1 / N_BYPASS_SUBSTRINGS))
        i = np.where(current_limited, i * (1 - k), i * 0.98)
        meta.update(severity=round(float(k.mean()), 3),
                    sub_mode=f"current_limited_frac={current_limited.mean():.2f}")
    elif label == "loose_connection":
        r = rng.uniform(0.02, 0.08) * table.r_ref
        v = v - i * r
        p_dip = rng.uniform(0.05, 0.15)
        dips = rng.random(n) < p_dip
        f = rng.uniform(0.2, 0.7, n)
        v = np.where(dips, v + (voc - v) * (1 - f) * 0.5, v)
        i = np.where(dips, i * f, i)
        meta.update(severity=round(r, 4), sub_mode=f"dip_prob={p_dip:.3f}")
    elif label == "degradation":
        d_i, d_v = rng.uniform(0.05, 0.20), rng.uniform(0.01, 0.04)
        i, v = i * (1 - d_i), v * (1 - d_v)
        meta.update(severity=round(d_i, 4), sub_mode=f"dV={d_v:.3f}")
    elif label == "sensor_fault":
        mode = str(rng.choice(["G_frozen", "G_gain", "T_offset", "I_spikes"]))
        if mode == "G_frozen":
            g_meas = np.full(n, g_meas[rng.integers(0, 10)])
        elif mode == "G_gain":
            gain = rng.choice([rng.uniform(0.55, 0.75), rng.uniform(1.3, 1.6)])
            g_meas = g_meas * gain
            meta["severity"] = round(float(gain), 3)
        elif mode == "T_offset":
            off = rng.choice([-1, 1]) * rng.uniform(15, 30)
            ta_meas = ta_meas + off
            meta["severity"] = round(float(off), 2)
        else:
            spikes = rng.random(n) < rng.uniform(0.05, 0.15)
        meta["sub_mode"] = mode

    v_meas = np.clip(v * (1 + rng.normal(0, 0.01, n)), 0, None)
    i_meas = np.clip(i * (1 + rng.normal(0, 0.01, n)), 0, None)
    i_meas = np.where(spikes, i_meas * rng.uniform(1.6, 3.0, n), i_meas)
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
        fault_class=CLASS_ID[label], fault_name=label, source="simulated"))
    return Episode(df, meta)


def generate(episodes_per_class: int = 80, seed: int = 42,
             model: SingleDiodeParams | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate the balanced dataset; returns (timeseries, run_metadata)."""
    if episodes_per_class < 1:
        raise ValueError("episodes_per_class must be >= 1")
    rng = np.random.default_rng(seed)
    table = MPPTable(model or load_module_params())
    frames, metas = [], []
    labels = [c for c in CLASSES for _ in range(episodes_per_class)]
    rng.shuffle(labels)                        # episode id carries no class information
    for ep_id, label in enumerate(labels):
        e = make_episode(label, ep_id, table, rng)
        frames.append(e.data)
        metas.append(e.meta | {"seed": seed})
    data = pd.concat(frames, ignore_index=True).round(
        {"voltage": 3, "current": 4, "power": 3, "irradiance": 2, "temperature": 2,
         "expected_voltage": 3, "expected_current": 4, "expected_power": 3, "power_ratio": 4})
    return data, pd.DataFrame(metas)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--episodes-per-class", type=int, default=80)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    a = ap.parse_args(argv)
    data, meta = generate(a.episodes_per_class, a.seed)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(a.out, index=False)
    meta.to_csv(a.out.with_name("run_metadata.csv"), index=False)
    print(f"wrote {len(data)} rows ({data.episode.nunique()} episodes) to {a.out}")
    print(data.fault_name.value_counts().to_string())


if __name__ == "__main__":
    main()
