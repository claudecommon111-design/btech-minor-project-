"""Data loading, validation and feature engineering for the fault classifier.

Every feature is computed from quantities a real monitoring system measures
(V, I, G, Ta) or derives from them; no simulation ground truth or fault
parameter is used. Rolling features look BACKWARDS only (window of past
samples inside one episode), so the classifier could run online.

Feature             Electrical meaning
------------------  -----------------------------------------------------------
voltage, current    Operating point at the MPP. Shading with an active bypass
                    diode removes a whole substring of voltage; degradation and
                    shading cut current.
power               P = V*I, delivered power.
irradiance, temp.   Sensor readings; define what the panel SHOULD produce.
expected_power      MPP power of the healthy single-diode model at the measured
                    G and estimated cell temperature.
power_ratio         P / P_expected: the performance ratio. ~1 normal, ~0.5-0.9
                    shading, 0.8-0.95 degradation, >1 or erratic sensor fault.
v_ratio, i_ratio    V/Vmp_expected and I/Imp_expected: says WHICH quantity is
                    short. Voltage deficit -> bypassed substring or series
                    resistance; current deficit -> shading or degradation.
i_per_g             I / G (A per kW/m^2): current responsivity. Isc is linear
                    in G, so this is flat for a healthy panel and jumps when the
                    irradiance sensor is wrong.
*_roll_mean         10-minute mean: removes noise, shows persistent losses.
*_roll_std          10-minute standard deviation: intermittent contact
                    (loose connection) and current spikes (sensor) are noisy;
                    degradation and normal operation are smooth.
dI_dt, dV_dt, dG_dt One-step change. dG_dt is exactly 0 for a frozen sensor.
G_roll_std          Irradiance variability; 0 for a frozen sensor.

Added for dataset v2 (add_features_v2; still past samples only)
i_ratio_max10/min10 Largest / smallest current ratio of the last 10 minutes. A
                    current-sensor spike leaves a high maximum, an open contact a
                    low minimum, and both stay visible between the events.
*_gap30             Value minus its own 30-minute median. Shows a single spike or
                    dip against the run's normal level, and a step when a fault
                    starts. i_gap30 uses I, G_gap30 uses G: after a step, a jump in
                    G with steady I points to the sensor, a drop in I with steady G
                    points to shading.
*_mean30, *_std30   30-minute versions of the 10-minute statistics: catch rare
                    contact dips and slow losses.
i_ratio_max30/min30 As above over 30 minutes.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = ("episode", "timestamp", "voltage", "current", "power", "irradiance",
                    "temperature", "expected_voltage", "expected_current", "expected_power",
                    "power_ratio", "fault_class", "fault_name", "source")
WINDOW = 10   # samples (minutes)

RAW_FEATURES = ["voltage", "current", "power", "irradiance", "temperature"]
FEATURES = RAW_FEATURES + [
    "expected_power", "power_ratio", "v_ratio", "i_ratio", "i_per_g",
    "power_ratio_roll_mean", "power_ratio_roll_std",
    "current_roll_std", "voltage_roll_std", "i_per_g_roll_std",
    "dI_dt", "dV_dt", "dG_dt", "G_roll_std",
]


LONG_WINDOW = 30   # samples (minutes)
FEATURES_V2 = FEATURES + [
    "i_ratio_max10", "i_ratio_min10", "i_ratio_max30", "i_ratio_min30",
    "i_gap30", "G_gap30", "v_ratio_gap30",
    "power_ratio_mean30", "power_ratio_std30", "v_ratio_mean30", "v_ratio_std30",
    "i_ratio_mean30", "G_std30",
]


def load_dataset(path: Path | str) -> pd.DataFrame:
    """Read the CSV and check its schema and physical ranges."""
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    if df[list(RAW_FEATURES)].isna().any().any():
        raise ValueError(f"{path}: NaN in measured columns")
    if (df[["voltage", "current", "irradiance"]] < 0).any().any():
        raise ValueError(f"{path}: negative voltage, current or irradiance")
    if not df.fault_class.between(0, 4).all():
        raise ValueError(f"{path}: fault_class must be 0-4")
    return df.sort_values(["episode", "timestamp"]).reset_index(drop=True)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with all engineered features (see module docstring)."""
    d = df.copy()
    eps = 1e-6
    d["v_ratio"] = d.voltage / (d.expected_voltage + eps)
    d["i_ratio"] = d.current / (d.expected_current + eps)
    d["i_per_g"] = d.current / (np.maximum(d.irradiance, 1.0) / 1000.0)
    g = d.groupby("episode", sort=False)

    def roll(col, fn):
        r = g[col].rolling(WINDOW, min_periods=1)
        out = getattr(r, fn)().reset_index(level=0, drop=True)
        return out.fillna(0.0)

    d["power_ratio_roll_mean"] = roll("power_ratio", "mean")
    for col in ["power_ratio", "current", "voltage", "i_per_g"]:
        d[f"{col}_roll_std"] = roll(col, "std")
    d["G_roll_std"] = roll("irradiance", "std")
    d["dI_dt"] = g.current.diff().fillna(0.0)
    d["dV_dt"] = g.voltage.diff().fillna(0.0)
    d["dG_dt"] = g.irradiance.diff().fillna(0.0)
    return d


def add_features_v2(df: pd.DataFrame) -> pd.DataFrame:
    """add_features plus the spike and 30-minute features (FEATURES_V2)."""
    d = add_features(df)
    g = d.groupby("episode", sort=False)

    def roll(col, window, fn):
        r = g[col].rolling(window, min_periods=1)
        return getattr(r, fn)().reset_index(level=0, drop=True).fillna(0.0)

    for w in (WINDOW, LONG_WINDOW):
        d[f"i_ratio_max{w}"] = roll("i_ratio", w, "max")
        d[f"i_ratio_min{w}"] = roll("i_ratio", w, "min")
    d["i_gap30"] = d.current - roll("current", LONG_WINDOW, "median")
    d["G_gap30"] = d.irradiance - roll("irradiance", LONG_WINDOW, "median")
    d["v_ratio_gap30"] = d.v_ratio - roll("v_ratio", LONG_WINDOW, "median")
    for col in ("power_ratio", "v_ratio"):
        d[f"{col}_mean30"] = roll(col, LONG_WINDOW, "mean")
        d[f"{col}_std30"] = roll(col, LONG_WINDOW, "std")
    d["i_ratio_mean30"] = roll("i_ratio", LONG_WINDOW, "mean")
    d["G_std30"] = roll("irradiance", LONG_WINDOW, "std")
    return d
