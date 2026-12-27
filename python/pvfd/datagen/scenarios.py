"""Irradiance and ambient-temperature scenario profiles (one episode each).

An *episode* is one continuous 2-hour window sampled once per minute. Three
weather types are used so that every fault class is seen under steady sun,
passing clouds and a morning ramp; otherwise a classifier could learn the
weather instead of the fault. Dataset v2 adds an afternoon decline and an
overcast sky.

All values are simulated. Units: irradiance W/m^2 (plane of array), ambient
temperature degC.
"""
from __future__ import annotations

import numpy as np

WEATHER_TYPES = ("clear", "cloudy", "ramp")                      # dataset v1
WEATHER_TYPES_V2 = WEATHER_TYPES + ("afternoon", "overcast")     # dataset v2
G_MIN, G_MAX = 50.0, 1200.0


def irradiance_profile(n: int, kind: str, rng: np.random.Generator) -> np.ndarray:
    """True plane-of-array irradiance for one episode (W/m^2)."""
    if kind not in WEATHER_TYPES_V2:
        raise ValueError(f"unknown weather type '{kind}', expected one of {WEATHER_TYPES_V2}")
    t = np.linspace(0.0, 1.0, n)
    peak = rng.uniform(450.0, 1050.0)
    if kind == "clear":
        g = peak * (0.85 + 0.15 * np.sin(np.pi * t))
    elif kind == "cloudy":
        # Clouds cut irradiance by 30-70 %; a 5-minute moving average gives the
        # finite edge time of a cloud shadow.
        cut = rng.uniform(0.3, 0.7)
        dark = rng.random(n) < 0.08
        g = peak * (1.0 - cut * dark)
        g = np.convolve(np.pad(g, (4, 0), mode="edge"), np.ones(5) / 5, mode="valid")
    elif kind == "ramp":
        g = np.linspace(rng.uniform(200.0, 500.0), peak, n)
    elif kind == "afternoon":
        g = np.linspace(peak, rng.uniform(200.0, 500.0), n)
    else:
        # Overcast: mostly diffuse light, low level with slow (tens of minutes) drift.
        swing = 0.2 * np.sin(2 * np.pi * (rng.uniform(1.0, 3.0) * t + rng.uniform()))
        g = rng.uniform(180.0, 400.0) * (1.0 + swing)
    return np.clip(g + rng.normal(0.0, 8.0, n), G_MIN, G_MAX)


def ambient_profile(n: int, rng: np.random.Generator) -> np.ndarray:
    """Ambient temperature for one episode (degC): Delhi-like 18-42 degC range,
    slow drift of up to +/-2 degC over the episode plus small noise."""
    base = rng.uniform(18.0, 42.0)
    drift = np.linspace(0.0, rng.uniform(-2.0, 2.0), n)
    return base + drift + rng.normal(0.0, 0.2, n)
