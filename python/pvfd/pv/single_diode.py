"""Single-diode PV model: solve the implicit current equation.

    I = Iph - I0 * [exp((V + I*Rs)/a) - 1] - (V + I*Rs)/Rsh,     a = n*Ns*kT/q

I appears on both sides, so it is solved numerically. We write it as f(I) = 0:

    f(I)  = Iph - I0*[exp((V + I*Rs)/a) - 1] - (V + I*Rs)/Rsh - I
    f'(I) = -I0*Rs/a * exp((V + I*Rs)/a) - Rs/Rsh - 1        (always < 0)

Because f'(I) < 0, f is strictly decreasing, so there is exactly one solution.
Newton-Raphson  I_{k+1} = I_k - f(I_k)/f'(I_k)  converges in a few iterations.
Any point that does not converge falls back to Brent's bracketing method on
[-V/Rs, Iph], where f changes sign for V >= 0, so the fallback cannot fail.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

from pvfd.pv.parameters import OperatingParams

_EXP_CAP = 700.0     # exp(700) ~ 1e304, just below float64 overflow
NEWTON_TOL_A = 1e-12
NEWTON_MAX_ITER = 100


def _f(i, v, p: OperatingParams):
    x = np.minimum((v + i * p.r_s) / p.a, _EXP_CAP)
    return p.i_ph - p.i_0 * np.expm1(x) - (v + i * p.r_s) / p.r_sh - i


def _df(i, v, p: OperatingParams):
    x = np.minimum((v + i * p.r_s) / p.a, _EXP_CAP)
    return -p.i_0 * p.r_s / p.a * np.exp(x) - p.r_s / p.r_sh - 1.0


def current(voltage, p: OperatingParams) -> np.ndarray:
    """Module current (A) at terminal voltage(s) (V) for operating parameters p.

    Valid for V >= 0 (generator region). Raises ValueError for negative or non-finite
    voltages; raises RuntimeError if a point cannot be solved (should not happen).
    """
    v = np.atleast_1d(np.asarray(voltage, dtype=float))
    if not np.all(np.isfinite(v)) or np.any(v < 0):
        raise ValueError("voltage must be finite and >= 0 V")

    i = np.full_like(v, p.i_ph)              # start at the photocurrent
    converged = np.zeros(v.shape, dtype=bool)
    for _ in range(NEWTON_MAX_ITER):
        step = _f(i, v, p) / _df(i, v, p)
        i = np.where(converged, i, i - step)
        converged |= np.abs(step) < NEWTON_TOL_A
        if converged.all():
            break

    bad = ~converged | ~np.isfinite(i)
    for k in np.flatnonzero(bad):            # robust fallback, point by point
        lo, hi = -v[k] / p.r_s if p.r_s > 0 else -1e3, max(p.i_ph, 0.0)
        try:
            i[k] = brentq(_f, lo, hi, args=(v[k], p), xtol=NEWTON_TOL_A)
        except ValueError as exc:
            raise RuntimeError(f"could not solve I at V={v[k]:.4f} V") from exc
    return i


def open_circuit_voltage(p: OperatingParams) -> float:
    """Voc (V): the voltage where I = 0, i.e. Iph = I0*[exp(V/a) - 1] + V/Rsh."""
    if p.i_ph <= 0:
        return 0.0

    def g(v):
        return p.i_ph - p.i_0 * np.expm1(v / p.a) - v / p.r_sh

    v_hi = p.a * np.log1p(p.i_ph / p.i_0)   # diode alone carries Iph here, so g(v_hi) < 0
    return float(brentq(g, 0.0, v_hi, xtol=1e-12))


def short_circuit_current(p: OperatingParams) -> float:
    """Isc (A) = I(V = 0)."""
    return float(current(0.0, p)[0])


@dataclass(frozen=True)
class IVCurve:
    voltage: np.ndarray   # V
    current: np.ndarray   # A
    power: np.ndarray     # W

    @property
    def v_oc(self) -> float:
        return float(self.voltage[-1])

    @property
    def i_sc(self) -> float:
        return float(self.current[0])


def iv_curve(p: OperatingParams, n_points: int = 400) -> IVCurve:
    """Sweep V from 0 to Voc and compute I and P = V*I."""
    v = np.linspace(0.0, open_circuit_voltage(p), n_points)
    i = np.maximum(current(v, p), 0.0)       # clip -1e-15 rounding at Voc
    return IVCurve(voltage=v, current=i, power=v * i)
