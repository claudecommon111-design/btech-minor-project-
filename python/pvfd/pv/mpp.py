"""Maximum power point (MPP) of the single-diode model.

P(V) = V * I(V) is zero at V = 0 and at V = Voc and has a single peak in between
for a single, uniformly illuminated module (no bypass-diode steps). We therefore
maximise P(V) on [0, Voc] with a bounded scalar search (Brent's method), which
finds the peak to within 1 uV without needing dP/dV explicitly.
"""
from __future__ import annotations

from dataclasses import dataclass

from scipy.optimize import minimize_scalar

from pvfd.pv.parameters import OperatingParams
from pvfd.pv.single_diode import current, open_circuit_voltage


@dataclass(frozen=True)
class MPP:
    v_mp: float   # V
    i_mp: float   # A
    p_mp: float   # W


def find_mpp(p: OperatingParams) -> MPP:
    v_oc = open_circuit_voltage(p)
    if v_oc <= 0:
        return MPP(0.0, 0.0, 0.0)
    res = minimize_scalar(lambda v: -v * current(v, p)[0], bounds=(0.0, v_oc),
                          method="bounded", options={"xatol": 1e-6})
    if not res.success:
        raise RuntimeError(f"MPP search did not converge: {res.message}")
    v = float(res.x)
    i = float(current(v, p)[0])
    return MPP(v_mp=v, i_mp=i, p_mp=v * i)
