"""PV module parameters for the single-diode model.

Three steps live here:

1. ``ModuleSpec`` holds the datasheet-type values read from config/pv_params.json.
2. ``extract_parameters`` finds the five single-diode parameters (Iph, I0, n, Rs, Rsh)
   at reference conditions (STC: 1000 W/m^2, 25 degC cell temperature).
3. ``SingleDiodeParams.at`` corrects them for any irradiance G and cell temperature T.

Extraction method
-----------------
The ideality factor n is ASSUMED (default 1.3, a common value for crystalline silicon,
e.g. Villalva et al., IEEE Trans. Power Electron. 24(5), 2009). The other four unknowns
are solved from four conditions that every datasheet gives:

    (1) short circuit   I(0)    = Isc
    (2) open circuit    I(Voc)  = 0
    (3) MPP on curve    I(Vmp)  = Imp
    (4) MPP is a peak   dP/dV = 0 at (Vmp, Imp)  <=>  dI/dV = -Imp/Vmp
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
from scipy.optimize import least_squares

from pvfd.config import get_module

# Physical constants (SI)
Q_ELECTRON = 1.602176634e-19   # C
K_BOLTZMANN = 1.380649e-23     # J/K
T_REF_K = 298.15               # 25 degC in kelvin
G_REF = 1000.0                 # W/m^2
DEFAULT_IDEALITY = 1.3


def thermal_voltage(t_cell_k: float) -> float:
    """Vt = kT/q in volts for one cell."""
    return K_BOLTZMANN * t_cell_k / Q_ELECTRON


@dataclass(frozen=True)
class ModuleSpec:
    """Datasheet-type description of a module (SI units)."""
    name: str
    i_sc: float        # A, short-circuit current at STC
    v_oc: float        # V, open-circuit voltage at STC
    i_mp: float        # A, current at MPP at STC
    v_mp: float        # V, voltage at MPP at STC
    n_cells: int       # cells in series
    k_i: float         # A/K, temperature coefficient of Isc
    k_v: float         # V/K, temperature coefficient of Voc (negative)

    @property
    def p_max(self) -> float:
        return self.v_mp * self.i_mp

    @classmethod
    def from_config(cls, name: str | None = None) -> "ModuleSpec":
        m = get_module(name)
        # Config stores coefficients in %/K (as datasheets do); convert to A/K and V/K.
        return cls(
            name=m["name"],
            i_sc=m["i_sc_a"], v_oc=m["v_oc_v"], i_mp=m["i_mp_a"], v_mp=m["v_mp_v"],
            n_cells=int(m["n_cells_series"]),
            k_i=m["k_isc_pct_per_k"] / 100.0 * m["i_sc_a"],
            k_v=m["k_voc_pct_per_k"] / 100.0 * m["v_oc_v"],
        )


@dataclass(frozen=True)
class OperatingParams:
    """Single-diode parameters at one (G, T) operating condition."""
    i_ph: float    # A, photocurrent
    i_0: float     # A, diode saturation current
    a: float       # V, modified ideality factor n*Ns*Vt
    r_s: float     # ohm, series resistance
    r_sh: float    # ohm, shunt resistance


@dataclass(frozen=True)
class SingleDiodeParams:
    """Reference (STC) single-diode parameters plus what is needed to correct them."""
    spec: ModuleSpec
    i_ph_ref: float
    i_0_ref: float
    n: float
    r_s: float
    r_sh: float

    def a(self, t_cell_k: float) -> float:
        return self.n * self.spec.n_cells * thermal_voltage(t_cell_k)

    def at(self, irradiance: float, t_cell_c: float) -> OperatingParams:
        """Correct the reference parameters for irradiance G (W/m^2) and cell temperature (degC).

        Iph(G,T) = (Iph_ref + Ki*dT) * G/Gref          photocurrent ~ photon flux
        I0(T)    = I0_ref * f(T)/f(Tref),  f(T) = (Isc + Ki*dT) / (exp((Voc + Kv*dT)/a(T)) - 1)
                   so that Voc follows the datasheet temperature coefficient Kv.
        Rs, Rsh  : held constant (assumption).
        """
        if not np.isfinite(irradiance) or irradiance < 0:
            raise ValueError(f"irradiance must be >= 0 W/m^2, got {irradiance}")
        if not (-40.0 <= t_cell_c <= 100.0):
            raise ValueError(f"cell temperature {t_cell_c} degC outside -40..100 degC")
        s = self.spec
        t_k = t_cell_c + 273.15
        d_t = t_k - T_REF_K
        a_t = self.a(t_k)

        def f(dt: float, a_val: float) -> float:
            return (s.i_sc + s.k_i * dt) / np.expm1((s.v_oc + s.k_v * dt) / a_val)

        i_0 = self.i_0_ref * f(d_t, a_t) / f(0.0, self.a(T_REF_K))
        i_ph = (self.i_ph_ref + s.k_i * d_t) * irradiance / G_REF
        return OperatingParams(i_ph=i_ph, i_0=i_0, a=a_t, r_s=self.r_s, r_sh=self.r_sh)

    def as_dict(self) -> dict:
        d = asdict(self)
        d["spec"] = asdict(self.spec)
        return d


def _residuals(x: np.ndarray, spec: ModuleSpec, a: float) -> np.ndarray:
    """The four datasheet conditions, scaled to be dimensionless."""
    i_ph, log_i0, r_s, log_rsh = x
    i_0, r_sh = np.exp(log_i0), np.exp(log_rsh)

    def current_eq(v, i):
        return i_ph - i_0 * np.expm1((v + i * r_s) / a) - (v + i * r_s) / r_sh - i

    e1 = current_eq(0.0, spec.i_sc) / spec.i_sc
    e2 = current_eq(spec.v_oc, 0.0) / spec.i_sc
    e3 = current_eq(spec.v_mp, spec.i_mp) / spec.i_sc
    # dI/dV from implicit differentiation: dI/dV = -g / (1 + g*Rs)
    g = i_0 / a * np.exp((spec.v_mp + spec.i_mp * r_s) / a) + 1.0 / r_sh
    di_dv = -g / (1.0 + g * r_s)
    e4 = (di_dv + spec.i_mp / spec.v_mp) * spec.v_mp / spec.i_mp
    return np.array([e1, e2, e3, e4])


def extract_parameters(spec: ModuleSpec, n: float = DEFAULT_IDEALITY) -> SingleDiodeParams:
    """Solve the four datasheet conditions for Iph, I0, Rs, Rsh with n assumed.

    I0 and Rsh span many orders of magnitude, so they are solved as logarithms.
    Raises RuntimeError if no physically valid solution (Rs >= 0, residual < 1e-8) exists.
    """
    a = n * spec.n_cells * thermal_voltage(T_REF_K)
    i0_guess = spec.i_sc / np.expm1(spec.v_oc / a)
    x0 = np.array([spec.i_sc, np.log(i0_guess), 0.1 * spec.v_oc / spec.i_sc / 10, np.log(100 * spec.v_oc / spec.i_sc)])
    lower = [spec.i_sc * 0.99, np.log(1e-15), 0.0, np.log(spec.v_mp / spec.i_mp)]
    upper = [spec.i_sc * 1.05, np.log(1e-3), spec.v_oc / spec.i_sc, np.log(1e7)]
    x0 = np.clip(x0, lower, upper)
    sol = least_squares(_residuals, x0, args=(spec, a), bounds=(lower, upper),
                        xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=10_000)
    worst = float(np.max(np.abs(sol.fun)))
    if not sol.success or worst > 1e-8:
        raise RuntimeError(
            f"parameter extraction failed for '{spec.name}' with n={n}: worst residual {worst:.2e}. "
            "Try another ideality factor or check the datasheet values.")
    i_ph, log_i0, r_s, log_rsh = sol.x
    return SingleDiodeParams(spec=spec, i_ph_ref=float(i_ph), i_0_ref=float(np.exp(log_i0)),
                             n=n, r_s=float(r_s), r_sh=float(np.exp(log_rsh)))


def load_module_params(name: str | None = None, n: float = DEFAULT_IDEALITY) -> SingleDiodeParams:
    """Convenience: read the module from config and extract its parameters."""
    return extract_parameters(ModuleSpec.from_config(name), n=n)
