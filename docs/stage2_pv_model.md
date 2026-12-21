# Stage 2: Single-diode PV model

All results here are **simulated** from a mathematical model of a **generic 20 W, 36-cell module**.
The datasheet values in `config/pv_params.json` are typical placeholder values, not a real product's
specification. Replace them with your panel's datasheet when you choose it.

## 1. Equivalent circuit and equation

A solar cell is a large-area p-n junction. Under light it behaves as:

- a **current source** I_ph: photons create electron-hole pairs, so I_ph is proportional to irradiance G;
- a **diode** in parallel: the junction itself, which diverts current back through the cell as voltage rises;
- a **series resistance** R_s: contacts, fingers, busbars, the semiconductor bulk;
- a **shunt resistance** R_sh: leakage paths across the junction (edges, crystal defects).

Kirchhoff's current law at the node gives, for N_s identical cells in series:

    I = I_ph - I_0 [exp((V + I R_s) / a) - 1] - (V + I R_s) / R_sh,      a = n N_s k T / q

- (V + I R_s) is the voltage across the junction: terminal voltage plus the drop in R_s.
- V_t = kT/q is the thermal voltage, 25.7 mV per cell at 25 °C.
- n (ideality factor) is 1 for an ideal diffusion-current diode and higher when recombination adds current.
- a is the "modified ideality factor" of the whole module, in volts.

## 2. Solving the implicit equation (Newton-Raphson)

I appears on both sides, so we solve f(I) = 0 with

    f(I)  = I_ph - I_0 [exp((V + I R_s)/a) - 1] - (V + I R_s)/R_sh - I
    f'(I) = -(I_0 R_s / a) exp((V + I R_s)/a) - R_s/R_sh - 1

f'(I) < 0 everywhere, so f is strictly decreasing and has exactly **one** root. Newton's update is
I_(k+1) = I_k - f(I_k)/f'(I_k), started at I_0 = I_ph, and it stops when the step is below 1e-12 A.
Safeguards:

- the exponent is capped at 700 to avoid floating-point overflow;
- any point that does not converge is solved by Brent's bracketing method on [-V/R_s, I_ph],
  where f changes sign for V >= 0, so the fallback is guaranteed to find the root;
- negative voltages, negative or non-finite irradiance and cell temperatures outside -40..100 °C
  raise `ValueError`.

V_oc is found separately from I = 0: I_ph = I_0 [exp(V/a) - 1] + V/R_sh (Brent's method).

## 3. Parameter extraction from the datasheet

Five unknowns (I_ph, I_0, n, R_s, R_sh) but only four datasheet conditions at STC:

1. short circuit: I(0) = I_sc
2. open circuit: I(V_oc) = 0
3. MPP lies on the curve: I(V_mp) = I_mp
4. MPP is a power maximum: dP/dV = I + V dI/dV = 0, so dI/dV = -I_mp / V_mp.
   From implicit differentiation, dI/dV = -g / (1 + g R_s), with g = (I_0/a) exp((V + I R_s)/a) + 1/R_sh.

So **n is assumed** (1.3, a common value for crystalline silicon; Villalva et al., IEEE Trans. Power
Electronics, 2009) and the four equations are solved together with SciPy's `least_squares`, with I_0
and R_sh solved as logarithms because they span many orders of magnitude. Results for the placeholder module:

| Parameter | Value | Meaning |
| --- | --- | --- |
| n | 1.3 (assumed) | diode ideality |
| I_ph,ref | 1.2307 A | photocurrent at STC, slightly above I_sc because R_s and R_sh take a little |
| I_0,ref | 1.85e-8 A | dark saturation current of the junction |
| R_s | 0.220 Ω | series losses; controls the slope near V_oc and the fill factor |
| R_sh | 374 Ω | leakage; controls the slope near I_sc |

If no physically valid solution exists (for example n = 1.6 for this module), extraction raises
`RuntimeError` instead of returning wrong parameters. A test checks this.

## 4. Irradiance and temperature corrections

    I_ph(G, T) = (I_ph,ref + K_i ΔT) · G / 1000            ΔT = T - 25 °C
    I_0(T)     = I_0,ref · f(T) / f(25 °C),     f(T) = (I_sc + K_i ΔT) / (exp((V_oc + K_v ΔT)/a(T)) - 1)

- K_i = +0.05 %/K of I_sc and K_v = -0.33 %/K of V_oc (placeholder datasheet coefficients).
- The I_0(T) form (after Villalva et al.) makes V_oc follow the datasheet K_v; a test confirms the
  model's dV_oc/dT is within 5 % of K_v.
- R_s and R_sh are held constant (assumption; some models scale R_sh with 1/G).
- T is the **cell** temperature, which on a sunny day is roughly 20-30 °C above ambient.

## 5. What the results show

Numbers from `reports/metrics/stage2_pv_characteristics.csv`.

**Irradiance** (at 25 °C):
- I_sc is exactly proportional to G (0.246 A at 200 W/m² to 1.230 A at 1000 W/m²), because I_ph is.
- V_oc rises only logarithmically (19.44 V to 21.60 V): from I = 0, V_oc ≈ a ln(I_ph/I_0), so a
  fivefold increase in light adds about a ln 5 = 1.20 V × 1.61 ≈ 1.9 V. The model gives 2.2 V; the
  extra comes from R_sh, which pulls V_oc down more at low light.
- P_mp is therefore nearly proportional to G (3.07 W to 19.98 W).
- Fill factor drops at low light (0.75 to 0.64) because the fixed R_sh leaks a larger share of a smaller current.

**Temperature** (at 1000 W/m²):
- V_oc falls about 0.071 V/K (21.60 V at 25 °C to 20.18 V at 45 °C): I_0 grows steeply with temperature,
  so the diode conducts the photocurrent at a lower voltage.
- I_sc rises slightly (1.230 A to 1.242 A): a smaller band gap absorbs slightly more of the spectrum.
- The voltage loss dominates, so P_mp falls about 0.39 %/K (19.98 W to 18.42 W).

**Consequence for fault detection:** V_mp and P_mp move with both G and T (V_mp from 14.4 V to 18.0 V
across the test grid), so a raw voltage or power reading cannot say whether the panel is healthy. The
fault classifier therefore compares measurements with the model's expected MPP at the measured G and T.

## 6. Validation (tests/test_pv_model.py)

- STC reproduces I_sc, V_oc, V_mp, I_mp and P_max of the datasheet within 1 %.
- Over all 15 (G, T) combinations, the solved current satisfies the equation to < 1e-9 A, and I(V_oc) = 0.
- The calculated MPP equals the maximum of a 5000-point sweep (relative difference < 1e-4).
- I_sc and P_mp increase with G; I_sc is proportional to G.
- V_oc and P_mp decrease and I_sc increases with temperature; dV_oc/dT matches K_v.
- Zero irradiance gives zero power; invalid inputs raise errors.
