# Fault models used for the simulated dataset

> This page gives the v1 ranges. Dataset v2 uses the same equations with milder faults, more weather
> types and faults that start mid-run: see [`model_comparison_v2.md`](model_comparison_v2.md), section 1.

**Every row in `data/synthetic/pv_fault_dataset.csv` is simulated** (`source = simulated`).
Nothing here was measured on a physical panel. Classifier results on this data show that the
pipeline can separate the faults *as modelled below*; they are an upper bound for real data.

## How one episode is built

| Step | What | Equation / value |
| --- | --- | --- |
| 1 | Weather (clear, cloudy, ramp), 120 samples at 1 per minute | `scenarios.py` |
| 2 | Cell temperature (NOCT model) | Tc = Ta + (NOCT − 20)/800 · G |
| 3 | Healthy operating point = MPP of the Stage 2 single-diode model at (G, Tc) | lookup table, bilinear interpolation |
| 4 | System factor per episode (soiling, mismatch, tracking losses) | current × U(0.95, 1.03) |
| 5 | Fault model of the class (below) | |
| 6 | Sensor noise | 1 % on V, I, G; 0.3 °C on Ta |
| 7 | Expected power from **measured** G and Ta only | P_exp = Vmp·Imp(G_meas, Tc_est) |

Module: `active_module` in `config/pv_params.json` (generic 20 W, 36 cells, placeholder values).

## Classes

| Class | Name | Physical model | Signature in the data |
| --- | --- | --- | --- |
| 0 | normal | Healthy MPP × system factor | P/P_exp ≈ 0.95–1.03, smooth |
| 1 | shading | Shaded cells get (1−k)·G, k ~ U(0.2, 0.8) with slow drift. With 2 bypass diodes the charge controller settles on the higher peak: current-limited (I × (1−k)) if 1−k ≥ 0.5, otherwise the shaded substring is bypassed (V × 0.5). Irradiance sensor is not shaded. | Large power deficit; either V or I falls, not both |
| 2 | loose_connection | Contact resistance R = U(0.02, 0.08) · Vmp/Imp, V drop I·R. Intermittent contact on 5–15 % of samples: I × U(0.2, 0.7), V moves halfway towards Voc. | Voltage deficit plus sudden current dips (high rolling std) |
| 3 | degradation | Current loss U(5, 20) %, voltage loss U(1, 4) %, constant | Moderate, smooth, persistent deficit |
| 4 | sensor_fault | Panel healthy; one of: irradiance sensor frozen, irradiance gain error ×U(0.55, 0.75) or ×U(1.3, 1.6), ambient temperature offset ±U(15, 30) °C, current-sensor spikes ×U(1.6, 3.0) on 5–15 % of samples | Ratio > 1, or dG/dt = 0, or isolated spikes |

## Assumptions and limitations

| ID | Assumption | Consequence |
| --- | --- | --- |
| F-01 | The charge controller holds the panel at the true MPP (healthy) or the higher local peak (shading). | Tracking oscillation around the MPP is not in the data. |
| F-02 | A 36-cell module has 2 bypass diodes (18 cells each). | Bypassed substring halves the voltage. |
| F-03 | Fault severities are drawn from the ranges above; real severities may be milder. | Mild faults (< 5 % loss) are harder than this dataset suggests. |
| F-04 | One fault per episode, fixed for the whole episode. | No combined faults. In v2 a fault can start mid-run, but it does not end within the run. |
| F-05 | An irradiance gain error above 1 makes a healthy panel look like it lost power. | This overlaps with degradation and is the hardest case by design. |
| F-06 | Gaussian sensor noise, no ADC quantisation, no time lag between pyranometer and panel. | Real data will be noisier. |
