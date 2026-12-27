# MATLAB simulation of the panel and its faults

The MATLAB code in `matlab/` simulates the same 20 W panel and the same five conditions as
dataset v2. **Everything here is simulated**; nothing was measured on a real panel. MPPT control is not
part of this step: as in the dataset, the panel is assumed to sit at its maximum power point.

## 1. How to run it (MATLAB R2021a)

Open MATLAB, set the current folder to `matlab/`, and type:

```matlab
check_env                       % lists your toolboxes
addpath tests
run_matlab_tests                % should end with RESULT: PASS
run_pv_simulation               % figures, tables and 800 simulated runs

addpath simulink                % needs Simulink
build_simulink_model            % builds, runs and checks pv_fault_model.slx (shading)
build_simulink_model('degradation')
```

The first two need base MATLAB only. The Simulink model uses standard Simulink blocks, not Simscape.

**What has been run.** The MATLAB files were tested in GNU Octave 8.4, a free program that runs
MATLAB code, because no MATLAB was available where they were written. They have not been run in R2021a yet.
`build_simulink_model.m` **has not been run in Simulink**: only its wiring and equations were checked,
with a small stand-in for the Simulink functions. The script checks itself against the
MATLAB version and prints PASS or FAIL.

## 2. The electrical model

**Healthy panel.** The single-diode equation, derived in [`stage2_pv_model.md`](stage2_pv_model.md):

    I = Iph - I0 [exp((V + I Rs)/a) - 1] - (V + I Rs)/Rsh

`pv_current.m` solves it with Newton-Raphson. Two steps are done differently from the Python version, so
they are an independent check of it:

- *Parameter extraction.* For a given Rs, the three conditions I(0) = Isc, I(Voc) = 0 and I(Vmp) = Imp are
  linear in Iph, I0 and 1/Rsh. A 3 x 3 system gives them exactly, and `fzero` finds the one
  Rs that also makes dP/dV = 0 at the maximum power point.
- *Maximum power point.* With the junction voltage u = V + I Rs as the variable, I(u) and V(u) = u - I(u) Rs are
  both explicit, so the maximum is the root of dP/du = V' I + V I'.

**Faults in the circuit** (`fault_iv_curve.m`). The parts of the panel are in series, so they share one
current: sweep the current and add up the voltages.

| Fault | Change in the circuit | Why |
| --- | --- | --- |
| Shading | One of two 18-cell substrings gets (1-k) of the light. A bypass diode clamps each substring at -0.5 V | Photocurrent follows light. When the string current exceeds what the shaded half can carry, its diode conducts, which gives a second power peak |
| Loose connection | Extra series resistance R | A poor contact drops V = I R; the photocurrent is unchanged |
| Degradation | Photocurrent reduced, plus a small extra series drop | Browning blocks light; corrosion and cracks add resistance |
| Sensor fault | None | The panel is healthy, only the reading is wrong |

![Fault curves](../reports/figures/matlab/fault_curves.png)

**Two-hour runs** (`simulate_run.m`), one sample per minute:

    weather -> healthy maximum power point -> panel_fault.m -> sensor_readings.m -> expected power

`panel_fault.m` and `sensor_readings.m` hold the fault equations of dataset v2. The Simulink model loads the same
two files into its MATLAB Function blocks, so the equations exist in one place only.

![Example runs](../reports/figures/matlab/example_runs.png)

## 3. Does it match the dataset?

**Row by row: yes.** NumPy and MATLAB have different random generators, so MATLAB cannot recreate the dataset
from its seed. Instead, `scripts/export_matlab_reference.py` records the random numbers of the Python runs and
the MATLAB model replays them. Replaying all 800 runs (96,000 rows) reproduces every column within
3e-7 (volts, amperes, W/m² or °C) and every label. The repository holds 16 of these runs, covering each class and sensor-fault type,
for `run_matlab_tests`.

**New random runs: same behaviour.** 800 new MATLAB runs have the same ranges as dataset v2
(5 % point, median, 95 % point of measured/expected power):

| Class | Dataset v2 | MATLAB |
| --- | --- | --- |
| Normal | 0.94, 0.99, 1.04 | 0.94, 0.99, 1.04 |
| Shading | 0.47, 0.51, 0.85 | 0.47, 0.56, 0.90 |
| Loose connection | 0.51, 0.96, 1.01 | 0.48, 0.96, 1.01 |
| Degradation | 0.77, 0.85, 0.94 | 0.78, 0.86, 0.95 |
| Sensor fault | 0.68, 0.99, 1.71 | 0.69, 0.99, 1.74 |

The small gaps are chance: each set has only 160 runs per class. Runs made in MATLAB itself will differ
slightly again, because Octave's random numbers are different too.

**The trained classifier accepts them.** The XGBoost model trained on dataset v2 scores macro F1 **0.943**
(accuracy 94.9 %) on these 800 runs, against 0.963 on its own 200 test runs. Table:
[`matlab_xgboost_score.txt`](../reports/metrics/matlab_xgboost_score.txt).

![Comparison](../reports/figures/matlab/dataset_comparison.png)

## 4. Are the dataset's equations good physics?

The dataset uses short equations for the faults ("V stays, I falls by k"). `circuit_check.m` compares them
with the maximum power point of the full circuit at 800 W/m² and 45 °C cell temperature
([table](../reports/metrics/matlab_circuit_check.csv)):

| Fault | Difference between equation and circuit (share of healthy Vmp or Imp) | Verdict |
| --- | --- | --- |
| Shading | V within 0.03, I within 0.03. Both switch to the bypassed state between 50 and 55 % light loss | Good |
| Loose connection, steady | V within 0.011, I within 0.011 | Good |
| Degradation | V within 0.003, I within 0.012 | Good |
| Loose connection, contact partly open | Current is prescribed. **Voltage rise is about half of what the circuit gives**: 3 to 9 % instead of 13 to 20 % | Too small |

![Shading check](../reports/figures/matlab/shading_check.png)

The last row is a real weakness of dataset v2. When the contact opens partly, the panel moves along its own I-V
curve towards Voc, which rises faster than the "halfway" rule assumes. The current dip, which is the main
sign of this fault, is unaffected. Correcting the rule would mean a new dataset and retraining, so it
is recorded here and **not** changed.

## 5. Assumptions

- Two bypass diodes, 18 cells each, with a 0.5 V drop. Shading covers exactly one substring, evenly.
- Rs and Rsh do not change with light or temperature.
- In the contact check, voltage is measured on the panel side of the bad contact.
- The panel is always at its maximum power point. MPPT dynamics come later.
- The panel is a typical 20 W module, not a specific product (`config/pv_params.json`).

## 6. Files

| File | Purpose |
| --- | --- |
| `run_pv_simulation.m` | Runs everything, writes figures and tables |
| `pv/` | Panel model: parameters, I-V curve, maximum power point, lookup table |
| `faults/panel_fault.m`, `sensor_readings.m` | Fault equations of the dataset |
| `faults/fault_iv_curve.m`, `circuit_check.m` | Faults in the panel circuit, and the comparison |
| `faults/fault_config_v2.m` | Fault ranges of dataset v2 |
| `simulation/` | Weather, random draws, two-hour runs, dataset writer |
| `simulink/build_simulink_model.m` | Builds and checks the Simulink model |
| `tests/run_matlab_tests.m` | All checks |
