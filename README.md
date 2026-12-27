# Machine-Learning Fault Detection and Classification for Solar PV Modules

B.Tech Electrical Engineering project, Delhi Technological University (DTU), AY 2026-27.

Machine-learning models read a PV module's voltage, current, irradiance and temperature and decide
whether the module is **normal, shaded, loosely connected, degraded, or has a
faulty sensor**. The training data is generated from a single-diode PV model with physical fault models.

**Full project report (48 pages, DTU format):** [PDF](docs/report/project_report.pdf) ·
[Word](docs/report/project_report.docx)

## Results at a glance

Scores on the same 200 unseen simulated two-hour runs, one prediction per minute:

| Model | Macro F1 | Accuracy per minute | Accuracy per run |
| --- | --- | --- | --- |
| **XGBoost (final model)** | **0.963** | **96.7 %** | **98.5 %** |
| Random Forest | 0.960 | 96.4 % | 98.5 % |
| 1D-CNN | 0.933 | 94.1 % | 96.5 % |
| Logistic regression (baseline) | 0.866 | 87.3 % | 91.0 % |
| PCA + K-Means (no labels) | 0.41 to 0.46 | 46 to 51 % | 42 to 43 % |

- All 67 test faults that start partway through a run are detected, with a median delay of 3 minutes.
- Going from the 5 raw readings to all 32 features raises accuracy by about 21 points.
- The hardest case left is degradation with only 3 to 6 % current loss.

![Model comparison](reports/figures/v2/model_comparison.png)

Phases 4 to 7 below describe the first version (dataset v1, 19 features); [Phase 8](#phase-8-dataset-v2-and-model-comparison)
describes the final version (dataset v2, 32 features).

---

## Contents

1. [Project overview](#1-project-overview)
2. [Phase 1: Requirements and architecture](#phase-1-requirements-and-architecture)
3. [Phase 2: Development environment](#phase-2-development-environment)
4. [Phase 3: PV module model (single-diode)](#phase-3-pv-module-model-single-diode)
5. [Phase 4: Simulated fault dataset](#phase-4-simulated-fault-dataset)
6. [Phase 5: Feature engineering](#phase-5-feature-engineering)
7. [Phase 6: Training Random Forest and XGBoost](#phase-6-training-random-forest-and-xgboost)
8. [Phase 7: Results](#phase-7-results)
9. [Phase 8: Dataset v2 and model comparison](#phase-8-dataset-v2-and-model-comparison)
10. [Phase 9: MATLAB simulation](#phase-9-matlab-simulation)
11. [Limitations](#limitations)
12. [Roadmap: what comes next](#roadmap-what-comes-next)
13. [How to run](#how-to-run)
14. [Repository structure](#repository-structure)

---

## 1. Project overview

A solar panel can lose output without the operator knowing why. Shading, a loose connector, ageing
of the panel and a faulty sensor all show up as "less power than expected", but each needs a
different fix. Looking at voltage and current alone is not enough to tell them apart.

**Goal:** a machine-learning system that reads the panel's operating data and classifies its
condition into five classes:

| Class | Name | What happens physically |
| --- | --- | --- |
| 0 | Normal | Healthy panel at its maximum power point |
| 1 | Shading | Part of the panel receives less light (tree, building, dirt) |
| 2 | Loose connection | Extra contact resistance and intermittent contact at a connector |
| 3 | Degradation | Long-term ageing: browning, micro-cracks, potential-induced degradation |
| 4 | Sensor fault | Panel is healthy, but a voltage, current, irradiance or temperature sensor is wrong |

**Status**

| Phase | Work | Status |
| --- | --- | --- |
| 1 | Requirements and architecture | Done |
| 2 | Development environment and repository | Done |
| 3 | Single-diode PV model, I-V and P-V curves, MPP | Done, tested |
| 4 | First simulated five-class fault dataset, v1 (48,000 rows) | Done, tested |
| 5 | Feature engineering (19 input features) | Done, tested |
| 6 | Random Forest and XGBoost training with tuning | Done, tested |
| 7 | Evaluation: accuracy, F1, confusion matrices, feature importance | Done |
| 8 | Dataset v2 (96,000 rows, mid-run faults), four-model comparison, PCA + K-Means | Done, tested |
| 9 | MATLAB simulation of the panel and its faults, checked against dataset v2 | Tested in GNU Octave; MATLAB R2021a and Simulink run pending |
| - | Streamlit monitoring dashboard; validation on measured data | Planned |

---

## Phase 1: Requirements and architecture

**Scope of this phase:** software only. No ESP32, sensors (INA219, BH1750, DHT22), MQTT or physical
tests. The data format includes a `source` column so that real measurements can later be added
with the same schema (`source = measured`) and compared with the simulation.

**Data flow**

```
config/pv_params.json  ──►  Single-diode PV model  ──►  MPP lookup table (G, Tc)
                                                            │
weather scenarios (G, Ta)  ──►  healthy operating point  ◄──┘
                                       │
                          fault model (5 classes) + sensor noise
                                       │
                         data/synthetic/pv_fault_dataset(_v2).csv
                                       │
                     feature engineering (32 features, causal)
                                       │
          episode-grouped split  ──►  RF / XGBoost / 1D-CNN  ──►  metrics, figures, models
```

![System architecture](reports/figures/report/system_architecture.png)

Each layer is a separate Python module with its own tests, connected only through documented CSV
and JSON files (`docs/interfaces.md`).

---

## Phase 2: Development environment

| Tool | Use |
| --- | --- |
| Python 3.11+ | All code |
| NumPy, SciPy, Pandas | Numerical model, root finding, data handling |
| scikit-learn, XGBoost, Joblib | Classifiers, clustering, tuning, model files |
| PyTorch (CPU) | 1D-CNN |
| Matplotlib | Report figures |
| pytest | 62 automated tests |
| Jupyter / Google Colab | Notebook walkthrough |

No cloud services, databases or containers are needed. Everything runs offline on a laptop.

---

## Phase 3: PV module model (single-diode)

The panel is modelled with the standard **single-diode equivalent circuit**: a photocurrent source,
a diode, a series resistance Rs and a shunt resistance Rsh:

```
I = Iph − I0 · [exp((V + I·Rs) / a) − 1] − (V + I·Rs) / Rsh,     a = n · Ns · k · T / q
```

| Single-diode equivalent circuit | 36-cell module with two bypass diodes |
| --- | --- |
| ![](reports/figures/report/circuit_single_diode.png) | ![](reports/figures/report/circuit_bypass.png) |

The equation is implicit in I, so it is solved with Newton-Raphson (with a Brent fallback). The five
parameters are extracted from datasheet values (Isc, Voc, Imp, Vmp and the MPP condition dP/dV = 0).
Full derivation: [`docs/stage2_pv_model.md`](docs/stage2_pv_model.md).

**Module used:** generic 20 W, 36-cell panel (placeholder datasheet values in `config/pv_params.json`,
to be replaced with the real panel's datasheet).

| Extracted parameter | Value |
| --- | --- |
| Photocurrent Iph (STC) | 1.231 A |
| Diode saturation current I0 (STC) | 1.85 × 10⁻⁸ A |
| Ideality factor n | 1.3 (assumed) |
| Series resistance Rs | 0.220 Ω |
| Shunt resistance Rsh | 374 Ω |

**Model check at 25 °C cell temperature** (from `reports/metrics/stage2_pv_characteristics.csv`):

| Irradiance (W/m²) | Isc (A) | Voc (V) | Vmp (V) | Imp (A) | Pmp (W) | Fill factor |
| --- | --- | --- | --- | --- | --- | --- |
| 200 | 0.246 | 19.44 | 15.97 | 0.192 | 3.07 | 0.642 |
| 600 | 0.738 | 20.95 | 17.45 | 0.650 | 11.33 | 0.733 |
| 1000 | 1.230 | 21.60 | 18.00 | 1.110 | 19.98 | 0.752 |

At 1000 W/m² the model reproduces the datasheet point (18.0 V, 1.11 A, 20 W). Raising the cell
temperature from 25 °C to 45 °C lowers Pmp at 1000 W/m² from 19.98 W to 18.42 W (−7.8 %), as
expected from the negative voltage temperature coefficient.

| I-V and P-V vs irradiance | I-V and P-V vs temperature |
| --- | --- |
| ![](reports/figures/stage2_iv_pv_vs_irradiance.png) | ![](reports/figures/stage2_iv_pv_vs_temperature.png) |

---

## Phase 4: Simulated fault dataset

### Where the data comes from

No public dataset has labelled examples of all five of these faults together with voltage,
current, irradiance and temperature. The data is therefore **generated** by the code in
`python/pvfd/datagen/`, from the Phase 3 PV model plus a physical model of each fault.
Full fault equations and assumptions: [`docs/fault_models.md`](docs/fault_models.md).

### How one sample is built

1. **Weather:** an irradiance profile (clear sky, passing clouds or morning ramp) and an ambient
   temperature of 18 to 42 °C (Delhi-like range).
2. **Cell temperature:** NOCT model, Tc = Ta + (NOCT − 20) / 800 · G.
3. **Healthy operating point:** the maximum power point of the single-diode model at (G, Tc),
   assuming the charge controller holds the panel there.
4. **System factor** per episode, 0.95 to 1.03, for soiling, mismatch and tracking losses, so that
   "normal" is never a perfect match to the model.
5. **Fault model** of the class (table below).
6. **Sensor noise:** 1 % on voltage, current and irradiance, 0.3 °C on temperature.
7. **Expected power** is computed from the **measured** irradiance and temperature only, as a real
   monitoring system would have to.

| Class | Fault model | Median P / P_expected |
| --- | --- | --- |
| Normal | Healthy MPP × system factor | 0.99 |
| Shading | Shaded cells receive (1 − k)·G, k = 0.2 to 0.8. With 2 bypass diodes the panel is either current-limited (I falls) or one substring is bypassed (V halves). The irradiance sensor is not shaded. | 0.51 |
| Loose connection | Contact resistance (2 to 8 % of Vmp/Imp) drops the voltage by I·R; on 5 to 15 % of minutes the contact opens partly (current falls to 20 to 70 %) | 0.95 |
| Degradation | Steady current loss of 5 to 20 % and voltage loss of 1 to 4 % | 0.85 |
| Sensor fault | Panel healthy; one of: irradiance sensor frozen, irradiance gain error (×0.55 to 0.75 or ×1.3 to 1.6), temperature offset (±15 to 30 °C), current-sensor spikes | 1.00 (but erratic) |

![Simulated I-V and P-V curves under each fault](reports/figures/report/fault_iv_curves.png)

*Simulated I-V and P-V curves at 800 W/m², 45 °C: normal, shading (two peaks from the bypass diode),
loose connection (series contact resistance) and degradation.*

![One example episode per class](reports/figures/report/episodes_examples.png)

### Dataset summary

| Property | Value |
| --- | --- |
| File | [`data/synthetic/pv_fault_dataset.csv`](data/synthetic/pv_fault_dataset.csv) |
| Rows | 48,000 |
| Episodes | 400 (each 2 hours, 1 sample per minute = 120 rows) |
| Class balance | 80 episodes = 9,600 rows per class (balanced) |
| Weather mix | 136 clear, 135 ramp, 129 cloudy episodes |
| Irradiance range | 146 to 1,416 W/m² (measured, including sensor faults) |
| Random seed | 42 (fully reproducible) |
| Fault parameters | [`data/synthetic/run_metadata.csv`](data/synthetic/run_metadata.csv), analysis only, never used as inputs |

### Columns

| Column | Unit | Meaning |
| --- | --- | --- |
| `episode` | - | Episode id (2-hour window) |
| `timestamp` | - | Date and time of the sample |
| `voltage` | V | Measured panel voltage |
| `current` | A | Measured panel current |
| `power` | W | voltage × current |
| `irradiance` | W/m² | Measured irradiance (pyranometer) |
| `temperature` | °C | Measured ambient temperature |
| `expected_voltage` | V | Healthy-model Vmp at the measured G and estimated Tc |
| `expected_current` | A | Healthy-model Imp at the measured G and estimated Tc |
| `expected_power` | W | expected_voltage × expected_current |
| `power_ratio` | - | power / expected_power |
| `fault_class` | 0 to 4 | Label (target) |
| `fault_name` | - | Label as text |
| `source` | - | Always `simulated` in this phase |

---

## Phase 5: Feature engineering

Raw readings change with the weather, so on their own they cannot say whether the panel is
producing what it *should*. The features below compare the panel with the healthy model and
describe how steady the signals are. All rolling features look only at the **past 10 minutes of the
same episode**, so the classifier could run live.

Notation: V, I, G, Ta = measured values; Vmp_exp, Imp_exp, P_exp = healthy-model values at the
measured G and Ta. "Rank" is the Random Forest importance rank (1 = most important).

### Raw measurements (5)

| # | Feature | Formula | Electrical meaning | Helps detect | Rank |
| --- | --- | --- | --- | --- | --- |
| 1 | `voltage` | V | Operating voltage held by the charge controller | Shading with a bypassed substring | 9 |
| 2 | `current` | I | Operating current, roughly proportional to G | Shading, degradation | 14 |
| 3 | `power` | V · I | Delivered power | Weak alone (depends on weather) | 11 |
| 4 | `irradiance` | G | Sunlight measured by the sensor | Weak alone; reference for other features | 15 |
| 5 | `temperature` | Ta | Ambient temperature; higher Tc lowers Vmp (about −0.33 %/K) | Temperature-sensor offset | 10 |

### Engineered features (14)

| # | Feature | Formula | Electrical meaning | Helps detect | Rank |
| --- | --- | --- | --- | --- | --- |
| 6 | `expected_power` | Vmp_exp · Imp_exp | What a healthy panel would deliver now | Reference for the ratios | 16 |
| 7 | `power_ratio` | P / P_exp | Performance ratio: ~1 healthy, ~0.5 to 0.9 shading, ~0.85 degradation, >1 or erratic sensor fault | Healthy vs faulty, size of loss | 2 |
| 8 | `v_ratio` | V / Vmp_exp | Voltage deficit: bypassed substring (~0.5) or series resistance (0.92 to 0.98) | Shading (bypass), loose connection | 3 |
| 9 | `i_ratio` | I / Imp_exp | Current deficit: less light on cells or lost photocurrent; >1 if the irradiance sensor reads low | Shading, degradation, sensor gain error | 4 |
| 10 | `i_per_g` | I / (G/1000) | Current per kW/m². Isc is linear in G, so this is flat for a healthy panel | Irradiance-sensor faults vs real loss | 5 |
| 11 | `power_ratio_roll_mean` | 10-min mean of P/P_exp | Persistent loss with noise averaged out | Degradation vs normal | **1** |
| 12 | `power_ratio_roll_std` | 10-min std of P/P_exp | Stability of performance | Intermittent faults (loose contact, spikes) | 7 |
| 13 | `current_roll_std` | 10-min std of I | Current fluctuation | Loose connection, current spikes | 12 |
| 14 | `voltage_roll_std` | 10-min std of V | Voltage jumps toward Voc when a contact opens | Loose connection | 6 |
| 15 | `i_per_g_roll_std` | 10-min std of I/G | Clouds move I and G together (flat); spikes or a frozen sensor do not | Sensor faults vs clouds | 8 |
| 16 | `G_roll_std` | 10-min std of G | Irradiance variability; exactly 0 for a frozen sensor | Frozen irradiance sensor | 13 |
| 17 | `dI_dt` | I(t) − I(t−1) | Sudden current steps (clouds take minutes, contact dips are instant) | Loose connection, spikes | 18 |
| 18 | `dV_dt` | V(t) − V(t−1) | Sudden voltage steps | Loose connection | 17 |
| 19 | `dG_dt` | G(t) − G(t−1) | Exactly 0 for a frozen sensor | Frozen irradiance sensor | 19 |

**Never used as inputs** (would leak the answer): `episode`, `timestamp`, `fault_class`,
`fault_name`, `source`, and everything in `run_metadata.csv` (weather type, fault severity).

![Feature importance](reports/figures/fault_feature_importance.png)

---

## Phase 6: Training Random Forest and XGBoost

### Train / test split (preventing data leakage)

The 120 rows of one episode share the same weather and fault severity, and their rolling windows
overlap. A random row split would put near-identical rows in both training and test sets and
inflate the score. The split is therefore done **by episode**:

| Set | Episodes | Rows | Per class |
| --- | --- | --- | --- |
| Training (+ cross-validation) | 300 | 36,000 | 60 episodes |
| Test (held out, never seen in training or tuning) | 100 | 12,000 | 20 episodes = 2,400 rows |

Method: `StratifiedGroupKFold` (stratified by class, grouped by episode), one of 4 folds held out.

### Hyperparameter tuning

Grid search with **episode-grouped 5-fold cross-validation** on the training set only, scored by
macro F1.

| Model | Grid searched | Best setting |
| --- | --- | --- |
| Random Forest (300 trees) | max_depth {None, 16}, min_samples_leaf {1, 5}, max_features {sqrt, 0.5} | max_depth 16, min_samples_leaf 5, max_features sqrt |
| XGBoost (subsample 0.9, colsample 0.9) | max_depth {4, 6}, learning_rate {0.05, 0.15}, n_estimators {200, 400} | max_depth 4, learning_rate 0.05, n_estimators 200 |

### Two experiments per model

1. **Baseline:** only the 5 raw readings (V, I, P, G, Ta), default hyperparameters.
2. **Engineered:** all 19 features, tuned hyperparameters.

---

## Phase 7: Results

All scores are on the 100 held-out test episodes (12,000 rows) of **simulated** data.

### 7.1 Accuracy before and after feature engineering

| Model | Features | CV macro F1 | Test accuracy | Test macro F1 | Episode accuracy* |
| --- | --- | --- | --- | --- | --- |
| Random Forest | 5 raw | 0.715 ± 0.030 | 75.7 % | 0.756 | 86 % |
| Random Forest | 19 (raw + engineered) | 0.894 ± 0.034 | **89.2 %** | **0.891** | **93 %** |
| XGBoost | 5 raw | 0.728 ± 0.032 | 75.2 % | 0.751 | 81 % |
| XGBoost | 19 (raw + engineered) | 0.892 ± 0.032 | **88.7 %** | **0.886** | **93 %** |

\* Episode accuracy: majority vote of the 120 one-minute predictions in each 2-hour test episode,
which is how an alarm would be raised in practice. Chance level for 5 balanced classes is 20 %.

**Effect of feature engineering:** test accuracy rises by **+13.5 points** for Random Forest
(75.7 → 89.2 %) and **+13.5 points** for XGBoost (75.2 → 88.7 %). The two algorithms end within
0.5 points of each other, so the features matter more than the choice of algorithm.

The cross-validation score (0.894) is close to the test score (0.891), which shows that tuning did
not overfit.

### 7.2 Per-class results (19 features, test rows)

| Class | RF precision | RF recall | RF F1 | XGB precision | XGB recall | XGB F1 |
| --- | --- | --- | --- | --- | --- | --- |
| Normal | 0.825 | 0.980 | 0.896 | 0.835 | 0.977 | 0.900 |
| Shading | 0.942 | 0.828 | 0.881 | 0.940 | 0.807 | 0.869 |
| Loose connection | 0.911 | 0.909 | 0.910 | 0.907 | 0.914 | 0.911 |
| Degradation | 0.992 | 0.964 | 0.978 | 0.989 | 0.979 | 0.984 |
| Sensor fault | 0.808 | 0.778 | 0.793 | 0.777 | 0.756 | 0.766 |
| **Macro average** | 0.895 | 0.892 | **0.891** | 0.890 | 0.887 | **0.886** |

Precision = share of the alarms for a class that were correct. Recall = share of the real cases
of that class that were found.

### 7.3 Confusion matrices (rows = true class, columns = predicted)

**Random Forest**

| True \ Predicted | Normal | Shading | Loose | Degradation | Sensor |
| --- | --- | --- | --- | --- | --- |
| **Normal** | **2352** | 0 | 42 | 1 | 5 |
| **Shading** | 0 | **1987** | 0 | 1 | 412 |
| **Loose connection** | 172 | 3 | **2182** | 16 | 27 |
| **Degradation** | 19 | 0 | 68 | **2313** | 0 |
| **Sensor fault** | 309 | 120 | 103 | 1 | **1867** |

**XGBoost**

| True \ Predicted | Normal | Shading | Loose | Degradation | Sensor |
| --- | --- | --- | --- | --- | --- |
| **Normal** | **2345** | 0 | 41 | 6 | 8 |
| **Shading** | 0 | **1938** | 0 | 2 | 460 |
| **Loose connection** | 138 | 3 | **2194** | 16 | 49 |
| **Degradation** | 7 | 0 | 39 | **2349** | 5 |
| **Sensor fault** | 320 | 120 | 145 | 1 | **1814** |

| Random Forest | XGBoost |
| --- | --- |
| ![](reports/figures/fault_cm_random_forest.png) | ![](reports/figures/fault_cm_xgboost.png) |

### 7.4 Error analysis

Checked by joining the test predictions with the fault settings in `run_metadata.csv`:

1. **Shading → sensor fault (412 rows, 17 %).** All of these are *light* shading (k ≈ 0.3), where
   the current falls but the voltage does not. An irradiance sensor that reads too high produces the
   same pattern. Heavy shading, where the bypass diode switches on and the voltage halves, is
   recognised 100 % of the time.
2. **Sensor fault → normal (309 rows, 13 %).** 306 come from current-sensor *spike* episodes. Spikes
   affect only 5 to 15 % of minutes; the minutes in between are genuinely normal readings. The
   episode vote recovers most of them (16 of 20 sensor-fault episodes correct).
3. **Loose connection → normal (172 rows, 7 %).** Between intermittent dips, a lightly loose
   contact looks healthy.
4. **Degradation** is almost never confused (F1 0.98): it is a steady, smooth power deficit.

More detail: [`docs/metrics_and_features.md`](docs/metrics_and_features.md) and
[`reports/metrics/fault_classification_report.md`](reports/metrics/fault_classification_report.md).

---

## Phase 8: Dataset v2 and model comparison

**Dataset v2** keeps the PV model, five classes, fault equations and columns of v1, and changes:

| Item | v1 | v2 |
| --- | --- | --- |
| Size | 400 runs, 48,000 rows | 800 runs, 96,000 rows |
| Weather | clear, cloudy, morning ramp | also afternoon decline and overcast |
| Start of the fault | always at minute 0 | half of the shading, loose-connection and sensor-fault runs start healthy |
| Fault strength | as in Phase 4 | milder faults included (for example degradation from 3 % instead of 5 %) |

![Faults that start mid-run](reports/figures/v2/mid_run_faults.png)

**Features:** 13 new ones on top of the 19 of Phase 5, for spikes, the step when a fault starts and
30-minute trends. Accuracy with 5, 19 and 32 features: XGBoost 74.8 %, 91.8 %, 96.7 %; Random Forest 75.5 %,
90.7 %, 96.4 %.

**Models:** Random Forest and XGBoost retrained, a 1D-CNN that reads the last 30 minutes of 13 signals, and a
logistic regression baseline. All are tuned on the same folds of 600 training runs and tested on the same
200 runs. The score table is [at the top](#results-at-a-glance).

![1D-CNN](reports/figures/report/cnn_diagram.png)

| XGBoost | 1D-CNN |
| --- | --- |
| ![](reports/figures/v2/cm_xgboost.png) | ![](reports/figures/v2/cm_cnn1d.png) |

- XGBoost and Random Forest are tied (difference 0.003, 95 % interval −0.001 to +0.007).
- The 1D-CNN is slightly behind. Its main weakness is an irradiance sensor that reads high, which it mistakes
  for shading.
- These scores use a different test set from Phase 7. On the *same* v1 test runs, the new features and
  settings raise Random Forest from 0.891 to 0.968.

**Without labels:** PCA + K-Means with five clusters isolates heavy shading, most low-reading irradiance
sensors and under half of the loose connections, but splits the rest by sunlight instead of by fault.

![Cluster contents](reports/figures/v2/cluster_contents.png)

Details: [model comparison](docs/model_comparison_v2.md) · [clustering](docs/clustering_v2.md) ·
[full tables](reports/metrics/model_comparison_v2.md)

---

## Phase 9: MATLAB simulation

`matlab/` simulates the same panel and the same five conditions in MATLAB, and builds a Simulink version.

- **Same results as the dataset:** replaying the random numbers of all 800 runs of dataset v2 reproduces every
  row (largest difference 3 × 10⁻⁷).
- **Physics check:** the dataset's shading, degradation and steady contact-resistance equations are within 3 % of a
  circuit with bypass diodes. The voltage rise when a contact opens partly is about half of what the circuit gives.
- Tested in GNU Octave so far. The Simulink model still has to be run.

![Faults in the panel circuit](reports/figures/matlab/fault_curves.png)

Theory, results and instructions: [`docs/matlab_simulation.md`](docs/matlab_simulation.md)

---

## Limitations

- **Simulated data only.** Real panels have effects that are not modelled: partial soiling,
  irradiance-sensor time lag, ADC quantisation and combined faults. Expect lower
  scores on real data.
- **Fault severities** are drawn from fixed ranges (`docs/fault_models.md`). In v1, very mild faults (under
  5 % loss) are harder than this dataset suggests.
- **One fault per episode.** In v1 it is constant for 2 hours; in v2 it can start mid-run but does not end.
- **Ideal MPP operation assumed:** tracking oscillation around the MPP is not included.
- **Placeholder module:** generic 20 W panel values until the real panel's datasheet is used.

## Roadmap: what comes next

| Next phase | Work |
| --- | --- |
| Harder data | Combined faults, soiling |
| MPPT (later) | P&O, incremental conductance and ANN control with a boost converter |
| Dashboard | Streamlit + Plotly: I-V/P-V curves, dataset explorer, live fault prediction |
| Hardware (later) | ESP32 + INA219/BH1750/DHT22 data in the same CSV schema with `source = measured`, to test the simulated-data models on real readings (proposed set-up below, not built yet) |

![Proposed measurement set-up](reports/figures/report/iot_setup.png)

---

## How to run

```bash
git clone https://github.com/claudecommon111-design/btech-minor-project-.git
cd btech-minor-project-
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .

pytest                                       # 62 tests
python scripts/run_stage2.py                 # Phase 3: PV model curves and table
python -m pvfd.datagen.generate_dataset      # Phase 4: regenerate the dataset (seed 42)
python scripts/run_fault_classification.py   # Phases 6-7: train, tune, evaluate (~8 min on 4 cores)
python scripts/run_fault_classification.py --no-tune   # faster, default hyperparameters

# Phase 8: dataset v2 and the four-model comparison
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU build, for the 1D-CNN
python -m pvfd.datagen.generate_dataset --version v2
python scripts/compare_models.py             # ~28 min on 4 cores
python scripts/cluster_analysis.py           # PCA + K-Means, under a minute
python scripts/feature_ablation.py           # 5, 19 and 32 features, ~2 min
```

```matlab
% Phase 9, in MATLAB with the current folder set to matlab/
addpath tests simulink
run_matlab_tests
run_pv_simulation
build_simulink_model          % needs Simulink
```

**Google Colab:** open [`notebooks/fault_classification.ipynb`](notebooks/fault_classification.ipynb)
in Colab and choose Runtime > Run all. The first cell clones this repository and installs it.

Trained model files (`models/*.joblib`) are not committed because the Random Forest file is 35 MB;
the training script rebuilds them. Their settings and scores are in `models/*.json`.

## Repository structure

```
config/pv_params.json              PV module datasheet parameters
python/pvfd/pv/                    single-diode model, parameter extraction, MPP search
python/pvfd/datagen/               weather scenarios, fault models, dataset generator
python/pvfd/ml/                    feature engineering, grouped training/tuning, 1D-CNN, evaluation
scripts/                           run_stage2.py, run_fault_classification.py, compare_models.py, cluster_analysis.py,
                                   feature_ablation.py,
                                   check_env.py
matlab/                            panel and fault simulation in MATLAB, Simulink model builder, tests
notebooks/                         Colab-ready classifier walkthrough
data/synthetic/                    pv_fault_dataset.csv, run_metadata.csv, and their _v2 versions
reports/figures/                   I-V/P-V curves, confusion matrices, feature importance
reports/metrics/                   JSON/CSV/Markdown results
models/                            model metadata (*.json); *.joblib rebuilt by the script
docs/                              PV model, fault models, metrics and features, interfaces, assumptions
docs/report/                       full project report (PDF and Word)
tests/                             pytest suite (62 tests)
```
