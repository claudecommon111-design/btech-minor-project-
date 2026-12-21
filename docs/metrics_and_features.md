# Fault classifier: metrics to report and feature guide

All numbers below come from `reports/metrics/fault_classification_metrics.json`, written by
`scripts/run_fault_classification.py` (seed 42). **They are measured on simulated data**
(`data/synthetic/pv_fault_dataset.csv`), not on a physical PV panel, so they are an upper bound for
real-world performance.

## 1. Experimental setup (say this first)

| Item | Value |
| --- | --- |
| Dataset | 48,000 rows = 400 episodes x 120 samples (1 per minute, 2 hours per episode) |
| Classes | 0 normal, 1 shading, 2 loose_connection, 3 degradation, 4 sensor_fault, 80 episodes each (balanced) |
| Split | Whole episodes held out (StratifiedGroupKFold, 1 of 4 folds): 300 training episodes (36,000 rows), 100 test episodes (12,000 rows, 2,400 per class) |
| Why split by episode | Rows inside one episode share weather, fault severity and overlapping rolling windows. A random row split would put near-copies in train and test (data leakage) and inflate the score. |
| Tuning | Grid search with episode-grouped 5-fold CV on the training episodes only, scored by macro F1 |
| Best Random Forest | 300 trees, max_depth 16, max_features sqrt, min_samples_leaf 5 |
| Best XGBoost | 200 trees, max_depth 4, learning_rate 0.05, subsample 0.9, colsample_bytree 0.9 |

## 2. Metrics to present

### 2.1 Headline table

| Model | Features | CV macro F1 (mean ± std) | Test accuracy | Test macro F1 | Episode accuracy | Episode macro F1 |
| --- | --- | --- | --- | --- | --- | --- |
| Random Forest | 5 raw | 0.715 ± 0.030 | 0.757 | 0.756 | 0.86 | 0.853 |
| Random Forest | 19 (5 raw + 14 engineered) | 0.894 ± 0.034 | **0.892** | **0.891** | **0.93** | 0.929 |
| XGBoost | 5 raw | 0.728 ± 0.032 | 0.752 | 0.751 | 0.81 | 0.802 |
| XGBoost | 19 (5 raw + 14 engineered) | 0.892 ± 0.032 | 0.887 | 0.886 | **0.93** | 0.929 |

What each metric means:

- **Accuracy**: share of test rows (one-minute samples) classified correctly. With balanced classes, chance is 0.20.
- **Macro F1**: mean of the five per-class F1 scores, each class weighted equally. This is the main
  metric, because it shows whether a weak class is hidden behind strong ones.
- **CV macro F1**: the same metric averaged over the 5 grouped folds during tuning. Its close match
  to the test value (0.894 vs 0.891) shows that the model did not overfit the hyperparameter search.
- **Episode accuracy**: majority vote of the 120 row predictions in each test episode (100 episodes).
  This is how a monitoring system would raise an alarm: on a window of readings, not on one sample.

### 2.2 Per-class metrics (test rows, 2,400 per class)

| Class | RF precision | RF recall | RF F1 | XGB precision | XGB recall | XGB F1 |
| --- | --- | --- | --- | --- | --- | --- |
| normal | 0.825 | 0.980 | 0.896 | 0.835 | 0.977 | 0.900 |
| shading | 0.942 | 0.828 | 0.881 | 0.940 | 0.807 | 0.869 |
| loose_connection | 0.911 | 0.909 | 0.910 | 0.907 | 0.914 | 0.911 |
| degradation | 0.992 | 0.964 | 0.978 | 0.989 | 0.979 | 0.984 |
| sensor_fault | 0.808 | 0.778 | 0.793 | 0.777 | 0.756 | 0.766 |

- **Precision**: of the rows predicted as this class, the share that really are this class (how many false alarms).
- **Recall**: of the rows that really are this class, the share found (how many faults were missed).

### 2.3 Confusion matrix, Random Forest (rows = true, columns = predicted)

| | normal | shading | loose | degradation | sensor |
| --- | --- | --- | --- | --- | --- |
| **normal** | 2352 | 0 | 42 | 1 | 5 |
| **shading** | 0 | 1987 | 0 | 1 | 412 |
| **loose_connection** | 172 | 3 | 2182 | 16 | 27 |
| **degradation** | 19 | 0 | 68 | 2313 | 0 |
| **sensor_fault** | 309 | 120 | 103 | 1 | 1867 |

Figures: `reports/figures/fault_cm_random_forest.png`, `fault_cm_xgboost.png`, `fault_feature_importance.png`.

### 2.4 How to read the errors

Checked by joining the test predictions with `run_metadata.csv` (fault sub-mode and severity):

1. **Shading predicted as sensor fault (412 rows, 17 %).** All 412 come from *light* shading
   (k ≈ 0.3, current-limited mode, power ratio ≈ 0.7). Heavy shading (bypass diode active, voltage
   halved) is classified 100 % correctly. Light shading lowers the current but not the voltage, which
   is exactly what an irradiance sensor that reads too high (gain 1.3 to 1.6) also looks like:
   measured current falls short of what the sensor's G predicts.
2. **Sensor fault predicted as normal (309 rows, 13 %).** 306 of them are current-sensor *spike*
   episodes. Spikes hit only 5 to 15 % of minutes; the minutes in between are healthy readings, so
   row by row they look normal. The episode vote fixes most of this (16 of 20 sensor-fault episodes
   correct).
3. **Sensor fault predicted as shading (120 rows).** One irradiance gain-error episode: the mirror
   image of point 1.
4. **Loose connection predicted as normal (172 rows, 7 %).** Between intermittent dips, a lightly
   loose contact (small series resistance) looks like a healthy panel.
5. **Degradation is almost never confused** (F1 0.98): a steady, smooth deficit with no noise.

### 2.5 The main finding

Engineered features raise macro F1 from 0.756 to 0.891 (RF) and from 0.751 to 0.886 (XGB), about
+0.14. The raw readings alone cannot say what the panel *should* produce. Random Forest and XGBoost
perform within 0.005 macro F1 of each other, so the features matter more than the choice of algorithm.

## 3. The 19 input features

Notation: V, I = measured module voltage and current at the operating point; G = measured
irradiance (W/m²); Ta = measured ambient temperature (°C); Vmp_exp, Imp_exp, P_exp = MPP of a
*healthy* module computed from the single-diode model at the measured G and the estimated cell
temperature Tc = Ta + (NOCT − 20)/800 · G. Rolling windows use the last 10 samples (10 minutes) of
the same episode only (no future data). ε = 1e-6 avoids division by zero.

Importance rank = position in Random Forest impurity importance (1 = most important), see
`reports/figures/fault_feature_importance.png`.

### Raw measurements (5)

| # | Feature | Formula | Electrical meaning | Helps separate | RF rank |
| --- | --- | --- | --- | --- | --- |
| 1 | `voltage` | V (V) | Operating voltage held by the charge controller. Near Vmp for a healthy panel. | Shading with a bypassed substring (V halves) | 9 |
| 2 | `current` | I (A) | Operating current, roughly proportional to G. | Shading, degradation (both lower I) | 14 |
| 3 | `power` | P = V · I (W) | Delivered DC power. | Weak alone: depends on the weather | 11 |
| 4 | `irradiance` | G (W/m²) | Plane-of-array sunlight measured by the sensor. | Weak alone; needed to compute expected values | 15 |
| 5 | `temperature` | Ta (°C) | Ambient temperature; raises Tc, which lowers Voc and Vmp (about −0.33 %/K). | Temperature-sensor offset faults | 10 |

### Model-based features (5)

| # | Feature | Formula | Electrical meaning | Helps separate | RF rank |
| --- | --- | --- | --- | --- | --- |
| 6 | `expected_power` | P_exp = Vmp_exp · Imp_exp | Power a healthy panel would deliver at the measured G and Tc. | Gives the reference for all ratio features | 16 |
| 7 | `power_ratio` | P / P_exp | Performance ratio. About 0.95 to 1.03 normal, about 0.5 to 0.9 shading, 0.8 to 0.95 degradation, above 1 or erratic for sensor faults. | Separates healthy from faulty, and the size of the loss | 2 |
| 8 | `v_ratio` | V / Vmp_exp | Which side lost power: a voltage deficit points to a bypassed substring (about 0.5) or series resistance (loose contact, 0.92 to 0.98). | Shading (bypass) vs degradation; loose connection | 3 |
| 9 | `i_ratio` | I / Imp_exp | A current deficit points to less light reaching the cells (shading) or loss of photocurrent (degradation). Above 1 means the irradiance sensor reads low. | Shading (current-limited), degradation, sensor gain error | 4 |
| 10 | `i_per_g` | I / (G/1000) (A per kW/m²) | Current responsivity. Isc is linear in G, so this is nearly constant for a healthy panel. A wrong irradiance sensor moves it. | Sensor faults (gain error, frozen G) vs real power loss | 5 |

### Rolling statistics, 10-minute window (6)

| # | Feature | Formula | Electrical meaning | Helps separate | RF rank |
| --- | --- | --- | --- | --- | --- |
| 11 | `power_ratio_roll_mean` | mean(P/P_exp) over last 10 | Persistent loss with noise averaged out. | Degradation (steady ~0.85) vs normal; strongest single feature | 1 |
| 12 | `power_ratio_roll_std` | std(P/P_exp) over last 10 | Stability of performance. Intermittent faults are unstable. | Loose connection and current spikes vs smooth faults | 7 |
| 13 | `current_roll_std` | std(I) over last 10 | Current noise. Contact dips and sensor spikes raise it; clouds also raise it, which is why the ratio versions matter more. | Loose connection, current-sensor spikes | 12 |
| 14 | `voltage_roll_std` | std(V) over last 10 | Voltage jumps toward Voc when an intermittent contact opens. | Loose connection | 6 |
| 15 | `i_per_g_roll_std` | std(I/G) over last 10 | Variability of responsivity. Clouds change I and G together, so it stays flat; a spike or a frozen G does not. | Sensor faults vs passing clouds | 8 |
| 16 | `G_roll_std` | std(G) over last 10 | Irradiance variability. Exactly 0 for a frozen sensor. | Frozen irradiance sensor | 13 |

### Rates of change, one sample (3)

| # | Feature | Formula | Electrical meaning | Helps separate | RF rank |
| --- | --- | --- | --- | --- | --- |
| 17 | `dI_dt` | I(t) − I(t−1) (A/min) | Sudden current steps: contact dips and spikes are abrupt; clouds take several minutes (5-minute shadow edge). | Loose connection, current spikes | 18 |
| 18 | `dV_dt` | V(t) − V(t−1) (V/min) | Sudden voltage steps when a contact opens or a bypass diode switches. | Loose connection | 17 |
| 19 | `dG_dt` | G(t) − G(t−1) (W/m²/min) | Exactly 0 for a frozen irradiance sensor (real sensors always show small noise). Low importance because `G_roll_std` already captures the same thing. | Frozen irradiance sensor | 19 |

### What is deliberately NOT a feature

`episode`, `timestamp`, `fault_class`, `fault_name`, `source`, and everything in `run_metadata.csv`
(weather type, fault severity, sub-mode). Using them would be target leakage: they are not available
from a real panel's sensors, or they encode the answer.
