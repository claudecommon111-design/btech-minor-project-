# Solar PV MPPT Optimisation and Fault Detection

B.Tech Electrical Engineering major project, DTU, AY 2026-27. Current phase: **software only**.
All data in this phase is simulated (`source = simulated`); no hardware is required.

## Technologies

Python 3.12 (NumPy, SciPy, Pandas, Matplotlib, scikit-learn, XGBoost, Joblib, Plotly, Streamlit, Jupyter, pytest), Git and GitHub.
MATLAB/Simulink is postponed to a later sprint; `config/pv_params.json` and `matlab/` keep that path open.

## Installation (Linux Mint 22.x)

```bash
sudo apt update
sudo apt install -y python3-venv python3-pip git
cd ~/solar-pv-mppt-fault-detection
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
pip freeze > requirements-lock.txt
```

## Running

```bash
source .venv/bin/activate
python scripts/check_env.py                  # environment check
pytest                                       # all tests (51)
python scripts/run_stage2.py                 # PV model: I-V / P-V curves, MPP
python -m pvfd.datagen.generate_dataset      # regenerate the fault dataset (seed 42)
python scripts/run_fault_classification.py   # train + evaluate RF and XGBoost (~8 min on 4 cores)
```

Notebook version (also runs in Google Colab): `notebooks/fault_classification.ipynb`.

## Development status (Sprint 1)

| Stage | Module | Status |
| --- | --- | --- |
| 1 | Environment and repository setup | Done |
| 2 | Single-diode PV model, I-V and P-V curves, MPP | Done: `python scripts/run_stage2.py`, see `docs/stage2_pv_model.md` |
| 3 | P&O and Incremental Conductance (numerical operating-point simulation, not a converter simulation) | Pending |
| 4 | Synthetic five-class fault dataset | Done: `data/synthetic/pv_fault_dataset.csv`, models in `docs/fault_models.md` |
| 5 | Random Forest and XGBoost fault classifiers | Done: `scripts/run_fault_classification.py`, results in `reports/metrics/fault_classification_report.md` |
| 6 | Basic Streamlit dashboard | Pending |

Later sprints: MATLAB/Simulink PV and boost converter models, ANN MPPT, hardware.

## Fault classification results (simulated data)

48,000 rows = 400 two-hour episodes (80 per class) at 1 sample/minute, generated from the single-diode
model with the fault models in `docs/fault_models.md`. 100 whole episodes (12,000 rows) are held out for
testing; hyperparameters are tuned with episode-grouped 5-fold cross-validation on the other 300.

| Model | Features | CV macro F1 | Test accuracy | Test macro F1 | Episode accuracy (majority vote) |
| --- | --- | --- | --- | --- | --- |
| Random Forest | 5 raw (V, I, P, G, T) | 0.715 ± 0.030 | 0.757 | 0.756 | 0.86 |
| Random Forest | 19 engineered | 0.894 ± 0.034 | 0.892 | 0.891 | 0.93 |
| XGBoost | 5 raw | 0.728 ± 0.032 | 0.752 | 0.751 | 0.81 |
| XGBoost | 19 engineered | 0.892 ± 0.032 | 0.887 | 0.886 | 0.93 |

What to present and all 19 features explained: `docs/metrics_and_features.md`.
Per-class metrics and confusion matrices: `reports/metrics/fault_classification_report.md`,
`reports/figures/fault_cm_*.png`. **These results are on simulated data and are not a validation on
physical PV hardware.**

## Software architecture

```
config/pv_params.json          shared PV parameters (Python now, MATLAB later)
python/pvfd/pv/                single-diode model, parameters, MPP
python/pvfd/mppt/              P&O and Incremental Conductance
python/pvfd/datagen/           weather scenarios and five-class fault dataset generator
python/pvfd/ml/                feature engineering, grouped training/tuning, evaluation
notebooks/                     Colab-ready walkthrough of the classifier
data/                          scenarios, synthetic (generated, not committed), sample
reports/figures, reports/metrics   saved plots and metrics
tests/                         pytest suite
scripts/                       environment check and stage runners
dashboard/                     Streamlit app (Stage 6)
```
