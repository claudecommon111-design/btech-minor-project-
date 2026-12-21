# Requirements

Each requirement has an ID, a statement, and how it is verified. Fill in during Phase 1.

| ID | Requirement | Verified by |
| --- | --- | --- |
| PV-01 | The PV model reproduces the datasheet Isc, Voc and MPP of the active module within 1 %. | `matlab/tests`, `tests/test_pv_model.py` |
| PV-02 | MATLAB and Python PV models agree within 0.5 % in P_mpp over the G-T test grid. | Cross-check test (Phase 3) |
| CONV-01 | The boost converter can place the PV operating point at the MPP for every irradiance in `test_conditions.irradiance_range_wm2`. | Open-loop duty sweep (Phase 4) |
| MPPT-01 | P&O, INC and ANN run on the same plant, scenario files and solver settings. | Benchmark script (Phase 7) |
| MPPT-02 | Tracking efficiency is the ratio of extracted energy to available MPP energy over the scenario. | `docs/metrics.md` |
| MPPT-03 | Tracking time is measured from the disturbance until P stays within +/-2 % of P_mpp. | `docs/metrics.md` |
| DATA-01 | Every fault class is produced by a change to a physical or sensor-model parameter. | Fault model docs (Phase 9) |
| DATA-02 | Every row carries `source` = `simulated` or `measured`. | Schema test |
| ML-01 | No simulation run appears in both training and test data. | Leakage test (Phase 10) |
| ML-02 | Reported metrics: accuracy, per-class precision, recall, F1, confusion matrix. | Evaluation report |
| DASH-01 | The dashboard runs from saved files and models, with no live sensors. | Manual demo + data-access tests |
