# Requirements

Scope: machine-learning fault detection and classification for a solar PV module, software only,
on simulated data. MPPT algorithm development is out of scope.

| ID | Requirement | Verified by |
| --- | --- | --- |
| PV-01 | The PV model reproduces the datasheet Isc, Voc and MPP of the active module within 1 %. | `tests/test_pv_model.py` |
| PV-02 | The PV model shows the expected irradiance and temperature trends (Isc ∝ G, Voc falls with T). | `tests/test_pv_model.py` |
| DATA-01 | Every fault class is produced by a change to a physical or sensor-model parameter. | `docs/fault_models.md`, `tests/test_fault_pipeline.py` |
| DATA-02 | Every row carries `source` = `simulated` or `measured`. | `tests/test_fault_pipeline.py` |
| DATA-03 | The dataset is balanced and reproducible from a seed. | `tests/test_fault_pipeline.py` |
| ML-01 | No episode appears in both training and test data. | `tests/test_fault_pipeline.py` |
| ML-02 | Reported metrics: accuracy, macro F1, per-class precision, recall, F1, confusion matrix. | `reports/metrics/fault_classification_report.md` |
| ML-03 | Features use only measured quantities and past samples (no fault parameters, no future data). | `python/pvfd/ml/preprocessing.py`, `tests/test_fault_pipeline.py` |
| DASH-01 | (Planned) The dashboard runs from saved files and models, with no live sensors. | Manual demo |
