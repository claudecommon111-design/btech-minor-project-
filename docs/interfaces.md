# Data interfaces between layers

| File | Written by | Read by | Columns (units) |
| --- | --- | --- | --- |
| `config/pv_params.json` | Datasheet + Phase 3 fit | All layers | see file |
| `data/scenarios/<name>.csv` | Python scenario generator | Python | time_s, G_wm2, T_amb_c |
| `data/synthetic/pv_timeseries.csv` (planned; superseded for now by `pv_fault_dataset.csv`) | Python datagen | Features, dashboard | run_id, timestamp, v_v, i_a, p_w, g_sensor_wm2, t_amb_c, rh_pct, p_expected_w, label, source |
| `data/synthetic/pv_fault_dataset.csv` | `pvfd.datagen.generate_dataset` | Fault classifier, dashboard | episode, timestamp, voltage (V), current (A), power (W), irradiance (W/m^2), temperature (degC ambient), expected_voltage (V), expected_current (A), expected_power (W), power_ratio (-), fault_class (0-4), fault_name, source |
| `data/synthetic/run_metadata.csv` | Python datagen | Analysis only, never features | episode, fault_name, weather, system_factor, sub_mode, severity, seed |
| `data/synthetic/pv_fault_dataset_v2.csv`, `run_metadata_v2.csv` | `pvfd.datagen.generate_dataset --version v2` | `scripts/compare_models.py` | Same columns as v1, but `fault_class` is per minute (0 before a mid-run fault starts); metadata adds `onset_minute` |
| `models/<model>_v<k>.joblib` + `.json` | ML training | Dashboard, prediction | model; JSON: features, class order, data hash, metrics |

Rules:
- `p_expected_w` is computed from sensor readings (g_sensor, estimated cell temperature) only, never from true panel irradiance.
- Fault parameters stay in `run_metadata.csv`; they are never features.
