# Assumptions and limitations log

| ID | Assumption | Why | Revisit when |
| --- | --- | --- | --- |
| A-01 | Main module is a generic 36-cell 20 W panel (placeholder values). | Proposal targets a 5-20 W panel. | Panel is purchased: replace with datasheet. |
| A-02 | CS6P-240P x 2 from Et-torabi & Mesbahi (2022) is a validation case only. | Lets us compare our model with the paper. | - |
| A-04 | All ML results use simulated data and are an upper bound for real data. | No hardware in this phase. | Hardware phase. |
| A-05 | Humidity is simulated as an environmental reading with no causal link to any fault class. | No defensible short-term electrical model. | - |
| A-06 | Fault dataset uses the physical fault models and ranges in `docs/fault_models.md` (F-01 to F-06). | No hardware in this phase. | Hardware phase: replace with measured fault data via the same CSV schema. |
| A-07 | In the MATLAB circuit, each 18-cell substring has a bypass diode with a 0.5 V drop, and shading covers one substring evenly. | Typical Schottky value and simplest partial shading. | Panel datasheet available, or uneven shading is studied. |
| A-08 | Dataset v2 raises V by 3 to 9 % when a contact opens partly; the MATLAB circuit gives 13 to 20 %. Kept as is, see `docs/matlab_simulation.md`. | Changing it needs a new dataset and retraining. | Next dataset version. |
