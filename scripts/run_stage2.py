"""Stage 2: single-diode PV model - characteristics, MPP table and figures.

Run from the repository root (virtual environment active):
    python scripts/run_stage2.py

Writes:
    reports/metrics/stage2_fitted_parameters.json
    reports/metrics/stage2_pv_characteristics.csv
    reports/figures/stage2_iv_pv_vs_irradiance.png
    reports/figures/stage2_iv_pv_vs_temperature.png
    reports/figures/stage2_mpp_vs_irradiance.png
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from pvfd.plotting import BLUE_RAMP, INK_2, ORANGE_RAMP, apply_style
from pvfd.pv.mpp import find_mpp
from pvfd.pv.parameters import load_module_params
from pvfd.pv.single_diode import iv_curve, open_circuit_voltage, short_circuit_current

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "reports" / "figures"
MET = ROOT / "reports" / "metrics"
IRRADIANCES = [200, 400, 600, 800, 1000]   # W/m^2
TEMPERATURES = [25, 35, 45]                # degC (cell temperature)


def characteristics_table(model) -> pd.DataFrame:
    rows = []
    for t in TEMPERATURES:
        for g in IRRADIANCES:
            p = model.at(g, t)
            mpp = find_mpp(p)
            isc, voc = short_circuit_current(p), open_circuit_voltage(p)
            rows.append({
                "irradiance_wm2": g, "t_cell_c": t,
                "i_sc_a": isc, "v_oc_v": voc,
                "v_mp_v": mpp.v_mp, "i_mp_a": mpp.i_mp, "p_mp_w": mpp.p_mp,
                "fill_factor": mpp.p_mp / (isc * voc),
            })
    return pd.DataFrame(rows)


def plot_family(model, conditions, colors, labels, title, path):
    fig, (ax_iv, ax_pv) = plt.subplots(1, 2, figsize=(10, 4))
    for (g, t), color, label in zip(conditions, colors, labels):
        p = model.at(g, t)
        c, m = iv_curve(p), find_mpp(p)
        ax_iv.plot(c.voltage, c.current, color=color, label=label)
        ax_pv.plot(c.voltage, c.power, color=color, label=f"{label}  (P_mp {m.p_mp:.2f} W)")
        ax_iv.plot(m.v_mp, m.i_mp, "o", ms=6, color=color, mec="white", mew=1.5)
        ax_pv.plot(m.v_mp, m.p_mp, "o", ms=6, color=color, mec="white", mew=1.5)
    ax_iv.set(xlabel="Voltage (V)", ylabel="Current (A)", title="I–V characteristic")
    ax_pv.set(xlabel="Voltage (V)", ylabel="Power (W)", title="P–V characteristic")
    for ax in (ax_iv, ax_pv):
        ax.set_xlim(left=0)
        ax.set_ylim(bottom=0)
    ax_pv.legend(loc="upper left")
    fig.suptitle(title)
    fig.text(0.01, -0.07, "Dots mark the maximum power point. Simulated: single-diode model, "
             "generic 20 W 36-cell module (placeholder parameters).", fontsize=8, color=INK_2)
    fig.savefig(path)
    plt.close(fig)


def plot_mpp_vs_irradiance(table, path):
    fig, (ax_p, ax_v) = plt.subplots(1, 2, figsize=(10, 4))
    for t, color in zip(TEMPERATURES, ORANGE_RAMP):
        d = table[table.t_cell_c == t]
        ax_p.plot(d.irradiance_wm2, d.p_mp_w, "o-", color=color, label=f"{t} °C")
        ax_v.plot(d.irradiance_wm2, d.v_mp_v, "o-", color=color, label=f"{t} °C")
    ax_p.set(xlabel="Irradiance (W/m²)", ylabel="Maximum power (W)", title="P_mp is nearly proportional to G")
    ax_v.set(xlabel="Irradiance (W/m²)", ylabel="Voltage at MPP (V)", title="V_mp falls with temperature, rises slowly with G")
    ax_p.set_ylim(bottom=0)
    ax_v.legend(title="Cell temperature")
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    apply_style()
    FIG.mkdir(parents=True, exist_ok=True)
    MET.mkdir(parents=True, exist_ok=True)

    model = load_module_params()
    print(f"Module: {model.spec.name}  (n = {model.n} assumed)")
    print(f"  Iph_ref = {model.i_ph_ref:.5f} A   I0_ref = {model.i_0_ref:.4e} A")
    print(f"  Rs = {model.r_s:.4f} ohm   Rsh = {model.r_sh:.2f} ohm")
    (MET / "stage2_fitted_parameters.json").write_text(json.dumps(model.as_dict(), indent=2))

    table = characteristics_table(model)
    table.to_csv(MET / "stage2_pv_characteristics.csv", index=False, float_format="%.5f")
    with pd.option_context("display.float_format", "{:.3f}".format, "display.width", 120):
        print(table.to_string(index=False))

    plot_family(model, [(g, 25) for g in IRRADIANCES], BLUE_RAMP,
                [f"{g} W/m²" for g in IRRADIANCES],
                "Effect of irradiance at 25 °C cell temperature",
                FIG / "stage2_iv_pv_vs_irradiance.png")
    plot_family(model, [(1000, t) for t in TEMPERATURES], ORANGE_RAMP,
                [f"{t} °C" for t in TEMPERATURES],
                "Effect of cell temperature at 1000 W/m²",
                FIG / "stage2_iv_pv_vs_temperature.png")
    plot_mpp_vs_irradiance(table, FIG / "stage2_mpp_vs_irradiance.png")
    print(f"\nSaved figures to {FIG.relative_to(ROOT)}/ and metrics to {MET.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
