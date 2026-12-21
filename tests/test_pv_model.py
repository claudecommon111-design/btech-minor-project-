"""Stage 2 validation of the single-diode PV model."""
import numpy as np
import pytest

from pvfd.pv.mpp import find_mpp
from pvfd.pv.parameters import extract_parameters, load_module_params
from pvfd.pv.single_diode import (current, iv_curve, open_circuit_voltage,
                                  short_circuit_current)


@pytest.fixture(scope="module")
def model():
    return load_module_params()


def test_extracted_parameters_are_physical(model):
    assert model.r_s >= 0
    assert model.r_sh > 10 * model.spec.v_mp / model.spec.i_mp   # shunt >> load-scale resistance
    assert 0 < model.i_0_ref < 1e-5


def test_stc_reproduces_datasheet_points(model):
    p, s = model.at(1000, 25), model.spec
    assert short_circuit_current(p) == pytest.approx(s.i_sc, rel=1e-3)
    assert open_circuit_voltage(p) == pytest.approx(s.v_oc, rel=1e-3)
    mpp = find_mpp(p)
    assert mpp.v_mp == pytest.approx(s.v_mp, rel=0.01)
    assert mpp.i_mp == pytest.approx(s.i_mp, rel=0.01)
    assert mpp.p_mp == pytest.approx(s.p_max, rel=0.01)


@pytest.mark.parametrize("g", [200, 400, 600, 800, 1000])
@pytest.mark.parametrize("t", [25, 35, 45])
def test_solution_satisfies_equation_and_endpoints(model, g, t):
    p = model.at(g, t)
    v = np.linspace(0, open_circuit_voltage(p), 50)
    i = current(v, p)
    residual = p.i_ph - p.i_0 * np.expm1((v + i * p.r_s) / p.a) - (v + i * p.r_s) / p.r_sh - i
    assert np.max(np.abs(residual)) < 1e-9
    assert abs(current(open_circuit_voltage(p), p)[0]) < 1e-9     # I(Voc) = 0


@pytest.mark.parametrize("g,t", [(200, 25), (600, 35), (1000, 45)])
def test_mpp_is_the_maximum_of_a_dense_sweep(model, g, t):
    p = model.at(g, t)
    curve = iv_curve(p, n_points=5000)
    mpp = find_mpp(p)
    assert mpp.p_mp >= curve.power.max() - 1e-9
    assert mpp.p_mp == pytest.approx(curve.power.max(), rel=1e-4)


def test_more_irradiance_gives_more_current_and_power(model):
    gs = [200, 400, 600, 800, 1000]
    isc = [short_circuit_current(model.at(g, 25)) for g in gs]
    pmp = [find_mpp(model.at(g, 25)).p_mp for g in gs]
    assert np.all(np.diff(isc) > 0) and np.all(np.diff(pmp) > 0)
    assert isc[-1] / isc[0] == pytest.approx(5.0, rel=0.01)     # Isc proportional to G


def test_temperature_lowers_voc_and_raises_isc(model):
    p25, p45 = model.at(1000, 25), model.at(1000, 45)
    assert open_circuit_voltage(p45) < open_circuit_voltage(p25)
    assert short_circuit_current(p45) > short_circuit_current(p25)
    assert find_mpp(p45).p_mp < find_mpp(p25).p_mp
    dvoc_dt = (open_circuit_voltage(p45) - open_circuit_voltage(p25)) / 20
    assert dvoc_dt == pytest.approx(model.spec.k_v, rel=0.05)    # follows datasheet Kv


def test_dark_panel_gives_no_power(model):
    assert find_mpp(model.at(0, 25)).p_mp == 0.0


@pytest.mark.parametrize("g,t", [(-10, 25), (1000, 150), (float("nan"), 25)])
def test_invalid_conditions_raise(model, g, t):
    with pytest.raises(ValueError):
        model.at(g, t)


def test_negative_voltage_raises(model):
    with pytest.raises(ValueError):
        current(-1.0, model.at(1000, 25))


def test_impossible_ideality_factor_is_reported(model):
    with pytest.raises(RuntimeError):
        extract_parameters(model.spec, n=1.6)
