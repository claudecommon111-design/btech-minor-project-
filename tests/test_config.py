"""Stage 1 tests: the shared parameter file is valid and physically consistent."""
import pytest

from pvfd.config import get_module, load_config

CFG = load_config()


def test_active_module_loads_with_all_required_values():
    module = get_module()
    assert module["name"] == CFG["active_module"]


def test_unknown_module_raises():
    with pytest.raises(KeyError):
        get_module("does_not_exist")


@pytest.mark.parametrize("name", list(CFG["modules"]))
def test_datasheet_points_are_consistent(name):
    m = CFG["modules"][name]
    # The MPP lies inside the I-V rectangle bounded by Isc and Voc.
    assert 0 < m["v_mp_v"] < m["v_oc_v"]
    assert 0 < m["i_mp_a"] < m["i_sc_a"]
    # Rated power equals Vmp * Imp within 1 %.
    assert m["v_mp_v"] * m["i_mp_a"] == pytest.approx(m["p_max_w"], rel=0.01)
    # Fill factor of crystalline silicon modules is typically about 0.70-0.85.
    ff = m["p_max_w"] / (m["v_oc_v"] * m["i_sc_a"])
    assert 0.65 < ff < 0.87, f"fill factor {ff:.3f} is implausible"
