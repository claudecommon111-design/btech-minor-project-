"""Stage 1: every project module can be imported."""
import importlib

import pytest

MODULES = [
    "pvfd", "pvfd.config",
    "pvfd.pv.single_diode", "pvfd.pv.parameters", "pvfd.pv.mpp",
    "pvfd.mppt.perturb_observe", "pvfd.mppt.incremental_conductance",
    "pvfd.datagen.scenarios", "pvfd.datagen.generate_dataset",
    "pvfd.ml.preprocessing", "pvfd.ml.train", "pvfd.ml.evaluate",
]


@pytest.mark.parametrize("name", MODULES)
def test_module_imports(name):
    importlib.import_module(name)
