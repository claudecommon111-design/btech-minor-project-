"""Load the shared PV parameter file (config/pv_params.json).

This is the only place the code reads PV parameters from, so the PV model and
the dataset generator always use the same numbers.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = REPO_ROOT / "config" / "pv_params.json"

# Keys every module entry must provide, with their units in the name.
REQUIRED_MODULE_KEYS = (
    "p_max_w", "v_mp_v", "i_mp_a", "v_oc_v", "i_sc_a",
    "n_cells_series", "k_isc_pct_per_k", "k_voc_pct_per_k", "noct_c",
)


def load_config(path: Path | str = CONFIG_PATH) -> dict[str, Any]:
    """Return the whole configuration as a dictionary."""
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def get_module(name: str | None = None, path: Path | str = CONFIG_PATH) -> dict[str, Any]:
    """Return one module's parameters; defaults to `active_module`.

    Raises KeyError if the module or a required parameter is missing, so a
    typo in the JSON fails loudly instead of silently producing a wrong curve.
    """
    cfg = load_config(path)
    name = name or cfg["active_module"]
    if name not in cfg["modules"]:
        raise KeyError(f"module '{name}' not in {path}; available: {list(cfg['modules'])}")
    module = dict(cfg["modules"][name])
    missing = [k for k in REQUIRED_MODULE_KEYS if module.get(k) is None]
    if missing:
        raise KeyError(f"module '{name}' is missing values for: {missing}")
    module["name"] = name
    return module
