"""Stage 1 environment check (Python only).

Run from the repository root with the virtual environment active:
    python scripts/check_env.py
Exits with code 0 when everything required is present, 1 otherwise.
"""
from __future__ import annotations

import importlib
import platform
import shutil
import sys

MIN_PYTHON = (3, 11)

# import name -> pip name
REQUIRED = {
    "numpy": "numpy", "scipy": "scipy", "pandas": "pandas", "matplotlib": "matplotlib",
    "sklearn": "scikit-learn", "xgboost": "xgboost", "joblib": "joblib",
    "plotly": "plotly", "streamlit": "streamlit", "notebook": "jupyter", "pytest": "pytest",
}
PROJECT_MODULES = ["pvfd.config", "pvfd.pv.single_diode", "pvfd.mppt.perturb_observe",
                   "pvfd.datagen.generate_dataset", "pvfd.ml.train"]


def main() -> int:
    ok = True
    print(f"OS:      {platform.system()} {platform.release()} ({platform.machine()})")
    print(f"Python:  {sys.version.split()[0]}  [{sys.executable}]")
    if sys.version_info < MIN_PYTHON:
        print(f"  FAIL  Python {MIN_PYTHON[0]}.{MIN_PYTHON[1]}+ required")
        ok = False
    if sys.prefix == sys.base_prefix:
        print("  FAIL  virtual environment not active: run `source .venv/bin/activate`")
        ok = False

    print("\nPackages:")
    for module, pip_name in REQUIRED.items():
        try:
            mod = importlib.import_module(module)
            print(f"  ok    {pip_name:<13} {getattr(mod, '__version__', '?')}")
        except Exception as exc:
            print(f"  FAIL  {pip_name:<13} {type(exc).__name__}: {exc}")
            ok = False

    print("\nProject package:")
    for name in PROJECT_MODULES:
        try:
            importlib.import_module(name)
            print(f"  ok    {name}")
        except Exception as exc:
            print(f"  FAIL  {name}: {exc}  (did you run `pip install -e .`?)")
            ok = False
    try:
        from pvfd.config import get_module
        m = get_module()
        print(f"  ok    config: '{m['name']}', Pmax {m['p_max_w']} W, "
              f"Voc {m['v_oc_v']} V, Isc {m['i_sc_a']} A")
    except Exception as exc:
        print(f"  FAIL  config: {type(exc).__name__}: {exc}")
        ok = False

    print("\nTools:")
    for tool in ("git", "code"):
        path = shutil.which(tool)
        print(f"  {'ok  ' if path else 'WARN'}  {tool:<5} {path or 'not found on PATH'}")
        ok = ok and (tool != "git" or bool(path))

    print("\nRESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
