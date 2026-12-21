"""Shared Matplotlib style for report figures (static PNGs)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")   # file output only; works without a display
import matplotlib.pyplot as plt  # noqa: E402

INK = "#191919"
INK_2 = "#666666"
GRID = "#e6e6e6"
# Ordinal ramps: light -> dark means low -> high.
BLUE_RAMP = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96"]   # irradiance
ORANGE_RAMP = ["#f9a77c", "#f47230", "#b84a14"]                      # temperature
CATEGORICAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]


def apply_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
        "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
        "axes.edgecolor": INK_2, "axes.labelcolor": INK, "axes.titlecolor": INK,
        "xtick.color": INK_2, "ytick.color": INK_2,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 2.0, "legend.frameon": False,
    })
