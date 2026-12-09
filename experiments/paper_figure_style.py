"""Shared style settings for rank-r SAV manuscript figures."""

from __future__ import annotations

import matplotlib as mpl


BLACK = "#111111"
BLUE = "#0072B2"
ORANGE = "#D55E00"
GREEN = "#009E73"
PURPLE = "#CC79A7"
GRAY = "#777777"
LIGHT_GRID = "#D9D9D9"

DASHED = (0, (8, 4))
DOTTED = (0, (1.4, 2.2))

PANEL_FIGSIZE = (5.45, 3.35)
ENERGY_FIGSIZE = (5.6, 3.25)


def apply_paper_style(*, legend_fontsize: float = 8.0) -> None:
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "mathtext.fontset": "cm",
            "axes.labelsize": 11.0,
            "axes.titlesize": 10.5,
            "xtick.labelsize": 10.0,
            "ytick.labelsize": 10.0,
            "legend.fontsize": legend_fontsize,
            "lines.linewidth": 1.95,
            "axes.linewidth": 0.85,
            "axes.grid": True,
            "grid.color": LIGHT_GRID,
            "grid.linestyle": ":",
            "grid.alpha": 0.45,
            "grid.linewidth": 0.55,
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
