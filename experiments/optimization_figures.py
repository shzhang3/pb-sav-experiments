#!/usr/bin/env python3
"""Draw the optimization figures from the recorded iteration histories."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.transforms import Bbox

from paper_figure_style import BLACK, BLUE, DASHED, PANEL_FIGSIZE, apply_paper_style


ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "output" / "figures"
CONVEX_HISTORY = ROOT / "results" / "quadratic_figure_history.csv"
LOWRANK_HISTORY = ROOT / "results" / "least_squares_figure_history.csv"
TINY = 1.0e-30
OBJECTIVE_PLOT_FLOOR = 1.0e-15
PANEL_MARKERSIZE = 3.2


apply_paper_style(legend_fontsize=7.0)


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def save_panel(fig: plt.Figure, stem: str, *, tight: bool = True) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / (stem + ".pdf")
    if tight:
        bounds = "tight"
    else:
        width, height = fig.get_size_inches()
        bounds = Bbox.from_bounds(0.0, 0.0, width, height)
    fig.savefig(out, dpi=300, bbox_inches=bounds, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def style_maps() -> dict[str, dict[str, object]]:
    # Color encodes method family; line style encodes whether q is relaxed.
    return {
        "SAV": dict(
            color=BLACK,
            linestyle=DASHED,
            marker="o",
            label="SAV",
            alpha=0.95,
            zorder=3,
        ),
        "relaxed SAV": dict(
            color=BLACK,
            linestyle="-",
            marker="o",
            label="relaxed SAV",
            alpha=0.95,
            zorder=4,
        ),
        "rank-2 PB-SAV": dict(
            color=BLUE,
            linestyle=DASHED,
            marker="s",
            label="rank-2 PB-SAV",
            alpha=0.95,
            zorder=3,
        ),
        "relaxed rank-2 PB-SAV": dict(
            color=BLUE,
            linestyle="-",
            marker="s",
            label="relaxed rank-2 PB-SAV",
            alpha=0.98,
            zorder=5,
        ),
    }


def plot_convex_objective(rows: list[dict[str, str]]) -> None:
    fig, ax = plt.subplots(figsize=PANEL_FIGSIZE)
    fig.subplots_adjust(left=0.19, right=0.985, bottom=0.18, top=0.97)
    styles = style_maps()
    for method in [
        "SAV",
        "relaxed SAV",
        "rank-2 PB-SAV",
        "relaxed rank-2 PB-SAV",
    ]:
        sub = [row for row in rows if row["method"] == method and int(row["iteration"]) >= 0]
        xs = [int(row["iteration"]) for row in sub]
        ys = [abs(float(row["objective_gap"])) for row in sub]
        ax.semilogy(
            xs,
            np.maximum(ys, OBJECTIVE_PLOT_FLOOR),
            markevery=55,
            markersize=PANEL_MARKERSIZE,
            **styles[method],
        )
    ax.set_xlabel("iteration")
    ax.set_ylabel(r"$|f(\phi^k)-f^\star|$")
    ax.set_ylim(5.0e-16, 2.0e1)
    ax.set_xlim(-5, 305)
    save_panel(fig, "figure_01a", tight=False)


def plot_convex_ratio(rows: list[dict[str, str]]) -> None:
    fig, ax = plt.subplots(figsize=PANEL_FIGSIZE)
    fig.subplots_adjust(left=0.19, right=0.985, bottom=0.18, top=0.97)
    styles = style_maps()
    for method in ["SAV", "relaxed SAV", "rank-2 PB-SAV", "relaxed rank-2 PB-SAV"]:
        sub = [row for row in rows if row["method"] == method and int(row["iteration"]) >= 1]
        xs = [int(row["iteration"]) for row in sub]
        ys = [max(float(row["q_over_Q"]), 1.0e-30) for row in sub]
        ax.plot(xs, ys, markevery=55, markersize=PANEL_MARKERSIZE, **styles[method])
    ax.axhline(1.0, color="#777777", linestyle=":", linewidth=1.05, zorder=1)
    ax.set_xlabel("iteration")
    ax.set_ylabel(r"$q^k/Q(\phi^k)$")
    ax.set_ylim(-0.03, 1.05)
    ax.set_xlim(-5, 305)
    save_panel(fig, "figure_01b", tight=False)


def plot_convex_legend() -> None:
    styles = style_maps()
    handles = []
    labels = []
    for method in ["SAV", "relaxed SAV", "rank-2 PB-SAV", "relaxed rank-2 PB-SAV"]:
        style = styles[method]
        handles.append(
            Line2D(
                [0],
                [0],
                color=style["color"],
                linestyle=style["linestyle"],
                marker=style["marker"],
                linewidth=mpl.rcParams["lines.linewidth"],
                markersize=PANEL_MARKERSIZE,
            )
        )
        labels.append(str(style["label"]))
    fig, ax = plt.subplots(figsize=(8.2, 0.42))
    fig.subplots_adjust(left=0.0, right=1.0, bottom=0.0, top=1.0)
    ax.axis("off")
    ax.legend(
        handles,
        labels,
        ncols=4,
        loc="center",
        bbox_to_anchor=(0.5, 0.5),
        frameon=True,
        framealpha=0.94,
        columnspacing=0.85,
        handlelength=4.2,
        handletextpad=0.55,
        borderpad=0.28,
        fontsize=8.1,
    )
    save_panel(fig, "figure_01_legend", tight=False)


def lowrank_styles() -> dict[str, dict[str, object]]:
    return {
        "relaxed SAV": dict(color=BLACK, linestyle="-", marker="o", label="relaxed SAV"),
        "relaxed rank-2 PB-SAV": dict(color=BLUE, linestyle="-", marker="s", label="relaxed rank-2 PB-SAV"),
    }


def plot_lowrank_metric_error(rows: list[dict[str, str]]) -> None:
    fig, ax = plt.subplots(figsize=PANEL_FIGSIZE)
    fig.subplots_adjust(left=0.19, right=0.985, bottom=0.18, top=0.97)
    styles = lowrank_styles()
    for method in ["relaxed SAV", "relaxed rank-2 PB-SAV"]:
        sub = [row for row in rows if row["method"] == method and int(row["iteration"]) >= 0]
        xs = [int(row["iteration"]) for row in sub]
        ys = [float(row["b_fro_error_to_e1_hessian"]) for row in sub]
        ax.semilogy(xs, np.maximum(ys, TINY), markevery=30, markersize=3.2, **styles[method])
        ax.scatter(
            [xs[0]],
            [max(ys[0], TINY)],
            s=22.0,
            marker=styles[method]["marker"],
            facecolors="white",
            edgecolors=styles[method]["color"],
            linewidths=1.1,
            zorder=8,
        )
    ax.set_xlabel("iteration")
    ax.set_ylabel("relative Frobenius error")
    ax.set_ylim(1.0e-13, 1.0)
    ax.set_xlim(-4, 204)
    ax.legend(frameon=True, framealpha=0.94, handlelength=2.2, fontsize=8.0, loc="lower right")
    save_panel(fig, "figure_02b", tight=False)


def plot_lowrank_objective(rows: list[dict[str, str]]) -> None:
    fig, ax = plt.subplots(figsize=PANEL_FIGSIZE)
    fig.subplots_adjust(left=0.19, right=0.985, bottom=0.18, top=0.97)
    styles = lowrank_styles()
    for method in ["relaxed SAV", "relaxed rank-2 PB-SAV"]:
        sub = [row for row in rows if row["method"] == method and int(row["iteration"]) >= 1]
        xs = [int(row["iteration"]) for row in sub]
        ys = [abs(float(row["objective_gap"])) for row in sub]
        ax.semilogy(xs, np.maximum(ys, TINY), markevery=30, markersize=3.4, **styles[method])
    ax.set_xlabel("iteration")
    ax.set_ylabel(r"$|f(\phi^k)-f^\star|$")
    ax.set_ylim(1.0e-20, 2.0)
    ax.legend(ncols=1, frameon=True, framealpha=0.94, handlelength=2.2, fontsize=8.0, loc="lower left")
    save_panel(fig, "figure_02a", tight=False)


def main() -> None:
    convex_rows = read_rows(CONVEX_HISTORY)
    lowrank_rows = read_rows(LOWRANK_HISTORY)
    plot_convex_legend()
    plot_convex_objective(convex_rows)
    plot_convex_ratio(convex_rows)
    plot_lowrank_metric_error(lowrank_rows)
    plot_lowrank_objective(lowrank_rows)


if __name__ == "__main__":
    main()
