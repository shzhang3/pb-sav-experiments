"""Draw the numerical results and reconstruct the Allen–Cahn phase and error fields."""

import csv
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter, FixedLocator, FuncFormatter
import numpy as np
from allen_cahn import ROOT, RESULTS, METHODS
from ten_mode_curves import common_window, make_curves, summarize

FIGS = ROOT / "output" / "figures"
COLORS = {"SAV": "#272727", "PB-SAV": "#15659a", "MSAV": "#a74462"}
MARKERS = dict(zip(METHODS, ("o", "s", "D")))
RANK_LABEL = {r: f"rank-{r} PB-SAV" for r in (2, 4, 8, 10)}
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.labelsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "legend.fontsize": 8,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def read(name):
    with (RESULTS / name).open() as f:
        return list(csv.DictReader(f))


def save(fig, name):
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / (name + ".pdf"), bbox_inches="tight", pad_inches=0.06,
                metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def setup(ax):
    ax.grid(True, which="major", color="#d9dde0", linewidth=0.55)


def curve(ax, x, y, method):
    name = RANK_LABEL[2] if method == "PB-SAV" else method
    ax.loglog(
        x,
        y,
        marker=MARKERS[method],
        color=COLORS[method],
        label=name,
        markerfacecolor="white" if method != "SAV" else COLORS[method],
        markeredgewidth=1.1,
        ms=4.6,
        lw=1.4,
        ls="--" if method == "PB-SAV" else "-",
    )


def figure3():
    rows = [r for r in read("figure3.csv") if r["relaxation"] == "off"]
    for col, ylab, name in [
        ("final_l2", "Final absolute $L^2$ error", "figure_03a"),
        ("max_aux_defect", "Maximum auxiliary-variable error", "figure_03b"),
    ]:
        fig, ax = plt.subplots(figsize=(4.0, 2.65), layout="constrained")
        for method in METHODS:
            data = sorted(
                (r for r in rows if r["method"] == method), key=lambda r: float(r["dt"])
            )
            x = np.array([float(r["dt"]) for r in data])
            y = np.array([float(r[col]) for r in data])
            curve(ax, x, y, method)
        guide = (0.00045 if col == "final_l2" else 0.0008) * x / x[0]
        ax.loglog(x, guide, ":", color=".45", label=r"$O(\Delta t)$", lw=1.25)
        ax.set_xticks(x, ["1.25", "2.5", "5", "10"], fontsize=8)
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel(r"$\Delta t$ ($10^{-6}$)")
        ax.set_ylabel(ylab)
        setup(ax)
        ax.legend(loc="upper left")
        save(fig, name)


def cost():
    ac, ten = read("figure4_cost.csv"), read("ten_mode.csv")
    curves = make_curves(ten)
    left, right = common_window(curves)
    window = np.exp([left, right])
    visible_errors = [np.exp(y) for points in curves.values() for _, x, y in points if left <= x <= right]
    ylimits = (min(visible_errors) / 1.35, max(visible_errors) * 1.45)
    _, crossings = summarize(ten)
    fig, axes = plt.subplots(2, 2, figsize=(7.3, 4.9), layout="constrained")
    panels = [("(a) Allen–Cahn", None), ("(b) Balanced", "balanced"),
              ("(c) Mixed", "mixed"), ("(d) Low modes dominant", "low_dominant")]
    for ax, (title, case) in zip(axes.flat, panels):
        rows = ac if case is None else [r for r in ten if r["case"] == case]
        methods = METHODS if case is None else ("SAV", "PB-10")
        for key in methods:
            data = sorted((r for r in rows if r["method"] == key), key=lambda r: int(r["steps"]))
            method = "PB-SAV" if key == "PB-10" else key
            color, marker = COLORS[method], MARKERS[method]
            label = method if method != "PB-SAV" else RANK_LABEL[2 if case is None else 10]
            norm = "relative_l2" if case is None else "final_l2"
            x = [float(r["wall_ms"]) for r in data]
            y = [float(r[norm]) for r in data]
            ax.hlines(y, [float(r["wall_q25_ms"]) for r in data],
                      [float(r["wall_q75_ms"]) for r in data], color=color, alpha=.45, lw=.65)
            ax.loglog(x, y, color=color, label=label, marker=marker, mfc="white", mew=.7,
                      ms=2.6 if case is None else 2.1, lw=1.05,
                      ls="--" if method=="PB-SAV" else "-")
        ax.set_title(title,loc="left",fontsize=9.7)
        ax.set_ylabel(("Relative" if case is None else "Absolute")+r" $L^2$ error")
        if case is not None:
            ax.set(xlim=window, ylim=ylimits)
            for cross in (r for r in crossings if r["case"] == case):
                ax.plot(cross["wall_ms"], cross["final_l2"], marker="x", ms=6.5,
                        mew=1.25, color="#a34812", ls="none", zorder=6)
            if case == "balanced":
                hits = [r for r in crossings if r["case"] == case]
                if len(hits) == 1:
                    t, error = hits[0]["wall_ms"], hits[0]["final_l2"]
                    ax.annotate(f"≈ {t:.1f} ms", (t, error), xytext=(-10, -22),
                                textcoords="offset points", ha="right", fontsize=7.1,
                                color="#853d12", arrowprops=dict(arrowstyle="-", lw=.7,
                                color="#a34812", shrinkA=1, shrinkB=4))
        ticks = [x for x in (3, 5, 10, 30, 100, 300, 1000) if window[0] <= x <= window[1]] if case is not None else (1,3,10,30,60)
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.legend(loc="upper right",fontsize=7)
        setup(ax)
    fig.supxlabel("Median wall time (ms)",fontsize=9.5)
    save(fig, "figure_08")


def group_figures():
    rows = read("ten_mode_etdrk4.csv")
    fig, ax = plt.subplots(figsize=(4.5, 2.7),layout="constrained")
    for n, color, marker in [(8,"#15659a","o"),(4,"#c65619","s"),(2,"#087f68","^")]:
        subset = sorted((r for r in rows if r["case"]=="balanced" and int(r["steps"])==n),
                        key=lambda r:int(r["rank"]))
        ax.semilogy([int(r["rank"]) for r in subset], [float(r["final_l2_to_etdrk4"]) for r in subset],
                    marker=marker, ms=4, color=color, label=rf"$\Delta t={.5/n:g}$")
    ax.set(xlabel="Number of energy groups", ylabel=r"Final $L^2$ error vs. ETDRK4",xticks=[1,2,4,6,8,10])
    ax.legend(); setup(ax)
    save(fig,"figure_05")
    rows = read("figure6_groups.csv")
    fig, ax = plt.subplots(figsize=(4.4,2.7),layout="constrained")
    for rank,color,marker in [(1,COLORS["SAV"],"o"),(2,"#15659a","s"),(4,"#c65619","^"),(8,"#087f68","D")]:
        group = sorted((r for r in rows if int(r["r"])==rank),key=lambda r:float(r["dt"]))
        xs = [float(r["dt"]) for r in group]
        ax.loglog(xs,[float(r["final_l2_to_exact"]) for r in group],color=color,marker=marker,
                  mfc="white",ms=4,label="SAV" if rank==1 else RANK_LABEL[rank])
    ax.set_xticks(xs,["0.000625","0.00125","0.0025","0.005"],fontsize=8)
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set(xlabel=r"$\Delta t$",ylabel=r"Final absolute $L^2$ error")
    ax.legend(); setup(ax)
    save(fig,"figure_06")


def allen_cahn_fields():
    from allen_cahn import AllenCahn, etdrk4, integrate
    p = AllenCahn(128, .0009, "bands")
    ref = etdrk4(p,.006,2.5e-6)
    sav, pb = (integrate(p,m,8,.006)[0] for m in ("SAV","PB-SAV"))
    measured = {r["method"]:float(r["final_l2"]) for r in read("figure4_cost.csv") if r["steps"]=="8"}
    for name, field in [("SAV",sav),("PB-SAV",pb)]:
        np.testing.assert_allclose(p.l2(field-ref),measured[name],rtol=1e-10)
    fig = plt.figure(figsize=(7.1,4.15),layout="constrained")
    grid = fig.add_gridspec(2,5,width_ratios=[1,1,.055,1,.055])
    panels = [(0,0,p.initial,"Initial"),(0,1,ref,"Reference"),(1,0,sav,"SAV"),
              (1,1,pb,RANK_LABEL[2]),(0,3,sav-ref,"SAV error"),(1,3,pb-ref,"rank-2 error")]
    error_lim = max(abs(sav-ref).max(),abs(pb-ref).max())
    for i,j,field,title in panels:
        ax = fig.add_subplot(grid[i,j])
        lim = error_lim if j==3 else max(abs(ref).max(),abs(sav).max(),abs(pb).max(),1)
        im = ax.imshow(field,origin="lower",cmap="coolwarm" if j==3 else "RdBu_r",vmin=-lim,vmax=lim)
        ax.set(xticks=[],yticks=[])
        ax.set_title(title,fontsize=10,pad=3)
        if i==0 and j in (1,3):
            fig.colorbar(im,cax=fig.add_subplot(grid[:,j+1]))
    save(fig,"figure_04")


def adaptive():
    rows = read("adaptive_sensitivity.csv")
    fig, ax = plt.subplots(figsize=(3.95, 2.6), layout="constrained")
    for d, t, label, marker, color in (
        ("fixed1", "", "SAV", "o", "#272727"),
        ("fixed8", "", RANK_LABEL[8], "s", "#15659a"),
        ("predictor", "0.99", r"Adaptive, $\tau=0.99$", "D", "#a74462"),
    ):
        data = sorted(
            (r for r in rows if r["direction"] == d and r["tau"] == t),
            key=lambda r: float(r["dt"]),
        )
        x = [float(r["dt"]) for r in data]
        y = [float(r["final_l2"]) for r in data]
        ax.loglog(
            x,
            y,
            marker=marker,
            ms=4.5,
            mfc="white",
            lw=1.2,
            ls="--" if d == "predictor" else "-",
            color=color,
            label=label,
        )
    ax.set_xticks(x, ["0.000625", "0.00125", "0.0025", "0.005"], fontsize=8)
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(r"$\Delta t$")
    ax.set_ylabel("Final absolute $L^2$ error")
    setup(ax)
    ax.legend()
    save(fig, "figure_07a")
    hist = [
        r
        for r in read("adaptive_history.csv")
        if r["direction"] == "predictor"
        and r["tau"] == "0.99"
        and int(r["steps"]) == 200
    ]
    fig, ax = plt.subplots(figsize=(3.95, 2.6), layout="constrained")
    x = np.arange(201) / 200
    y = [int(r["active_groups"]) for r in hist]
    ax.step(x, [*y, y[-1]], where="post", color="#15659a", lw=1.5)
    ax.set(xlabel="Time", ylabel="Active groups", xlim=(0, 1))
    ax.set_yticks(range(min(y), max(y) + 1))
    ax.set_ylim(min(y) - 0.3, max(y) + 0.3)
    setup(ax)
    save(fig, "figure_07b")


if __name__ == "__main__":
    figure3()
    cost()
    group_figures()
    allen_cahn_fields()
    adaptive()
