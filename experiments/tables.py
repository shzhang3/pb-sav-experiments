"""Build the manuscript tables from the saved numerical results."""

import csv
from adaptive_rhs import accepted_counts
from allen_cahn import ROOT, RESULTS, METHODS

TEX = ROOT / "output" / "tables"


def read(name):
    with (RESULTS / name).open() as f:
        return list(csv.DictReader(f))


def finite_rank_rows():
    errors = {
        (row["case"], int(row["rank"]), int(row["steps"])): float(row["final_l2_to_etdrk4"])
        for row in read("ten_mode_etdrk4.csv")
    }
    rows = [
        r"\begin{tabular}{lccc}",
        r"\toprule",
        r"case & \(\Delta t=0.0625\) & \(\Delta t=0.125\) & \(\Delta t=0.25\) \\",
        r"\midrule",
    ]
    cases = (("balanced", "balanced"), ("mixed", "mixed"), ("low_dominant", "low modes dominant"))
    for case, label in cases:
        ratios = [errors[case, 10, n] / errors[case, 1, n] for n in (8, 4, 2)]
        values = [f"${value:.3f}$" for value in ratios]
        rows.append(" & ".join([label, *values]) + r" \\")
    rows.extend([r"\bottomrule", r"\end{tabular}"])
    (TEX / "table_01.tex").write_text("\n".join(rows) + "\n")


def main():
    TEX.mkdir(parents=True, exist_ok=True)
    finite_rank_rows()
    runs = {(r["method"], int(r["steps"])): r for r in read("figure4_cost.csv")}
    equal_steps = [runs[method, 8] for method in METHODS]
    tolerance = [
        min((row for (m, _), row in runs.items()
             if m == method and float(row["relative_l2"]) <= 0.03),
            key=lambda row: float(row["wall_ms"]))
        for method in METHODS
    ]
    groups = [
        ("Eight steps", equal_steps),
        (r"\multirow{3}{*}{\shortstack[l]{Error at most\\\(3\%\)}}", tolerance),
        (r"\multirow{2}{*}{\shortstack[l]{Comparable\\wall times}}", [runs["SAV", 13], runs["PB-SAV", 8]]),
    ]
    lines = []
    for idx, (label, rows) in enumerate(groups):
        if idx:
            lines.append(r"\midrule")
        for j, r in enumerate(rows):
            cells = [
                label if j == 0 else "",
                r"rank-$2$ PB-SAV" if r["method"] == "PB-SAV" else r["method"],
                r["steps"],
                r["base_inverse_calls"],
                f"{100 * float(r['relative_l2']):.3f}",
                f"{float(r['max_aux_defect']):.3f}",
                f"{float(r['wall_ms']):.3f}",
            ]
            lines.append(" & ".join(cells) + r" \\")
    preamble = [
        r"\begin{tabular}{llrrrrr}",
        r"\toprule",
        r"Comparison & Method & Steps & \shortstack{Applications\\of \(K^{-1}\)} & \shortstack{Trajectory\\error (\%)} & \shortstack{Auxiliary-\\variable error} & \shortstack{Wall time\\(ms)}\\",
        r"\midrule",
    ]
    (TEX / "table_02.tex").write_text(
        "\n".join(preamble + lines + [r"\bottomrule", r"\end{tabular}"]) + "\n"
    )
    lines = []
    labels = dict(
        fixed1="SAV",
        fixed8=r"rank-$8$ PB-SAV",
        predictor="SAV predictor",
        previous="Previous increment",
    )
    counts = accepted_counts()
    for row in read("adaptive_sensitivity.csv"):
        if int(row["steps"]) != 200:
            continue
        if (row["direction"], row["tau"]) in (
            ("predictor", "0.9"),
            ("previous", "0.9"),
        ):
            lines.append(r"\midrule")
        cells = [
            labels[row["direction"]],
            f"{float(row['tau']):.2f}" if row["tau"] else "--",
            f"{float(row['final_l2']):.6f}",
            f"{float(row['mean_groups']):.3f}",
            str(counts[row["direction"],row["tau"],row["steps"]]),
            row["switches"],
            f"{float(row['peak_reduced_condition']):.3f}",
            f"{float(row['wall_ms']):.1f}",
        ]
        lines.append(" & ".join(cells) + r" \\")
    preamble = [
        r"\begin{tabular}{lrrrrrrr}",
        r"\toprule",
        r"Update & \(\tau\) & Error & \shortstack{Mean\\groups} & \shortstack{Applications\\of \(K^{-1}\)} & Switches & \(\kappa_{\max}\) & \shortstack{Wall time\\(ms)}\\",
        r"\midrule",
    ]
    (TEX / "table_03.tex").write_text(
        "\n".join(preamble + lines + [r"\bottomrule", r"\end{tabular}"]) + "\n"
    )


if __name__ == "__main__":
    main()
