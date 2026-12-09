"""Summarize the piecewise log-linear curves drawn in the ten-mode panels."""
import csv
import math
from itertools import pairwise
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"
CASES = ("balanced", "mixed", "low_dominant")
METHODS = ("SAV", "PB-10")
CROSS_FIELDS = ("case", "wall_ms", "final_l2", "sav_n0", "sav_n1", "pb_n0", "pb_n1")


def make_curves(rows):
    curves = {}
    for case in CASES:
        for method in METHODS:
            data = (r for r in rows if (r["case"], r["method"]) == (case, method))
            curves[case, method] = sorted(
                (int(r["steps"]), math.log(float(r["wall_ms"])), math.log(float(r["final_l2"])))
                for r in data
            )
    return curves


def common_window(curves):
    spans = [(min(p[1] for p in points), max(p[1] for p in points))
             for points in curves.values()]
    lo, hi = max(a for a, b in spans), min(b for a, b in spans)
    if lo >= hi:
        raise ValueError("No wall-time interval is covered by all six curves")
    return lo, hi


def log_errors(segment, x):
    (_, x0, y0), (_, x1, y1) = segment
    if x0 == x1:
        return min(y0, y1), max(y0, y1)
    y = y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return y, y


def summarize(rows):
    curves = make_curves(rows)
    xmin, xmax = common_window(curves)
    summaries, crossings = [], []
    for case in CASES:
        differences, intersections = [], []
        for sav in pairwise(curves[case, "SAV"]):
            for pb in pairwise(curves[case, "PB-10"]):
                slo, shi = sorted(p[1] for p in sav)
                plo, phi = sorted(p[1] for p in pb)
                lo, hi = max(xmin, slo, plo), min(xmax, shi, phi)
                if lo > hi:
                    continue
                deltas = []
                for x in (lo, hi):
                    s0, s1 = log_errors(sav, x)
                    p0, p1 = log_errors(pb, x)
                    differences.extend((p0 - s1, p1 - s0))
                    deltas.append(p0 - s0)
                    if max(s0, p0) <= min(s1, p1):
                        intersections.append((x, max(s0, p0), sav, pb))
                d0, d1 = deltas
                if lo < hi and d0 * d1 < 0:
                    x = lo - (hi - lo) * d0 / (d1 - d0)
                    intersections.append((x, log_errors(sav, x)[0], sav, pb))
        roots = []
        for x, y, sav, pb in sorted(intersections):
            if roots and math.isclose(x, roots[-1][0], abs_tol=1e-12) and math.isclose(y, roots[-1][1], abs_tol=1e-12):
                continue
            roots.append((x, y))
            crossings.append(dict(zip(CROSS_FIELDS, (case, math.exp(x), math.exp(y),
                                                      sav[0][0], sav[1][0], pb[0][0], pb[1][0]))))
        summaries.append(dict(case=case, common_min_ms=math.exp(xmin), common_max_ms=math.exp(xmax),
                              min_pb_over_sav=math.exp(min(differences)),
                              max_pb_over_sav=math.exp(max(differences)), crossings=len(roots)))
    return summaries, crossings


def write_csv(path, rows, fields):
    with path.open("w", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    with (RESULTS / "ten_mode.csv").open(newline="") as source:
        summary, crosses = summarize(list(csv.DictReader(source)))
    write_csv(RESULTS / "ten_mode_curve_summary.csv", summary, list(summary[0]))
    write_csv(RESULTS / "ten_mode_crossings.csv", crosses, CROSS_FIELDS)


if __name__ == "__main__":
    main()
