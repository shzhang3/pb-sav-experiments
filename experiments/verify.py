"""Numerical cross-checks independent of the low-rank update formulas."""

from collections import defaultdict
import csv
import json
import numpy as np
from allen_cahn import (
    AllenCahn,
    AREA,
    ETA,
    METHODS,
    RESULTS,
    metric_vectors,
    state_step,
)
from adaptive_ch import CHGrid


def check_ac():
    rng = np.random.default_rng(4146)
    errors = []
    for case in ("smooth", "bands"):
        model = AllenCahn(8, 0.0016, case)
        shape = (8, 8)
        u = model.initial + 0.025 * rng.normal(size=shape)
        k = np.fft.fftfreq(8, d=1 / 8)
        k2 = k[:, None] ** 2 + k[None, :] ** 2
        basis = np.eye(u.size).reshape(-1, *shape)
        laplacian = (
            np.fft.ifft2(k2 * np.fft.fft2(basis), axes=(-2, -1))
            .real.reshape(u.size, u.size)
            .T
        )
        htime = 1e-4
        for method in METHODS:
            metric = metric_vectors(model, u, method)
            q, qs, total, cols = metric
            aux = qs * np.array([0.91, 1.08]) if method == "MSAV" else 0.96 * q
            h = cols.reshape(len(cols), -1)
            weighted = aux @ h if method == "MSAV" else aux / q * total.ravel()
            matrix = laplacian + model.cell / 2 * h.T @ h
            delta = np.linalg.solve(
                np.eye(u.size) + htime * matrix,
                -htime * (laplacian @ u.ravel() + weighted),
            )
            if method == "MSAV":
                updated = aux + 0.5 * model.cell * h @ delta
            else:
                updated = aux + 0.5 * model.cell * np.dot(total.ravel(), delta) / q
            tested, aux_test = state_step(
                model, u, aux, metric, method, htime, 1 / (1 + htime * model.k2)
            )
            errors.extend(
                [
                    np.max(abs(tested.ravel() - u.ravel() - delta)),
                    np.max(abs(updated - aux_test)),
                ]
            )
    if max(errors) > 1e-11:
        raise ArithmeticError(errors)
    return max(errors)


def check_ch():
    # In this linear problem the eight initial trigonometric modes are invariant.
    # Integrate an independent dense system in their orthonormal coordinates.
    grid = CHGrid()
    k2 = np.array([1, 4, 25, 53, 125, 277, 445, 610])
    coeff = np.array([0.16, 0.14, 0.12, 0.10, 0.08, 0.06, 0.05, 0.04]) * np.sqrt(
        AREA / 2
    )
    band = np.searchsorted(grid.edges, k2)
    kernel = 20 / (1 + 0.2**2 * k2)
    exact = coeff * np.exp(-k2 * (grid.eps2 * k2 + kernel))
    G = -np.diag(k2)
    L = np.diag(grid.eps2 * k2)
    hist = read("adaptive_history.csv")
    summaries = read("adaptive_sensitivity.csv")
    worst_error = 0.0
    worst_condition = 0.0
    worst_capture = 0.0
    for mode, tau in (("fixed8", ""), ("predictor", "0.99"), ("previous", "0.95")):
        records = [
            row
            for row in hist
            if row["direction"] == mode and row["tau"] == tau and row["steps"] == "200"
        ]
        assert len(records) == 200
        x = coeff.copy()
        aux = np.sqrt(0.5 * np.dot(x, kernel * x) + 8 * ETA)
        prev = None
        for row in records:
            groups = [
                [int(i) - 1 for i in g.split(",")] for g in row["groups"].split("|")
            ]
            qfine = np.bincount(band, weights=0.5 * kernel * x * x, minlength=8) + ETA
            total = kernel * x
            q = np.sqrt(qfine.sum())
            h = np.array(
                [total * np.isin(band, g) / np.sqrt(qfine[g].sum()) for g in groups]
            )
            dt = 0.005
            rhs = dt * G @ (L @ x + aux / q * total)
            system = np.eye(8) - dt * G @ (L + h.T @ h / 2)
            delta = np.linalg.solve(system, rhs)
            schur = np.eye(len(h)) - h @ np.linalg.solve(
                np.eye(8) - dt * G @ L, dt * G @ h.T / 2
            )
            worst_condition = max(
                worst_condition,
                abs(float(row["reduced_condition"]) - np.linalg.cond(schur)),
            )
            if mode != "fixed8":
                if mode == "predictor" or prev is None:
                    predictor_matrix = np.eye(8) - dt * G @ (
                        L + np.outer(total, total) / (2 * q * q)
                    )
                    psi = np.linalg.solve(predictor_matrix, rhs)
                else:
                    psi = prev
                a = np.bincount(band, weights=total * psi, minlength=8)
                y = a / qfine
                full = np.dot(qfine, (y - a.sum() / qfine.sum()) ** 2)
                lost = sum(
                    np.dot(qfine[g], (y[g] - a[g].sum() / qfine[g].sum()) ** 2)
                    for g in groups
                )
                capture = 1 - lost / full if full else 1.0
                worst_capture = max(
                    worst_capture, abs(float(row["retained_fraction"]) - capture)
                )
                assert capture + 1e-10 >= float(tau)
            x += delta
            aux += np.dot(total, delta) / (2 * q)
            prev = delta
        reported = next(
            row
            for row in summaries
            if row["direction"] == mode and row["tau"] == tau and row["steps"] == "200"
        )
        worst_error = max(
            worst_error, abs(np.linalg.norm(x - exact) - float(reported["final_l2"]))
        )
    if max(worst_error, worst_condition, worst_capture) > 1e-9:
        raise ArithmeticError((worst_error, worst_condition, worst_capture))
    return dict(
        dense_ch_final_error_difference=worst_error,
        dense_ch_condition_difference=worst_condition,
        dense_ch_directional_retention_difference=worst_capture,
    )


def read(name):
    with (RESULTS / name).open() as f:
        return list(csv.DictReader(f))


def check_timing_summary(rows, raw_name, keys, repeats):
    """Recompute each published timing median and interquartile range."""
    samples = defaultdict(dict)
    for row in read(raw_name):
        key = tuple(row[field] for field in keys)
        repeat = int(row["repeat"])
        assert repeat not in samples[key]
        samples[key][repeat] = float(row["wall_ms"])
    assert len(samples) == len(rows)
    for row in rows:
        key = tuple(row[field] for field in keys)
        times = samples[key]
        assert set(times) == set(range(1, repeats + 1))
        assert min(times.values()) > 0
        quantiles = np.quantile(list(times.values()), [0.25, 0.5, 0.75])
        saved = [float(row[name]) for name in ("wall_q25_ms", "wall_ms", "wall_q75_ms")]
        np.testing.assert_allclose(quantiles, saved, rtol=1e-12)


def check_comparisons():
    from ten_mode_solver import MODE_SHIFT, SPEC_LIBRARY
    from ten_mode import ten_mode_setup, SAV_STEPS, TEN_GROUP_STEPS
    from adaptive_rhs import accepted_counts
    from adaptive_ch import integrate
    rows = read("ten_mode.csv")
    assert len(rows) == 3*(len(SAV_STEPS)+len(TEN_GROUP_STEPS))
    endpoints = {(r["case"],r["method"],int(r["steps"])): r for r in rows}
    assert len(endpoints)==len(rows)
    for case in ("balanced","mixed","low_dominant"):
        for method,expected in (("SAV",SAV_STEPS),("PB-10",TEN_GROUP_STEPS)):
            assert sorted(n for c,m,n in endpoints if (c,m)==(case,method))==list(expected)
    for r in rows:
        samples = [float(v) for k,v in r.items() if k.startswith("repeat_")]
        assert len(samples) == 9
        np.testing.assert_allclose(np.quantile(samples,[.25,.5,.75]),
            [float(r[k]) for k in ("wall_q25_ms","wall_ms","wall_q75_ms")],rtol=1e-12)
    lam = .01*np.array([1,1,5,5,13,10,17,10,29,20])
    gamma, a = np.linspace(9,4.5,10), np.linspace(1.25,.80,10)
    def modal_error(case, groups, n):
        p = np.array(SPEC_LIBRARY[case].coeffs)
        rate = gamma*a*a-lam
        exact = p*np.exp(rate*.5)/np.sqrt(1+gamma*p*p*np.expm1(rate)/rate)
        dt = .5/n
        inv = 1/(1+dt*lam)
        blocks = np.array_split(np.arange(10),groups)
        starts = [g[0] for g in blocks]
        ids = np.repeat(np.arange(groups),[len(g) for g in blocks])
        weights = gamma*(p*p-a*a)**2/4 + MODE_SHIFT
        q = np.sqrt(weights.sum())
        for _ in range(n):
            diff = p*p-a*a
            weights = np.add.reduceat(gamma*diff**2/4+MODE_SHIFT,starts)
            target = np.sqrt(weights.sum())
            force = gamma*diff*p
            base = -dt*inv*(lam*p+q/target*force)
            scale = np.add.reduceat(force*base,starts)/(
                weights + .5*dt*np.add.reduceat(force**2*inv,starts))
            delta = base-.5*dt*inv*force*scale[ids]
            p += delta
            q += .5*np.dot(force,delta)/target
        return np.linalg.norm(p-exact)
    worst = max(abs(modal_error(c,1 if m=="SAV" else int(m.split("-")[1]),n)-float(r["final_l2"]))
                for (c,m,n),r in endpoints.items())
    etdrk = read("ten_mode_etdrk4.csv")
    expected = {(case, groups, n) for case in ("balanced", "mixed", "low_dominant")
                for groups in (range(1, 11) if case == "balanced" else (1, 10))
                for n in (2, 4, 8)}
    assert {(r["case"], int(r["rank"]), int(r["steps"])) for r in etdrk} == expected
    reference_difference = max(abs(float(r["final_l2_to_etdrk4"]) -
                                   modal_error(r["case"], int(r["rank"]), int(r["steps"])))
                               for r in etdrk)
    run, err, _, _ = ten_mode_setup()
    for r in read("ten_mode_equal_error.csv"):
        c, n = r["case"], int(r["first_sav_steps"])
        goal = float(r["pb_final_l2"])
        assert all(modal_error(c,1,j)>goal for j in range(1,n))
        assert modal_error(c,1,n)<=goal
        for m,j,expected in [("PB-10",8,goal),("SAV",34,float(endpoints[c,"SAV",34]["final_l2"])),
                             ("SAV",n,float(r["sav_final_l2"]))]:
            np.testing.assert_allclose(err(c,run(c,m,j)),expected,rtol=2e-10,atol=1e-11)
    for c in ("balanced", "mixed", "low_dominant"):
        for method, n in (("PB-10",16), ("PB-10",32), ("PB-10",256), ("SAV",1280)):
            np.testing.assert_allclose(err(c,run(c,method,n)),float(endpoints[c,method,n]["final_l2"]),
                                       rtol=2e-10,atol=1e-11)
    from ten_mode_curves import summarize
    intervals, intersections = summarize(rows)
    for name, fresh in (("ten_mode_curve_summary.csv", intervals), ("ten_mode_crossings.csv", intersections)):
        saved = read(name)
        assert len(saved) == len(fresh)
        for expected, actual in zip(fresh, saved):
            assert expected["case"] == actual["case"]
            for key in expected.keys() - {"case"}:
                np.testing.assert_allclose(float(actual[key]), expected[key], rtol=1e-10, atol=1e-12)
    for r in intersections:
        for method, prefix in (("SAV","sav"), ("PB-10","pb")):
            n0, n1 = r[prefix+"_n0"], r[prefix+"_n1"]
            a, b = (endpoints[r["case"], method, n] for n in (n0,n1))
            x1, x2 = (float(u["wall_ms"]) for u in (a,b))
            assert min(x1,x2) - 1e-10 <= r["wall_ms"] <= max(x1,x2) + 1e-10
            if x1!=x2:
                t = np.log(r["wall_ms"] / x1) / np.log(x2 / x1)
                e1, e2 = (float(u["final_l2"]) for u in (a,b))
                np.testing.assert_allclose(e1*(e2/e1)**t, r["final_l2"], rtol=2e-10)
    assert max(worst,reference_difference)<3e-10
    counts = accepted_counts()
    grid = CHGrid()
    for r in read("adaptive_matched_rhs.csv"):
        count = counts[r["direction"],r["tau"],r["adaptive_steps"]]
        sav_steps = int(r["sav_steps"])
        assert count==int(r["adaptive_accepted_rhs"]) and 0<=count-2*sav_steps<=1
        u,_ = integrate(grid,sav_steps,"fixed1",.99)
        np.testing.assert_allclose(grid.l2(u-grid.exact),float(r["sav_final_l2"]),rtol=1e-10)
    ac = {(r["method"],int(r["steps"])):r for r in read("figure4_cost.csv")}
    ns = sorted(n for m,n in ac if m=="SAV")
    ratios = [float(ac["PB-SAV",n]["final_l2"])/float(ac["SAV",n]["final_l2"]) for n in ns]
    # Compare every overlapping pair of log-log segments, including local timing reversals.
    def segments(method):
        pts=[np.log([float(ac[method,n][k]) for k in ("wall_ms","relative_l2")]) for n in ns]
        return list(zip(pts,pts[1:]))
    def line(segment,x):
        (a,b),(c,d)=segment
        return min(b,d) if a==c else b+(d-b)*(x-a)/(c-a)
    gaps=[]
    for pb in segments("PB-SAV"):
        for sav in segments("SAV"):
            xp=sorted(point[0] for point in pb)
            xs=sorted(point[0] for point in sav)
            a,b=max(xp[0],xs[0]),min(xp[1],xs[1])
            if a<=b:
                gaps.extend(np.exp(line(pb,x)-line(sav,x)) for x in (a,b))
    return dict(ten_mode_etdrk4_errors_checked=len(etdrk),ten_mode_configurations=len(rows),
                ten_mode_refined_full_grid_replays=12, ten_mode_curve_crossings=len(intersections),
                ten_mode_largest_modal_error_difference=worst,ten_mode_largest_etdrk4_difference=reference_difference,
                allen_cahn_fourier_split_same_step_ratio_range=[min(ratios),max(ratios)],
                allen_cahn_fourier_split_minimum_pb_over_sav_curve_ratio=min(gaps),adaptive_matched_rhs_rows=8)


def main():
    ac = read("figure3.csv")
    baseline = [r for r in ac if r["relaxation"] == "off"]
    work = read("figure4_cost.csv")
    ch = read("adaptive_sensitivity.csv")
    assert (
        len(ac) == 20 and len(baseline) == 12 and len(work) == 3 * 47 and len(ch) == 32
    )
    check_timing_summary(work, "figure4_timing_repeats.csv", ("method", "steps"), 11)
    check_timing_summary(ch, "adaptive_timing_repeats.csv", ("direction", "tau", "steps"), 5)
    assert len(read("adaptive_history.csv")) == 8 * (200 + 400 + 800 + 1600)
    for r in ac + work + ch:
        assert (
            np.isfinite(float(r["final_l2"]))
            and float(r["max_modified_energy_increase"]) < 1e-10
        )
    for r in ch:
        if r["tau"]:
            assert float(r["min_retention"]) + 1e-12 >= float(r["tau"])
    results = dict(
        dense_ac_max_componentwise_error=check_ac(),
        **check_ch(),
        **check_comparisons(),
        energy_monitored_configurations=len(ac)+len(work)+len(ch),
        max_recorded_modified_energy_increase=max(float(r["max_modified_energy_increase"]) for r in ac+work+ch),
        figure4_configurations=len(work),
        figure4_timed_integrations=len(work) * 11,
        ch_configurations=len(ch),
        ch_timed_integrations=len(ch) * 5,
        all_checks_passed=True,
    )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
