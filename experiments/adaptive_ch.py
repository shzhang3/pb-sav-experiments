"""Adaptive PB-SAV on the complete 128^2 Fourier grid.

Disjoint Fourier bands make the Woodbury matrix diagonal. All Fourier modes
are retained. Parseval sums allow both the update and its rank-one predictor to
reuse per-band inner products. Buffers and scalar state are in double precision.
"""

import json
import random
import time
import numpy as np
from scipy.fft import rfft2
from allen_cahn import AREA, ETA, RESULTS, write_rows

R = 8
STEPS = (200, 400, 800, 1600)
TAUS = (0.90, 0.95, 0.99)
CONFIGS = [("fixed1", 0.0), ("fixed8", 0.0)] + [
    (d, t) for d in ("predictor", "previous") for t in TAUS
]
REPEATS = 5


def groups_from_singles(mask):
    singletons = [(i,) for i in range(R) if mask & (1 << i)]
    remaining = tuple(i for i in range(R) if not mask & (1 << i))
    groups = sorted(singletons + ([remaining] if remaining else []))
    mapping = np.empty(R, dtype=int)
    for group_id, group in enumerate(groups):
        mapping[list(group)] = group_id
    return mapping, tuple(groups)


PARTITIONS = [groups_from_singles(mask) for mask in range(1 << R)]


def choose_groups(weights, actions, tau):
    y = actions / weights
    active = np.arange(R)

    def variance(ids):
        w = weights[ids]
        a = y[ids]
        return np.dot(w, (a - np.dot(w, a) / w.sum()) ** 2)

    full = variance(active)
    if full == 0:
        return 0, 1.0
    cutoff = (1 - tau) * full
    loss = full
    mask = 0
    while loss > cutoff and len(active) > 1:
        choices = [active[active != i] for i in active]
        losses = [variance(ids) for ids in choices]
        pick = int(np.argmin(losses))
        mask |= 1 << int(active[pick])
        active = choices[pick]
        loss = losses[pick]
    return mask, 1 - loss / full


class CHGrid:
    def __init__(self, band_count=R):
        self.band_count = band_count
        n = 128
        x, y = np.meshgrid(
            2 * np.pi * np.arange(n) / n, 2 * np.pi * np.arange(n) / n, indexing="ij"
        )
        u0 = (
            0.16 * np.cos(x)
            + 0.14 * np.cos(2 * y)
            + 0.12 * np.cos(4 * x + 3 * y)
            + 0.10 * np.sin(7 * x - 2 * y)
            + 0.08 * np.cos(10 * x + 5 * y)
            + 0.06 * np.sin(14 * x - 9 * y)
            + 0.05 * np.cos(18 * x + 11 * y)
            + 0.04 * np.sin(21 * x - 13 * y)
        )
        k = np.fft.fftfreq(n, d=1 / n)
        self.k2 = (k[:, None] ** 2 + np.fft.rfftfreq(n, d=1 / n)[None, :] ** 2).ravel()
        self.kernel = 20 / (1 + 0.2**2 * self.k2)
        self.kernel[0] = 0.0
        self.eps2 = 5e-4
        self.phi0 = rfft2(u0, norm="forward").ravel()
        self.phi0[0] = 0.0
        w = np.ones(n // 2 + 1) * 2
        w[[0, -1]] = 1
        self.measure = np.tile(w, n) * AREA
        # Initial-energy quantiles over positive complete shells, as in the paper.
        shellid = self.k2.astype(int)
        shells = np.unique(shellid[shellid > 0])
        spectrum = np.bincount(
            shellid, weights=self.measure * self.kernel * abs(self.phi0) ** 2 / 2
        )
        cumulative = spectrum[shells].cumsum()
        edges = []
        start = 0
        for b in range(band_count - 1):
            end = np.searchsorted(cumulative, cumulative[-1] * (b + 1) / band_count)
            end = min(max(int(end), start), len(shells) - (band_count - b))
            edges.append(int(shells[end]))
            start = end + 1
        self.edges = edges
        self.bands = np.searchsorted(edges, self.k2)
        self.exact = self.phi0 * np.exp(-self.k2 * (self.eps2 * self.k2 + self.kernel))

    def sum_bands(self, x):
        return np.bincount(self.bands, weights=x, minlength=self.band_count)

    def l2(self, v):
        return np.sqrt(np.dot(self.measure, abs(v) ** 2))


def integrate(grid, steps, direction, tau, monitor=False):
    dt = 1 / steps
    u = grid.phi0.copy()
    inverse = 1 / (1 + dt * grid.eps2 * grid.k2**2)
    mobility = -dt * grid.k2 * inverse
    weights = grid.sum_bands(grid.measure * grid.kernel * abs(u) ** 2 / 2) + ETA
    aux = np.sqrt(weights.sum())
    energy = (
        np.dot(grid.measure * grid.eps2 * grid.k2, abs(u) ** 2) / 2 + aux**2
        if monitor
        else 0.0
    )
    prev_delta = None
    history = []
    previous_groups = None
    for step in range(steps):
        abs2 = abs(u) ** 2
        if direction == "fixed1":
            # The collapsed SAV needs no fine-band forces, sums or group lookup.
            density = grid.measure * grid.kernel * abs2
            weight = density.sum() / 2 + R * ETA
            q = np.sqrt(weight)
            force = grid.kernel * u
            base = mobility * (grid.eps2 * grid.k2 * u + (aux / q) * force)
            diagonal = np.sum((-0.5 * mobility) * grid.kernel * density)
            rhs = np.sum(grid.measure * (force.conj() * base).real)
            factor = rhs / (weight + diagonal)
            delta = base + 0.5 * mobility * force * factor
            u += delta
            aux += weight * factor / (2 * q)
            if monitor:
                new_energy = (
                    np.dot(grid.measure * grid.eps2 * grid.k2, abs(u) ** 2) / 2 + aux**2
                )
                history.append(
                    dict(
                        step=step + 1,
                        groups="1,2,3,4,5,6,7,8",
                        active_groups=1,
                        switched=0,
                        retained_fraction="",
                        reduced_condition=1.0,
                        modified_energy=new_energy,
                        dE=new_energy - energy,
                    )
                )
                energy = new_energy
            continue
        w = grid.sum_bands(grid.measure * grid.kernel * abs2 / 2) + ETA
        q = np.sqrt(w.sum())
        force = grid.kernel * u
        base = mobility * (grid.eps2 * grid.k2 * u + (aux / q) * force)
        column = 0.5 * mobility * force
        gram = grid.sum_bands((-0.5 * mobility) * grid.measure * grid.kernel**2 * abs2)
        right = grid.sum_bands(grid.measure * (force.conj() * base).real)
        capture = 1.0
        if direction == "fixed8":
            mask = (1 << R) - 1
        else:
            if direction == "predictor" or prev_delta is None:
                scale = right.sum() / (w.sum() + gram.sum())
                actions = right - gram * scale
            else:
                actions = grid.sum_bands(
                    grid.measure * (force.conj() * prev_delta).real
                )
            mask, capture = choose_groups(w, actions, tau)
        ids, groups = PARTITIONS[mask]
        if direction == "fixed8":
            w_group, gram_group, right_group = w, gram, right
        else:
            w_group = np.bincount(ids, weights=w)
            gram_group = np.bincount(ids, weights=gram)
            right_group = np.bincount(ids, weights=right)
        factors = right_group / (w_group + gram_group)
        delta = base + column * factors[ids[grid.bands]]
        u += delta
        aux += np.dot(w_group, factors) / (2 * q)
        prev_delta = delta
        if monitor:
            small_diag = 1 + gram_group / w_group
            new_energy = (
                np.dot(grid.measure * grid.eps2 * grid.k2, abs(u) ** 2) / 2 + aux**2
            )
            switched = previous_groups is not None and previous_groups != groups
            history.append(
                dict(
                    step=step + 1,
                    groups="|".join(",".join(str(i + 1) for i in g) for g in groups),
                    active_groups=len(groups),
                    switched=int(switched),
                    retained_fraction=capture
                    if direction not in ("fixed1", "fixed8")
                    else "",
                    reduced_condition=small_diag.max() / small_diag.min(),
                    modified_energy=new_energy,
                    dE=new_energy - energy,
                )
            )
            energy = new_energy
            previous_groups = groups
    return u, history


def main():
    grid = CHGrid()
    rows = {}
    histories = []
    cases = [(s, d, t) for s in STEPS for d, t in CONFIGS]
    for steps, direction, tau in cases:
        u, history = integrate(grid, steps, direction, tau, True)
        key = dict(
            direction=direction,
            tau=tau if direction not in ("fixed1", "fixed8") else "",
            steps=steps,
            dt=1 / steps,
        )
        for h in history:
            histories.append(dict(**key, **h))
        switch_conds = [h["reduced_condition"] for h in history if h["switched"]]
        captures = [
            h["retained_fraction"] for h in history if h["retained_fraction"] != ""
        ]
        row = dict(
            **key,
            final_l2=grid.l2(u - grid.exact),
            mean_groups=np.mean([h["active_groups"] for h in history]),
            min_groups=min(h["active_groups"] for h in history),
            max_groups=max(h["active_groups"] for h in history),
            switches=len(switch_conds),
            peak_reduced_condition=max(h["reduced_condition"] for h in history),
            peak_condition_at_switch=max(switch_conds) if switch_conds else "",
            min_retention=min(captures) if captures else "",
            max_modified_energy_increase=max(0.0, max(h["dE"] for h in history)),
            max_mass_error=AREA * abs(u[0]),
        )
        if captures and min(captures) + 2e-12 < tau:
            raise ArithmeticError(row)
        if row["max_modified_energy_increase"] > 2e-12 or row["max_mass_error"] > 1e-14:
            raise ArithmeticError(row)
        rows[steps, direction, tau] = row
    write_rows("adaptive_history.csv", histories)
    print("Finished all 32 monitored adaptive/grid configurations", flush=True)
    rng = random.Random(4146)
    samples = []
    for rep in range(REPEATS):
        rng.shuffle(cases)
        for steps, direction, tau in cases:
            start = time.perf_counter_ns()
            u, _ = integrate(grid, steps, direction, tau)
            elapsed = (time.perf_counter_ns() - start) * 1e-6
            if (
                abs(grid.l2(u - grid.exact) - rows[steps, direction, tau]["final_l2"])
                > 1e-11
            ):
                raise ArithmeticError("Monitored and timed trajectories differ")
            samples.append(
                dict(
                    steps=steps,
                    direction=direction,
                    tau=rows[steps, direction, tau]["tau"],
                    repeat=rep + 1,
                    wall_ms=elapsed,
                )
            )
        print(f"Completed adaptive timing block {rep + 1}/{REPEATS}", flush=True)
    for (steps, direction, tau), row in rows.items():
        samples_ms = [
            v["wall_ms"]
            for v in samples
            if v["steps"] == steps and v["direction"] == direction and v["tau"] == row["tau"]
        ]
        row.update(
            wall_ms=np.median(samples_ms),
            wall_q25_ms=np.quantile(samples_ms, 0.25),
            wall_q75_ms=np.quantile(samples_ms, 0.75),
        )
    write_rows("adaptive_sensitivity.csv", list(rows.values()))
    write_rows("adaptive_timing_repeats.csv", samples)
    (RESULTS / "adaptive_parameters.json").write_text(
        json.dumps(
            dict(
                grid=[128, 128],
                T=1,
                eps2=grid.eps2,
                sigma=20,
                length_scale=0.2,
                fine_shift=ETA,
                total_shift=R * ETA,
                shell_upper_k2=grid.edges,
                taus=TAUS,
                step_counts=STEPS,
                timing_repeats=REPEATS,
                solver="Full real Fourier grid, Parseval products and diagonal reduced Woodbury matrix. Predictor shares base and per-band products. First previous-increment step uses SAV predictor.",
                condition="Euclidean 2-norm condition of the reduced SMW matrix in normalized component coordinates; switching counts any change of partition.",
                adaptive_timing="Integration, previous increment or fused predictor and greedy selection included. Offline diagnostics, I/O, mask construction, and exact reference excluded.",
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
