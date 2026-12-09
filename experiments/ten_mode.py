"""Reproduce the full-grid timing sweep and the eight-step equal-error comparison."""
import csv
import os
from pathlib import Path
import random
import statistics
import time
for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS","MKL_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np

OUT = Path(__file__).resolve().parents[1] / "results"
# Use the same step counts for all initial states. Dense coarse grids resolve
# changes of ordering, and the longer grids cover comparable integration times.
SAV_STEPS = (*range(2,65), *range(66,113,2), 120,128,144,160,176,192,224,256,
             288,320,384,448,512,640,768,896,1024,1152,1280)
TEN_GROUP_STEPS = (*range(2,33),36,40,48,56,64,80,96,112,128,160,192,224,256)


def read_rows(path):
    with path.open(newline="") as source:
        return list(csv.DictReader(source))


def write_rows(path, rows):
    work = path.with_suffix(".tmp")
    with work.open("w", newline="") as dest:
        writer = csv.DictWriter(dest, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    work.replace(path)


def timed(run, config):
    start = time.perf_counter_ns()
    value = run(*config)
    return (time.perf_counter_ns() - start) / 1e6, value


def sweep(name, configs, run, error, end, repeats, reference_errors):
    configs = sorted(set(configs))
    samples = {k: [] for k in configs}
    errors = {}
    rng = random.Random(4146)
    for repeat in range(repeats):
        rng.shuffle(configs)
        for key in configs:
            ms, value = timed(run, key)
            samples[key].append(ms)
            if key not in errors:
                errors[key] = float(error(key[0], value))
                if key in reference_errors:
                    np.testing.assert_allclose(errors[key], reference_errors[key], rtol=1e-9, atol=3e-10)
        print(name, "timing block", repeat + 1, "of", repeats, flush=True)
    rows = []
    for case, method, n in sorted(configs):
        key = (case, method, n)
        times = samples[key]
        q1, med, q3 = statistics.quantiles(times, n=4, method="inclusive")
        vals = dict(case=case, method=method, steps=n, final_time=end, dt=end/n,
                    final_l2=errors[key], wall_ms=med, wall_q25_ms=q1, wall_q75_ms=q3)
        vals.update({f"repeat_{i+1}_ms": x for i,x in enumerate(times)})
        rows.append(vals)
    write_rows(OUT / (name + ".csv"), rows)
    print(name, len(rows), "configurations,", sum(k in reference_errors for k in configs),
          "reference errors checked", flush=True)


def ten_mode_setup(*, check_reference=True):
    from ten_mode_solver import build_candidate, step_candidate
    from ten_mode_solver import SPEC_LIBRARY
    from ten_mode_solver import PeriodicFFTGrid2D, inner, l2_norm

    grid = PeriodicFFTGrid2D(64, 64, lx=2*np.pi, ly=2*np.pi)
    end, eps2 = 0.5, 0.01
    reference_rows = read_rows(OUT / "ten_mode_etdrk4.csv") if check_reference else []
    models, references, reference_errors, configs = {}, {}, {}, []
    for case in ("balanced", "mixed", "low_dominant"):
        spec = SPEC_LIBRARY[case]
        groups = range(1, 11) if case == "balanced" else (1, 10)
        for rank in groups:
            model, modes, gamma, a, _ = build_candidate(grid=grid, spec=spec, rank=rank)
            name = "SAV" if rank == 1 else f"PB-{rank}"
            models[case, name] = model
            if rank in (1, 10):
                step_counts = SAV_STEPS if rank == 1 else TEN_GROUP_STEPS
                configs.extend((case, name, n) for n in step_counts)
        # The three Table 1 data sets stay in the span of the ten orthonormal modes.
        # Each coefficient satisfies p' = rate*p - gamma*p**3.
        c = np.asarray(spec.coeffs)
        k2 = np.array([inner(grid, m, -grid.laplacian(m)) for m in modes])
        rate = gamma*a*a - eps2*k2
        assert np.all(rate > 0)
        endpoint = c*np.exp(rate*end) / np.sqrt(1 + gamma*c*c*np.expm1(2*rate*end)/rate)
        references[case] = np.einsum("i,ixy->xy", endpoint, modes)
        for row in reference_rows:
            if row["case"] != case:
                continue
            rank = int(row["rank"])
            name = "SAV" if rank == 1 else f"PB-{rank}"
            reference_errors[case, name, int(row["steps"])] = float(row["final_l2_to_etdrk4"])

    def run(case, method, n):
        model = models[case, method]
        field = model.field0.copy()
        q = np.sqrt(model.component_energies(field).sum())
        dt = end/n
        for _ in range(n):
            result = step_candidate(grid=grid, field=field, q_value=q, candidate=model,
                                    dt=dt, epsilon2=eps2)
            field, q = result["field"], result["q_next"]
        return field

    def error(case, field):
        return l2_norm(grid, field - references[case])

    return run, error, configs, reference_errors


def finite_rank():
    run, error, configs, reference_errors = ten_mode_setup()
    for case, method in sorted({(c,m) for c,m,_ in configs}):
        run(case, method, 2)
    sweep("ten_mode", configs, run, error, 0.5, 9, reference_errors)


def equal_error():
    run, error, _, _ = ten_mode_setup()
    fields = read_rows(OUT / "ten_mode.csv")
    errors = {(r["case"], r["method"], int(r["steps"])): float(r["final_l2"]) for r in fields}
    summary = []
    for case in ("balanced", "mixed", "low_dominant"):
        target = errors[case, "PB-10", 8]
        for n in range(1, 257):
            key = case, "SAV", n
            if key not in errors:
                errors[key] = error(case, run(*key))
            if errors[key] <= target:
                summary.append(dict(case=case, final_time=0.5, pb_groups=10, pb_steps=8,
                                    pb_final_l2=target, first_sav_steps=n,
                                    sav_final_l2=errors[key], sav_prior_steps=n-1,
                                    sav_prior_final_l2=errors[case, "SAV", n-1],
                                    required_step_count_ratio=n/8))
                break
        else:
            raise ValueError(f"SAV did not reach the target for {case}")
    write_rows(OUT / "ten_mode_equal_error.csv", summary)


if __name__ == "__main__":
    from ten_mode_curves import main as write_curve_comparisons

    finite_rank()
    equal_error()
    write_curve_comparisons()
