"""Allen–Cahn Fourier-band split used in Figures 4 and 8(a) and Table 2."""

import json
import platform
import random
import time
import numpy as np
import scipy
from allen_cahn import AllenCahn, ETA, RESULTS, METHODS, integrate, etdrk4, write_rows

STEPS = (*range(4, 49), 64, 96)
REPEATS = 11


def main():
    problem = AllenCahn(128, 9e-4, "bands")
    end = 6e-3
    reference = etdrk4(problem, end, 2.5e-6)
    refined = etdrk4(problem, end, 1.25e-6)
    norm_ref = problem.l2(reference)
    ref_difference = problem.l2(refined - reference)
    if ref_difference > 1e-7:
        raise ArithmeticError(f"Check refinement of reference: {ref_difference}")
    energies, forces = problem.components(problem.initial)
    parameters = dict(
        reference_dt=2.5e-6,
        checked_dt=1.25e-6,
        reference_norm=norm_ref,
        reference_refinement_l2_difference=ref_difference,
        residual_shell_k2_cutoff=problem.cutoff,
        initial_unshifted_component_energies=(energies - ETA).tolist(),
        initial_energy_shares=((energies - ETA) / (energies - ETA).sum()).tolist(),
        shift_per_fine_component=ETA,
        total_shift=2 * ETA,
        repeats=REPEATS,
        timing="single worker, warm-up then seeded shuffled whole integrations; wall and process CPU time; excludes reference, diagnostic norms, I/O, and common grid/band setup",
        python=platform.python_version(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        system=platform.system(),
        architecture=platform.machine(),
    )
    cases = [(m, s) for m in METHODS for s in STEPS]
    rows = {}
    for method, steps in cases:
        field, defect, inc = integrate(problem, method, steps, end, diagnostics=True)
        error = problem.l2(field - reference)
        rows[(method, steps)] = dict(
            method=method,
            steps=steps,
            dt=end / steps,
            final_l2=error,
            relative_l2=error / norm_ref,
            max_aux_defect=defect,
            max_modified_energy_increase=inc,
            base_inverse_calls=steps * (2 if method == "SAV" else 3),
        )
    # Exercise all kernels before timing, including the real FFT and dense 2x2 solve.
    for method in METHODS:
        integrate(problem, method, 8, end)
    rng = random.Random(4146)
    samples = []
    for repeat in range(REPEATS):
        rng.shuffle(cases)
        for method, steps in cases:
            start_wall = time.perf_counter_ns()
            start_cpu = time.process_time_ns()
            field, _, _ = integrate(problem, method, steps, end)
            cpu = (time.process_time_ns() - start_cpu) * 1e-6
            wall = (time.perf_counter_ns() - start_wall) * 1e-6
            if (
                abs(problem.l2(field - reference) - rows[(method, steps)]["final_l2"])
                > 1e-11
            ):
                raise ArithmeticError("Diagnostic and timed paths disagree")
            samples.append(
                dict(
                    repeat=repeat + 1,
                    method=method,
                    steps=steps,
                    wall_ms=wall,
                    cpu_ms=cpu,
                )
            )
        print(f"Completed Figure 4 timing block {repeat + 1}/{REPEATS}", flush=True)
    for (method, steps), row in rows.items():
        selected = [s for s in samples if s["method"] == method and s["steps"] == steps]
        wall = [s["wall_ms"] for s in selected]
        row.update(
            wall_ms=np.median(wall),
            wall_q25_ms=np.quantile(wall, 0.25),
            wall_q75_ms=np.quantile(wall, 0.75),
            cpu_ms=np.median([s["cpu_ms"] for s in selected]),
        )
    write_rows("figure4_cost.csv", list(rows.values()))
    write_rows("figure4_timing_repeats.csv", samples)
    (RESULTS / "figure4_parameters.json").write_text(json.dumps(parameters, indent=2) + "\n")


if __name__ == "__main__":
    main()
