"""Regenerate Figure 3 using the paper's two smooth components and explicit shifts."""

import hashlib
import json
import numpy as np
from allen_cahn import (
    AllenCahn,
    ETA,
    METHODS,
    RESULTS,
    integrate,
    etdrk4,
    write_rows,
)


def main():
    problem = AllenCahn(256, 0.0016, "smooth")
    end = 0.001
    # Check convergence of the ETDRK4 endpoint at a second step size.
    cache = RESULTS / "figure3_reference.npz"
    if cache.exists():
        with np.load(cache) as saved:
            reference = saved["field"]
    else:
        reference = etdrk4(problem, end, 2.5e-8)
        np.savez_compressed(cache, field=reference)
    cross = etdrk4(problem, end, 2.5e-6)
    ref_difference = problem.l2(reference - cross)
    if ref_difference > 1e-7:
        raise ArithmeticError(
            f"ETDRK4 references disagree: {ref_difference}"
        )
    u0 = problem.initial
    energies, forces = problem.components(u0)
    parameters = dict(
        component_shifts=[ETA, ETA],
        total_shift=problem.total_shift,
        unshifted_component_energies_at_start=(energies - ETA).tolist(),
        energy_identity_absolute_residual=abs(
            energies.sum() - problem.scalar_energy(u0)
        ),
        force_identity_max_abs=float(
            np.max(np.abs(forces.sum(axis=0) - problem.nonlinear_force(u0)))
        ),
        reference_dt=2.5e-8,
        check_reference_dt=2.5e-6,
        reference_check_l2_difference=ref_difference,
        reference_field_sha256=hashlib.sha256(reference.tobytes()).hexdigest(),
    )
    if (
        parameters["energy_identity_absolute_residual"] > 1e-9
        or parameters["force_identity_max_abs"] > 1e-10
    ):
        raise ArithmeticError(parameters)
    rows = []
    for relax in (False, True):
        for method in METHODS if not relax else METHODS[:2]:
            previous = None
            for steps in (100, 200, 400, 800):
                field, defect, inc = integrate(
                    problem, method, steps, end, diagnostics=True, relax=relax
                )
                error = problem.l2(field - reference)
                rows.append(
                    dict(
                        method=method,
                        relaxation="maximal" if relax else "off",
                        steps=steps,
                        dt=end / steps,
                        final_l2=error,
                        max_aux_defect=defect,
                        order_l2=""
                        if previous is None
                        else np.log2(previous[0] / error),
                        order_aux=""
                        if previous is None or min(previous[1], defect) < 1e-11
                        else np.log2(previous[1] / defect),
                        max_modified_energy_increase=inc,
                    )
                )
                previous = (error, defect)
            print(method, rows[-1], flush=True)
    write_rows("figure3.csv", rows)
    (RESULTS / "figure3_parameters.json").write_text(json.dumps(parameters, indent=2) + "\n")


if __name__ == "__main__":
    main()
