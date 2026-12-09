"""Compute the ETDRK4 errors for Figure 5 and Table 1 on the ten-mode subspace."""
import numpy as np

from allen_cahn import phi
from ten_mode import OUT, ten_mode_setup, write_rows
from ten_mode_solver import SPEC_LIBRARY, PeriodicFFTGrid2D, build_candidate, inner, l2_norm


def reference(grid, spec, final_time, steps):
    _, modes, gamma, targets, _ = build_candidate(grid=grid, spec=spec, rank=1)
    dt = final_time / steps
    laplacian = np.array([inner(grid, mode, grid.laplacian(mode)) for mode in modes])
    z = 0.01 * dt * laplacian
    e, eh = np.exp(z), np.exp(z / 2)
    half = dt / 2 * phi(1, z / 2)
    p1, p2, p3 = (phi(j, z) for j in (1, 2, 3))
    w1, w2, w3 = dt*(p1-3*p2+4*p3), dt*(p2-2*p3), dt*(-p2+4*p3)

    def nonlinear(c):
        return gamma * (targets**2 - c**2) * c

    c = np.array(spec.coeffs)
    for _ in range(steps):
        f0 = nonlinear(c)
        a = eh*c + half*f0
        fa = nonlinear(a)
        fb = nonlinear(eh*c + half*fa)
        fc = nonlinear(eh*a + half*(2*fb-f0))
        c = e*c + w1*f0 + 2*w2*(fa+fb) + w3*fc
    return np.einsum("j,jxy->xy", c, modes)


def main():
    run, _, _, _ = ten_mode_setup(check_reference=False)
    grid = PeriodicFFTGrid2D(64, 64, lx=2*np.pi, ly=2*np.pi)
    final_time = 0.5
    cases = ("balanced", "mixed", "low_dominant")
    rows = []
    for case in cases:
        spec = SPEC_LIBRARY[case]
        end = reference(grid, spec, final_time, 4096)
        coarse = reference(grid, spec, final_time, 2048)
        if l2_norm(grid, end-coarse) > 1e-10:
            raise ValueError(f"ETDRK4 endpoint did not converge for {case}")
        for steps in (8, 4, 2):
            group_counts = range(1, 11) if case == "balanced" else (1, 10)
            for groups in group_counts:
                method = "SAV" if groups == 1 else f"PB-{groups}"
                error = l2_norm(grid, run(case, method, steps) - end)
                rows.append(dict(case=case, rank=groups, dt=final_time/steps,
                                 steps=steps, final_l2_to_etdrk4=error))
    write_rows(OUT / "ten_mode_etdrk4.csv", rows)


if __name__ == "__main__":
    main()
