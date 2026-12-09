"""Fixed Fourier-band decompositions for the Cahn–Hilliard test in Figure 6."""
import numpy as np

from adaptive_ch import CHGrid
from allen_cahn import ETA, write_rows


def endpoint_error(grid, steps):
    dt = 1 / steps
    u = grid.phi0.copy()
    mobility = -dt * grid.k2 / (1 + dt * grid.eps2 * grid.k2**2)
    q = np.sqrt(np.dot(grid.measure * grid.kernel, abs(u)**2) / 2 + grid.band_count * ETA)
    for _ in range(steps):
        force = grid.kernel * u
        weights = grid.sum_bands(grid.measure * grid.kernel * abs(u)**2 / 2) + ETA
        target = np.sqrt(weights.sum())
        base = mobility * (grid.eps2 * grid.k2 * u + (q / target) * force)
        gram = grid.sum_bands(-0.5 * grid.measure * mobility * abs(force)**2)
        rhs = grid.sum_bands(grid.measure * (force.conj() * base).real)
        factors = rhs / (weights + gram)
        u += base + 0.5 * mobility * force * factors[grid.bands]
        q += np.dot(weights, factors) / (2 * target)
    return grid.l2(u - grid.exact)


if __name__ == "__main__":
    rows = []
    for groups in (1, 2, 4, 8):
        grid = CHGrid(groups)
        for steps in (1600, 800, 400, 200):
            rows.append(dict(r=groups, dt=1/steps, final_l2_to_exact=endpoint_error(grid, steps)))
    write_rows("figure6_groups.csv", rows)
