"""First-order Fourier-collocation Allen–Cahn solvers for the numerical experiments.

The low-rank step is the eliminated SMW update. A scalar SAV evaluates the
combined energy and force directly. PB-SAV and MSAV share the component kernels.
"""

from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
import csv
import numpy as np
from scipy.fft import rfft2, irfft2, fftfreq, rfftfreq

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
AREA = (2 * np.pi) ** 2
ETA = 1e-12
METHODS = ("SAV", "PB-SAV", "MSAV")


def write_rows(name, rows):
    if not rows:
        raise ValueError(f"No data for {name}")
    RESULTS.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=RESULTS) as staging:
        temporary = Path(staging) / name
        with temporary.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(RESULTS / name)


@dataclass
class AllenCahn:
    n: int
    eps2: float
    case: str

    def __post_init__(self):
        self.cell = AREA / self.n**2
        k = fftfreq(self.n, d=1 / self.n)
        self.k2 = k[:, None] ** 2 + rfftfreq(self.n, d=1 / self.n)[None, :] ** 2
        self.fft_weights = np.full(self.n // 2 + 1, 2.0)
        self.fft_weights[[0, -1]] = 1.0
        xs = 2 * np.pi * np.arange(self.n) / self.n
        x, y = np.meshgrid(xs, xs, indexing="ij")
        if self.case == "smooth":
            self.initial = 0.6 * np.sin(x) * np.sin(y)
            self.total_shift = 3 * AREA / (4 * self.eps2) + 2 * ETA
        elif self.case == "bands":
            f = (
                0.45 * np.sin(x) * np.sin(y)
                + 0.25 * np.cos(2 * x - y)
                + 0.18 * np.sin(4 * x + 3 * y)
                + 0.12 * np.cos(7 * x - 2 * y)
                + 0.08 * np.sin(10 * x + 5 * y)
            )
            f -= f.mean()
            self.initial = 0.6 * f / np.max(np.abs(f))
            self.total_shift = 2 * ETA
            residual_hat = rfft2((self.initial**2 - 1) / 2)
            shell_energy = np.bincount(
                self.k2.ravel().astype(int),
                weights=(self.fft_weights * abs(residual_hat) ** 2).ravel(),
            )
            self.cutoff = int(
                np.searchsorted(shell_energy.cumsum(), shell_energy.sum() / 2)
            )
            self.mask = self.k2 <= self.cutoff
        else:
            raise ValueError(self.case)

    def scalar_energy(self, u):
        return self.cell * np.sum((u * u - 1) ** 2) / (4 * self.eps2) + self.total_shift

    def components(self, u):
        if self.case == "smooth":
            square = u * u
            energies = (
                self.cell
                / self.eps2
                * np.array([np.sum((square - 2) ** 2) / 4, np.sum(square) / 2])
            )
            forces = np.stack((u * (square - 2), u)) / self.eps2
        else:
            w = (u * u - 1) / 2
            # The two-band quantile split for this initial state isolates the DC shell.
            low = (
                np.full_like(w, w.mean())
                if self.cutoff == 0
                else irfft2(self.mask * rfft2(w), s=u.shape)
            )
            parts = np.stack((low, w - low))
            energies = self.cell / self.eps2 * np.einsum("axy,axy->a", parts, parts)
            forces = (2 / self.eps2) * u * parts
        return energies + ETA, forces

    def nonlinear_force(self, u):
        return u * (u * u - 1) / self.eps2

    def quad_energy(self, u):
        coeff = rfft2(u, norm="forward")
        return AREA / 2 * np.sum(self.fft_weights * self.k2 * abs(coeff) ** 2)

    def l2(self, u):
        return np.sqrt(self.cell * np.sum(u * u))


def metric_vectors(problem, u, method):
    if method == "SAV":
        q = np.sqrt(problem.scalar_energy(u))
        force = problem.nonlinear_force(u)
        return q, np.array([q]), force, (force / q)[None, ...]
    energies, forces = problem.components(u)
    q_parts = np.sqrt(energies)
    return (
        np.sqrt(energies.sum()),
        q_parts,
        forces.sum(axis=0),
        forces / q_parts[:, None, None],
    )


def state_step(problem, u, aux, metric, method, dt, inverse):
    q, q_parts, total_force, h = metric
    if method == "MSAV":
        weighted = np.einsum("a,axy->xy", aux, h)
    else:
        weighted = (aux / q) * total_force
    base = irfft2(inverse * rfft2(u - dt * weighted), s=u.shape) - u
    columns = (-dt / 2) * irfft2(
        inverse * rfft2(h, axes=(-2, -1)), s=u.shape, axes=(-2, -1)
    )
    rhs = problem.cell * np.einsum("axy,xy->a", h, base)
    gram = problem.cell * np.einsum("axy,bxy->ab", h, columns)
    if len(rhs) == 1:
        z = rhs / (1 - gram[0, 0])
    else:
        z = np.linalg.solve(np.eye(len(rhs)) - gram, rhs)
    increment = base + np.einsum("a,axy->xy", z, columns)
    if method == "MSAV":
        next_aux = aux + z / 2
    elif method == "SAV":
        next_aux = aux + z[0] / 2
    else:
        next_aux = aux + np.dot(q_parts, z) / (2 * q)
    return u + increment, next_aux


def integrate(problem, method, steps, end, *, diagnostics=False, relax=False):
    dt = end / steps
    inverse = 1 / (1 + dt * problem.k2)
    u = problem.initial.copy()
    first = metric_vectors(problem, u, method)
    aux = first[1].copy() if method == "MSAV" else first[0]
    max_defect = 0.0
    max_increase = 0.0
    energy = None
    if diagnostics or relax:
        energy = problem.quad_energy(u) + np.sum(aux**2)
    for i in range(steps):
        metric = first if i == 0 else metric_vectors(problem, u, method)
        if diagnostics:
            target = metric[1] if method == "MSAV" else metric[0]
            max_defect = max(max_defect, float(np.linalg.norm(aux - target)))
        u, aux = state_step(problem, u, aux, metric, method, dt, inverse)
        if diagnostics or relax:
            quadratic = problem.quad_energy(u)
            provisional = quadratic + np.sum(aux**2)
            if relax:
                if method == "MSAV":
                    raise ValueError(
                        "The scalar relaxation is defined for SAV and PB-SAV"
                    )
                margin = max(0.0, energy - provisional)
                aux = np.sqrt(min(problem.scalar_energy(u), aux**2 + margin))
            new_energy = quadratic + np.sum(aux**2)
            max_increase = max(max_increase, float(new_energy - energy))
            energy = new_energy
    if diagnostics:
        target = (
            np.sqrt(problem.components(u)[0])
            if method == "MSAV"
            else np.sqrt(problem.scalar_energy(u))
        )
        max_defect = max(max_defect, float(np.linalg.norm(aux - target)))
    return u, max_defect, max_increase


def phi(order, z):
    """Stable phi_j(z) for the ETDRK4 coefficients near zero."""
    from math import factorial

    out = np.empty_like(z)
    small = np.abs(z) <= 0.5
    zs = z[small]
    coeff = np.zeros_like(zs)
    for j in range(18, -1, -1):
        coeff = coeff * zs + 1 / factorial(j + order)
    out[small] = coeff
    zl = z[~small]
    if zl.size:
        v = np.expm1(zl) / zl
        for j in range(1, order):
            v = (v - 1 / factorial(j)) / zl
        out[~small] = v
    return out


def etdrk4(problem, end, dt):
    steps = round(end / dt)
    if not np.isclose(steps * dt, end, atol=1e-15, rtol=0):
        raise ValueError("Reference step must divide the final time")
    z = -dt * problem.k2
    e, eh = np.exp(z), np.exp(z / 2)
    half = dt / 2 * phi(1, z / 2)
    p1, p2, p3 = (phi(j, z) for j in (1, 2, 3))
    w1, w2, w3 = dt * (p1 - 3 * p2 + 4 * p3), dt * (p2 - 2 * p3), dt * (-p2 + 4 * p3)
    uhat = rfft2(problem.initial)

    def nonlinear(v):
        return -rfft2(problem.nonlinear_force(irfft2(v, s=problem.initial.shape)))

    for _ in range(steps):
        n0 = nonlinear(uhat)
        a = eh * uhat + half * n0
        na = nonlinear(a)
        nb = nonlinear(eh * uhat + half * na)
        nc = nonlinear(eh * a + half * (2 * nb - n0))
        uhat = e * uhat + w1 * n0 + 2 * w2 * (na + nb) + w3 * nc
    return irfft2(uhat, s=problem.initial.shape)
