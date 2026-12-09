"""Full-grid Fourier and low-rank kernels used in the ten-mode timings."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Callable
import numpy as np
import numpy.typing as npt

TINY = 1e-300
MODE_SHIFT = 1e-12


@dataclass(frozen=True, slots=True)
class PeriodicFFTGrid2D:
    nx: int
    ny: int
    lx: float = 1.0
    ly: float = 1.0

    def __post_init__(self) -> None:
        if self.nx <= 0 or self.ny <= 0:
            raise ValueError("nx and ny must be positive.")

    @property
    def shape(self) -> tuple[int, int]:
        return (self.nx, self.ny)

    @property
    def dx(self) -> float:
        return self.lx / self.nx

    @property
    def dy(self) -> float:
        return self.ly / self.ny

    @property
    def area(self) -> float:
        return self.lx * self.ly

    @property
    def cell_area(self) -> float:
        return self.dx * self.dy

    @property
    def x(self) -> npt.NDArray[np.float64]:
        return self.lx * np.arange(self.nx, dtype=float) / self.nx

    @property
    def y(self) -> npt.NDArray[np.float64]:
        return self.ly * np.arange(self.ny, dtype=float) / self.ny

    def mesh(self) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        return np.meshgrid(self.x, self.y, indexing="ij")

    @property
    def kx(self) -> npt.NDArray[np.float64]:
        return 2.0 * np.pi * np.fft.fftfreq(self.nx, d=self.dx)

    @property
    def ky(self) -> npt.NDArray[np.float64]:
        return 2.0 * np.pi * np.fft.fftfreq(self.ny, d=self.dy)

    @property
    def k2(self) -> npt.NDArray[np.float64]:
        return self.kx[:, None] ** 2 + self.ky[None, :] ** 2

    @property
    def k4(self) -> npt.NDArray[np.float64]:
        return self.k2**2

    def fft(self, values: npt.ArrayLike) -> npt.NDArray[np.complex128]:
        array = np.asarray(values, dtype=np.complex128)
        if array.shape != self.shape:
            raise ValueError(f"Expected array shape {self.shape}, got {array.shape}.")
        return np.fft.fft2(array)

    def ifft_real(self, coeffs: npt.ArrayLike) -> npt.NDArray[np.float64]:
        array = np.asarray(coeffs, dtype=np.complex128)
        if array.shape != self.shape:
            raise ValueError(f"Expected array shape {self.shape}, got {array.shape}.")
        values = np.fft.ifft2(array)
        max_imag = float(np.max(np.abs(np.imag(values))))
        scale = max(1.0, float(np.max(np.abs(np.real(values)))))
        if max_imag > 1.0e-10 * scale:
            raise ValueError(
                f"Expected a nearly real inverse FFT, got max imaginary part {max_imag:.3e}."
            )
        return np.asarray(np.real(values), dtype=np.float64)

    def laplacian(self, values: npt.ArrayLike) -> npt.NDArray[np.float64]:
        coeffs = self.fft(values)
        return self.ifft_real(-self.k2 * coeffs)

    def spectral_derivative_x(self, values: npt.ArrayLike) -> npt.NDArray[np.float64]:
        coeffs = self.fft(values)
        return np.asarray(np.real(np.fft.ifft2(1j * self.kx[:, None] * coeffs)), dtype=np.float64)

    def spectral_derivative_y(self, values: npt.ArrayLike) -> npt.NDArray[np.float64]:
        coeffs = self.fft(values)
        return np.asarray(np.real(np.fft.ifft2(1j * self.ky[None, :] * coeffs)), dtype=np.float64)


@dataclass(frozen=True)
class Candidate:
    name: str
    description: str
    field0: np.ndarray
    rank: int
    component_energies: Callable[[np.ndarray], np.ndarray]
    component_forces: Callable[[np.ndarray], np.ndarray]
    jacobian_apply: Callable[[np.ndarray, np.ndarray], np.ndarray]


def inner(grid: PeriodicFFTGrid2D, left: np.ndarray, right: np.ndarray) -> float:
    return float(grid.cell_area * np.sum(np.asarray(left, dtype=float) * np.asarray(right, dtype=float)))


def l2_norm(grid: PeriodicFFTGrid2D, values: np.ndarray) -> float:
    return float(np.sqrt(inner(grid, values, values)))


def linear_apply(grid: PeriodicFFTGrid2D, field: np.ndarray, epsilon2: float) -> np.ndarray:
    return grid.ifft_real(float(epsilon2) * grid.k2 * grid.fft(np.asarray(field, dtype=float)))


def apply_linear_inverse(grid: PeriodicFFTGrid2D, values: np.ndarray, dt: float, epsilon2: float) -> np.ndarray:
    return grid.ifft_real(grid.fft(np.asarray(values, dtype=float)) / (1.0 + float(dt) * float(epsilon2) * grid.k2))


def q_state(candidate: Candidate, field: np.ndarray) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    energies = np.asarray(candidate.component_energies(field), dtype=float)
    forces = np.asarray(candidate.component_forces(field), dtype=float)
    q_values = np.sqrt(np.maximum(energies, TINY))
    q_scalar = float(np.sqrt(max(float(np.sum(energies)), TINY)))
    return q_scalar, q_values, forces, np.sum(forces, axis=0)


def plain_sav_step(
    *,
    grid: PeriodicFFTGrid2D,
    field: np.ndarray,
    q_used: float,
    candidate: Candidate,
    dt: float,
    epsilon2: float,
) -> dict[str, object]:
    q_exact, _q_values, _forces, total_force = q_state(candidate, field)
    omega = float(q_used) / max(q_exact, TINY)
    h = total_force / max(q_exact, TINY)
    rhs0 = apply_linear_inverse(
        grid,
        -float(dt) * (linear_apply(grid, field, epsilon2) + omega * total_force),
        dt,
        epsilon2,
    )
    u = apply_linear_inverse(grid, -0.5 * float(dt) * h, dt, epsilon2)
    c = inner(grid, h, rhs0)
    m = inner(grid, h, u)
    z = c / max(1.0 - m, TINY)
    sigma = rhs0 + z * u
    return {
        "field": np.asarray(field + sigma, dtype=float),
        "sigma": sigma,
        "q_next": float(q_used + 0.5 * inner(grid, h, sigma)),
        "omega": omega,
    }


def rank_sav_step(
    *,
    grid: PeriodicFFTGrid2D,
    field: np.ndarray,
    q_used: float,
    candidate: Candidate,
    dt: float,
    epsilon2: float,
) -> dict[str, object]:
    q_exact, q_values, forces, total_force = q_state(candidate, field)
    omega = float(q_used) / max(q_exact, TINY)
    rhs0 = apply_linear_inverse(
        grid,
        -float(dt) * (linear_apply(grid, field, epsilon2) + omega * total_force),
        dt,
        epsilon2,
    )
    h_scalar = total_force / max(q_exact, TINY)
    h_values = forces / np.maximum(q_values[:, None, None], TINY)
    u_values = np.stack([apply_linear_inverse(grid, -0.5 * float(dt) * h, dt, epsilon2) for h in h_values], axis=0)
    c_vec = np.asarray([inner(grid, h_values[a], rhs0) for a in range(candidate.rank)], dtype=float)
    m_mat = np.asarray(
        [[inner(grid, h_values[row], u_values[col]) for col in range(candidate.rank)] for row in range(candidate.rank)],
        dtype=float,
    )
    s_vec = np.linalg.solve(np.eye(candidate.rank) - m_mat, c_vec)
    sigma = rhs0 + np.einsum("a,axy->xy", s_vec, u_values)
    scalar_coord = inner(grid, h_scalar, sigma)
    rank_coords = np.asarray([inner(grid, h_values[a], sigma) for a in range(candidate.rank)], dtype=float)
    scalar_action = 0.5 * scalar_coord * scalar_coord
    rank_action = 0.5 * float(np.sum(rank_coords * rank_coords))
    return {
        "field": np.asarray(field + sigma, dtype=float),
        "sigma": sigma,
        "q_next": float(q_used + 0.5 * scalar_coord),
        "omega": omega,
        "rank_action_over_scalar": rank_action / max(scalar_action, TINY),
    }


@dataclass(frozen=True)
class HighRankSpec:
    name: str
    coeffs: tuple[float, ...]


def normalized_mode(grid: PeriodicFFTGrid2D, values: np.ndarray) -> np.ndarray:
    norm = l2_norm(grid, values)
    if norm <= TINY:
        raise ValueError("zero mode")
    return np.asarray(values / norm, dtype=float)


def build_ten_modes(grid: PeriodicFFTGrid2D) -> list[np.ndarray]:
    x, y = grid.mesh()
    raw = [
        np.cos(x),
        np.cos(y),
        np.cos(2.0 * x + y),
        np.sin(2.0 * x - y),
        np.cos(3.0 * x + 2.0 * y),
        np.sin(3.0 * x - y),
        np.cos(4.0 * x + y),
        np.sin(x + 3.0 * y),
        np.cos(5.0 * x + 2.0 * y),
        np.sin(2.0 * x + 4.0 * y),
    ]
    return [normalized_mode(grid, values) for values in raw]


def rank_groups(num_components: int, rank: int) -> list[np.ndarray]:
    if rank < 1 or rank > num_components:
        raise ValueError(f"rank must be in [1,{num_components}], got {rank}")
    return [np.asarray(group, dtype=int) for group in np.array_split(np.arange(num_components), rank)]


def build_candidate(
    *,
    grid: PeriodicFFTGrid2D,
    spec: HighRankSpec,
    rank: int,
) -> tuple[Candidate, list[np.ndarray], np.ndarray, np.ndarray, list[np.ndarray]]:
    modes = build_ten_modes(grid)
    if len(spec.coeffs) != len(modes):
        raise ValueError("coefficient vector must have length 10")
    field0 = sum(coeff * mode for coeff, mode in zip(spec.coeffs, modes))
    gammas = np.linspace(9.0, 4.5, len(modes))
    targets = np.linspace(1.25, 0.80, len(modes))
    groups = rank_groups(len(modes), rank)

    def projections(field: np.ndarray) -> np.ndarray:
        return np.asarray([inner(grid, field, mode) for mode in modes], dtype=float)

    def base_energies(field: np.ndarray) -> np.ndarray:
        p = projections(field)
        return gammas * 0.25 * (p * p - targets * targets) ** 2

    def base_forces(field: np.ndarray) -> np.ndarray:
        p = projections(field)
        return np.stack(
            [gammas[j] * (p[j] * p[j] - targets[j] * targets[j]) * p[j] * modes[j] for j in range(len(modes))],
            axis=0,
        )

    def component_energies(field: np.ndarray) -> np.ndarray:
        e = base_energies(field)
        return np.asarray([float(np.sum(e[group])) + MODE_SHIFT * len(group) for group in groups], dtype=float)

    def component_forces(field: np.ndarray) -> np.ndarray:
        f = base_forces(field)
        return np.stack([np.sum(f[group], axis=0) for group in groups], axis=0)

    def jacobian_apply(field: np.ndarray, vec: np.ndarray) -> np.ndarray:
        p = projections(field)
        vp = np.asarray([inner(grid, vec, mode) for mode in modes], dtype=float)
        out = np.zeros_like(field, dtype=float)
        for j, mode in enumerate(modes):
            out += gammas[j] * (3.0 * p[j] * p[j] - targets[j] * targets[j]) * vp[j] * mode
        return out

    candidate = Candidate(
        name=f"ten_mode_finite_rank_{spec.name}_rank{rank}",
        description="Ten-component finite-rank nonlocal reaction-diffusion model.",
        field0=np.asarray(field0, dtype=float),
        rank=rank,
        component_energies=component_energies,
        component_forces=component_forces,
        jacobian_apply=jacobian_apply,
    )
    return candidate, modes, gammas, targets, groups


def step_candidate(
    *,
    grid: PeriodicFFTGrid2D,
    field: np.ndarray,
    q_value: float,
    candidate: Candidate,
    dt: float,
    epsilon2: float,
) -> dict[str, object]:
    if candidate.rank == 1:
        return plain_sav_step(grid=grid, field=field, q_used=q_value, candidate=candidate, dt=dt, epsilon2=epsilon2)
    return rank_sav_step(grid=grid, field=field, q_used=q_value, candidate=candidate, dt=dt, epsilon2=epsilon2)


SPEC_LIBRARY: dict[str, HighRankSpec] = {
    "mixed": HighRankSpec(
        name="mixed",
        coeffs=(0.95, -0.35, 0.70, -0.55, 0.40, -0.30, 0.52, -0.44, 0.33, -0.25),
    ),
    "balanced": HighRankSpec(
        name="balanced",
        coeffs=(0.90, -0.80, 0.75, -0.70, 0.65, -0.60, 0.55, -0.50, 0.45, -0.40),
    ),
    "low_dominant": HighRankSpec(
        name="low_dominant",
        coeffs=(1.05, -0.85, 0.45, -0.35, 0.25, -0.20, 0.15, -0.12, 0.10, -0.08),
    ),
}
