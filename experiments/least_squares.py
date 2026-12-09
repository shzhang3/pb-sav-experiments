"""Regenerate the regularized least-squares histories in Figure 2."""
import numpy as np
from allen_cahn import ETA as COMPONENT_C, write_rows

DIMENSION = 80
ETA = 5.0
TINY = 1e-30


def build_problem() -> dict[str, np.ndarray | float]:
    rng = np.random.default_rng(7)
    d = DIMENSION
    l_diag = np.geomspace(0.03, 0.3, d)
    q1, _ = np.linalg.qr(rng.normal(size=(d, 2)))
    a1 = q1[:, 0]
    a2 = 0.35 * q1[:, 0] + np.sqrt(1.0 - 0.35**2) * q1[:, 1]
    a1 *= 4.0
    a2 *= 2.8
    x_star = rng.normal(size=d)
    x_star /= np.linalg.norm(x_star)
    b1 = float(a1 @ x_star)
    b2 = float(a2 @ x_star)
    x0 = rng.normal(size=d)
    x0 /= np.linalg.norm(x0)
    x0 *= 2.5
    return {"l_diag": l_diag, "a1": a1, "a2": a2, "b1": b1, "b2": b2, "x0": x0}


def residuals(x: np.ndarray, p: dict[str, np.ndarray | float]) -> np.ndarray:
    a1 = np.asarray(p["a1"])
    a2 = np.asarray(p["a2"])
    return np.array([float(a1 @ x - float(p["b1"])), float(a2 @ x - float(p["b2"]))])


def component_energies(x: np.ndarray, p: dict[str, np.ndarray | float]) -> np.ndarray:
    r = residuals(x, p)
    return 0.5 * r * r


def component_grads(x: np.ndarray, p: dict[str, np.ndarray | float]) -> np.ndarray:
    a1 = np.asarray(p["a1"])
    a2 = np.asarray(p["a2"])
    r = residuals(x, p)
    return np.vstack([r[0] * a1, r[1] * a2])


def objective(x: np.ndarray, p: dict[str, np.ndarray | float]) -> float:
    l_diag = np.asarray(p["l_diag"])
    return float(0.5 * np.sum(l_diag * x * x) + np.sum(component_energies(x, p)))


def e0_energy(x: np.ndarray, p: dict[str, np.ndarray | float]) -> float:
    l_diag = np.asarray(p["l_diag"])
    return float(0.5 * np.sum(l_diag * x * x))


def hessian(p: dict[str, np.ndarray | float]) -> np.ndarray:
    l_diag = np.asarray(p["l_diag"])
    a1 = np.asarray(p["a1"])
    a2 = np.asarray(p["a2"])
    return np.diag(l_diag) + np.outer(a1, a1) + np.outer(a2, a2)


def e1_hessian(p: dict[str, np.ndarray | float]) -> np.ndarray:
    a1 = np.asarray(p["a1"])
    a2 = np.asarray(p["a2"])
    return np.outer(a1, a1) + np.outer(a2, a2)


def minimizer(p: dict[str, np.ndarray | float]) -> np.ndarray:
    rhs = float(p["b1"]) * np.asarray(p["a1"]) + float(p["b2"]) * np.asarray(p["a2"])
    return np.linalg.solve(hessian(p), rhs)


def q_exact(x: np.ndarray, p: dict[str, np.ndarray | float]) -> float:
    return float(np.sqrt(max(np.sum(component_energies(x, p)) + 2.0 * COMPONENT_C, TINY)))


def bmat_for(x: np.ndarray, p: dict[str, np.ndarray | float], kind: str) -> np.ndarray:
    comps_e = component_energies(x, p)
    comps_g = component_grads(x, p)
    if kind == "plain":
        u = np.sum(comps_g, axis=0)
        q2 = float(np.sum(comps_e) + 2.0 * COMPONENT_C)
        return np.outer(u, u) / max(2.0 * q2, TINY)
    if kind == "rank2":
        b = np.zeros((DIMENSION, DIMENSION))
        for i in range(2):
            b += np.outer(comps_g[i], comps_g[i]) / max(2.0 * (comps_e[i] + COMPONENT_C), TINY)
        return b
    raise ValueError(kind)


def trajectory(problem, kind, label):
    x = problem["x0"].copy()
    l_diag = problem["l_diag"]
    f_min = objective(minimizer(problem), problem)
    h1 = e1_hessian(problem)
    h_norm = np.linalg.norm(h1, ord="fro")
    q = q_exact(x, problem)
    for iteration in range(201):
        b = bmat_for(x, problem, kind)
        yield dict(iteration=iteration, method=label, objective_gap=objective(x, problem)-f_min,
                   b_fro_error_to_e1_hessian=np.linalg.norm(b-h1, ord="fro")/h_norm)
        if iteration == 200:
            break
        qx = q_exact(x, problem)
        force = np.sum(component_grads(x, problem), axis=0)
        lhs = np.eye(DIMENSION) + ETA*np.diag(l_diag) + ETA*b
        dx = np.linalg.solve(lhs, -ETA*(l_diag*x + (q/qx)*force))
        q_tilde = q + 0.5*float(force @ dx)/qx
        x_new = x + dx
        drop = e0_energy(x, problem) + q*q - e0_energy(x_new, problem) - q_tilde*q_tilde
        cap = min(q_exact(x_new, problem)**2, q_tilde*q_tilde + max(drop, 0.0))
        q = float(np.sqrt(max(cap, TINY)))
        x = x_new


if __name__ == "__main__":
    problem = build_problem()
    rows = []
    for kind, label in (("plain", "relaxed SAV"), ("rank2", "relaxed rank-2 PB-SAV")):
        rows.extend(trajectory(problem, kind, label))
    write_rows("least_squares_figure_history.csv", rows)
