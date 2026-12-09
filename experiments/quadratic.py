"""Regenerate the quadratic optimization histories in Figure 1."""
import numpy as np
from allen_cahn import ETA as COMPONENT_C, write_rows

DIMENSION = 100
ETA = 10.0
TINY = 1e-30


def alphas() -> np.ndarray:
    vals = np.empty(DIMENSION)
    vals[0::2] = 1.0
    vals[1::2] = 1.0 / DIMENSION
    return vals


def objective(x: np.ndarray, a: np.ndarray) -> float:
    return float(np.sum(a * x * x))


def grad(x: np.ndarray, a: np.ndarray) -> np.ndarray:
    return 2.0 * a * x


def q_exact(x: np.ndarray, a: np.ndarray) -> float:
    return float(np.sqrt(max(objective(x, a) + COMPONENT_C * DIMENSION, TINY)))


def component_energies(x: np.ndarray, a: np.ndarray) -> np.ndarray:
    return a * x * x


def component_grads(x: np.ndarray, a: np.ndarray) -> np.ndarray:
    out = np.zeros((DIMENSION, DIMENSION))
    idx = np.arange(DIMENSION)
    out[idx, idx] = 2.0 * a * x
    return out


def bmat_for(x: np.ndarray, a: np.ndarray, kind: str) -> np.ndarray:
    g = grad(x, a)
    if kind == "plain":
        return np.outer(g, g) / max(2.0 * (objective(x, a) + COMPONENT_C * DIMENSION), TINY)

    ce = component_energies(x, a)
    cg = component_grads(x, a)
    if kind == "rank2":
        blocks = [np.flatnonzero(np.isclose(a, 1.0)), np.flatnonzero(np.isclose(a, 1.0 / DIMENSION))]
    else:
        raise ValueError(kind)

    b = np.zeros((DIMENSION, DIMENSION))
    for block in blocks:
        u = np.sum(cg[block], axis=0)
        q2 = float(np.sum(ce[block]) + COMPONENT_C * len(block))
        b += np.outer(u, u) / max(2.0 * q2, TINY)
    return b


def trajectory(kind, relaxed, label):
    a = alphas()
    x = np.ones(DIMENSION)
    q = q_exact(x, a)
    for iteration in range(301):
        qx = q_exact(x, a)
        yield dict(iteration=iteration, method=label, objective_gap=objective(x, a), q_over_Q=q/qx)
        if iteration == 300:
            break
        g = grad(x, a)
        b = bmat_for(x, a, kind)
        dx = np.linalg.solve(np.eye(DIMENSION)+ETA*b, -ETA*(q/qx)*g)
        q_tilde = q + 0.5*float(g @ dx)/qx
        x = x + dx
        if relaxed:
            target = q_exact(x, a)
            drop = max(q*q - q_tilde*q_tilde, 0.0)
            q = float(np.sqrt(max(min(target*target, q_tilde*q_tilde + drop), TINY)))
        else:
            q = q_tilde


if __name__ == "__main__":
    rows = []
    for kind, label, relaxed_label in (("plain", "SAV", "relaxed SAV"),
                                       ("rank2", "rank-2 PB-SAV", "relaxed rank-2 PB-SAV")):
        rows.extend(trajectory(kind, False, label))
        rows.extend(trajectory(kind, True, relaxed_label))
    write_rows("quadratic_figure_history.csv", rows)
