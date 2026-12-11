"""Levenberg-Marquardt least squares and finite-difference Jacobians."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass
class LMResult:
    x: np.ndarray
    residual: np.ndarray
    cost: float  # sum of squared residuals
    iterations: int


def numeric_jacobian(f: Callable[[np.ndarray], np.ndarray], x: np.ndarray, rel_step: float = 1e-6) -> np.ndarray:
    """Central-difference Jacobian of f at x."""
    cols = []
    for j in range(x.size):
        h = rel_step * max(1.0, abs(x[j]))
        xp, xm = x.copy(), x.copy()
        xp[j] += h
        xm[j] -= h
        cols.append((f(xp) - f(xm)) / (2.0 * h))
    return np.stack(cols, axis=1)


def levenberg_marquardt(
    residual: Callable[[np.ndarray], np.ndarray],
    jacobian: Callable[[np.ndarray], np.ndarray],
    x0: np.ndarray,
    max_iter: int = 100,
    ftol: float = 1e-10,
    xtol: float = 1e-12,
) -> LMResult:
    """Minimise ||residual(x)||^2 with Marquardt's diagonal damping."""
    x = np.asarray(x0, dtype=float).copy()
    r = residual(x)
    cost = float(r @ r)
    lam = 1e-3
    it = 0
    for it in range(1, max_iter + 1):
        J = jacobian(x)
        A = J.T @ J
        g = J.T @ r
        D = np.maximum(np.diag(A), 1e-12)
        improved = False
        while lam < 1e12:
            try:
                dx = np.linalg.solve(A + lam * np.diag(D), -g)
            except np.linalg.LinAlgError:
                lam *= 10.0
                continue
            r_new = residual(x + dx)
            cost_new = float(r_new @ r_new)
            if cost_new < cost:
                improved = True
                break
            lam *= 10.0
        if not improved:
            break
        x = x + dx
        r = r_new
        decrease = cost - cost_new
        cost = cost_new
        lam = max(lam / 10.0, 1e-12)
        if decrease <= ftol * cost or np.linalg.norm(dx) <= xtol * (np.linalg.norm(x) + xtol):
            break
    return LMResult(x=x, residual=r, cost=cost, iterations=it)
