"""Reference solution for LAB-10: Conditioning, Cholesky & Gradcheck."""
from __future__ import annotations
from typing import Callable
import numpy as np


def stable_spd_logdet(A: np.ndarray) -> float:
    L = np.linalg.cholesky(np.asarray(A, dtype=np.float64))
    return float(2.0 * np.sum(np.log(np.diag(L))))


def solve_ols_qr(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    Q, R = np.linalg.qr(np.asarray(X, dtype=np.float64), mode="reduced")
    return np.linalg.solve(R, Q.T @ np.asarray(y, dtype=np.float64))


def central_finite_diff_grad(
    fn: Callable[[np.ndarray], float], x: np.ndarray, eps: float = 1e-6
) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    grad = np.zeros_like(x)
    for i in range(len(x)):
        xp = x.copy(); xp[i] += eps
        xm = x.copy(); xm[i] -= eps
        grad[i] = (fn(xp) - fn(xm)) / (2.0 * eps)
    return grad
