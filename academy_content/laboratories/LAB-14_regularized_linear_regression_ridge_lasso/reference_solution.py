"""Reference solution for LAB-14: Ridge & Elastic Net Coordinate Descent."""
from __future__ import annotations
import numpy as np


def fit_ridge_unpenalized_intercept(X: np.ndarray, y: np.ndarray, lam: float) -> tuple[float, np.ndarray]:
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    n, d = X.shape
    X_aug = np.column_stack([np.ones(n), X])
    D = np.eye(d + 1)
    D[0, 0] = 0.0  # Never penalize intercept!
    theta = np.linalg.solve(X_aug.T @ X_aug + lam * D, X_aug.T @ y)
    return float(theta[0]), theta[1:]


def soft_threshold(z: float, gamma: float) -> float:
    if z > gamma:
        return float(z - gamma)
    if z < -gamma:
        return float(z + gamma)
    return 0.0


def fit_elastic_net_cd(
    X: np.ndarray,
    y: np.ndarray,
    lam: float,
    l1_ratio: float = 1.0,
    max_iter: int = 500,
    tol: float = 1e-7,
) -> tuple[float, np.ndarray]:
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    n, d = X.shape
    x_mean = X.mean(axis=0)
    y_mean = float(y.mean())
    Xc = X - x_mean
    yc = y - y_mean

    w = np.zeros(d, dtype=float)
    r = yc.copy()
    col_sq = np.sum(Xc ** 2, axis=0) / n

    for _ in range(max_iter):
        max_delta = 0.0
        for j in range(d):
            if col_sq[j] == 0.0:
                continue
            w_old = w[j]
            r += Xc[:, j] * w_old
            rho = float(np.dot(Xc[:, j], r) / n)
            w_new = soft_threshold(rho, lam * l1_ratio) / (col_sq[j] + lam * (1.0 - l1_ratio))
            w[j] = w_new
            r -= Xc[:, j] * w_new
            max_delta = max(max_delta, abs(w_new - w_old))
        if max_delta < tol:
            break

    b = float(y_mean - np.dot(x_mean, w))
    return b, w
