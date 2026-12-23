"""Starter template for LAB-14: Ridge & Elastic Net Coordinate Descent."""
from __future__ import annotations
import numpy as np


def fit_ridge_unpenalized_intercept(X: np.ndarray, y: np.ndarray, lam: float) -> tuple[float, np.ndarray]:
    """Minimize ||X w + b - y||_2^2 + lam * ||w||_2^2 (intercept b NOT penalized). Return (b, w)."""
    raise NotImplementedError("Implement fit_ridge_unpenalized_intercept")


def soft_threshold(z: float, gamma: float) -> float:
    """Return sign(z) * max(0, |z| - gamma)."""
    raise NotImplementedError("Implement soft_threshold")


def fit_elastic_net_cd(
    X: np.ndarray,
    y: np.ndarray,
    lam: float,
    l1_ratio: float = 1.0,
    max_iter: int = 500,
    tol: float = 1e-7,
) -> tuple[float, np.ndarray]:
    """Minimize (1/(2n))||Xw + b - y||^2 + lam*(l1_ratio*||w||_1 + 0.5*(1-l1_ratio)*||w||_2^2)."""
    raise NotImplementedError("Implement fit_elastic_net_cd")
