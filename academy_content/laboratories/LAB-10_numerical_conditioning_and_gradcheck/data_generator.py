"""Deterministic ill-conditioned matrix generator for LAB-10."""
from __future__ import annotations
import numpy as np


def generate_lauchli_problem(eps: float = 1e-7) -> tuple[np.ndarray, np.ndarray]:
    # Classic ill-conditioned least-squares benchmark where normal equations lose precision
    X = np.array([[1.0, 1.0, 1.0], [eps, 0.0, 0.0], [0.0, eps, 0.0], [0.0, 0.0, eps]], dtype=np.float64)
    y = np.array([1.0, eps, 2.0 * eps, 3.0 * eps], dtype=np.float64)
    return X, y
