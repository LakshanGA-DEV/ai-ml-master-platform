"""Deterministic sparse + collinear regression generator for LAB-14."""
from __future__ import annotations
import numpy as np


def generate_lab14_sparse_data(seed: int = 42) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n, d = 200, 10
    X = rng.normal(0.0, 1.0, size=(n, d))
    true_w = np.array([4.0, -3.0, 2.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    y = 5.0 + X @ true_w + rng.normal(0.0, 0.5, size=n)
    return X, y, true_w
