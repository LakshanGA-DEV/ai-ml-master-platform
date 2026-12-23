"""Deterministic 2D nonlinear dataset for LAB-25."""
from __future__ import annotations
import numpy as np

def generate_xor_blobs(n: int = 80, seed: int = 42):
    rng = np.random.default_rng(seed)
    X = rng.normal(0.0, 1.0, size=(n, 2))
    y = ((X[:, 0] * X[:, 1]) > 0).astype(np.float64).reshape(-1, 1)
    return X, y
