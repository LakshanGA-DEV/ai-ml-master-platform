"""Deterministic linear adaptation synthetic data for LAB-33."""
from __future__ import annotations
import numpy as np

def generate_lab33_data(d_in: int = 32, d_out: int = 24, n: int = 64, seed: int = 42):
    rng = np.random.default_rng(seed)
    W0 = rng.normal(0.0, 0.2, size=(d_out, d_in))
    X = rng.normal(0.0, 1.0, size=(n, d_in))
    delta_true = rng.normal(0.0, 0.3, size=(d_out, 2)) @ rng.normal(0.0, 0.3, size=(2, d_in))
    Y = X @ (W0 + delta_true).T
    return W0, X, Y
