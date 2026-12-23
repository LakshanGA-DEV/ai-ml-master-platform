"""Deterministic non-linear Friedman-style synthetic regression dataset for LAB-17."""
from __future__ import annotations
import numpy as np

def generate_lab17_data(n: int = 320, seed: int = 42):
    rng = np.random.default_rng(seed)
    X = rng.uniform(0.0, 1.0, size=(n, 6))
    y = (
        10.0 * np.sin(np.pi * X[:, 0] * X[:, 1])
        + 20.0 * (X[:, 2] - 0.5) ** 2
        + 10.0 * X[:, 3]
        + 5.0 * X[:, 4]
        + rng.normal(0.0, 1.0, size=n)
    )
    split = int(0.75 * n)
    return X[:split], y[:split], X[split:], y[split:]
