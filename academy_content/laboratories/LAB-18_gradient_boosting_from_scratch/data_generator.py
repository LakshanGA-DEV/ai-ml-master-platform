"""Deterministic 1D/2D heteroscedastic synthetic regression data for LAB-18."""
from __future__ import annotations
import numpy as np

def generate_lab18_data(n: int = 300, seed: int = 42):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-2.0, 2.0, size=(n, 2))
    signal = 2.0 * np.sin(1.5 * X[:, 0]) + 0.8 * X[:, 1] ** 2
    noise_scale = 0.25 + 0.35 * np.abs(X[:, 0])
    y = signal + rng.normal(0.0, noise_scale)
    split = int(0.75 * n)
    return X[:split], y[:split], X[split:], y[split:]
