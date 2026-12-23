"""Deterministic heavy-tailed weight matrix with outlier channels for LAB-34."""
from __future__ import annotations
import numpy as np

def generate_outlier_weights(rows: int = 32, cols: int = 64, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    W = rng.normal(0.0, 0.1, size=(rows, cols))
    W[0, 0] = 6.5
    W[5, 17] = -5.8
    return W
