"""Deterministic data generator for LAB-08."""
from __future__ import annotations
import numpy as np


def generate_lab08_data(seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n, d = 120, 8
    latent = rng.normal(0.0, 1.0, size=(n, 3))
    W = np.array(
        [
            [3.0, 2.5, 0.0, 0.5, -1.0, 0.2, 0.0, 1.2],
            [0.0, 0.5, 2.2, -1.8, 0.4, 0.9, -0.7, 0.1],
            [0.3, -0.2, 0.1, 0.4, 1.5, -1.4, 1.1, -0.5],
        ]
    )
    noise = rng.normal(0.0, 0.15, size=(n, d))
    return latent @ W + noise + np.linspace(-2.0, 5.0, d)
