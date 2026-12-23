"""Deterministic data generator for LAB-16."""
from __future__ import annotations
import numpy as np


def generate_lab16_data(seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = 240
    X = rng.uniform(-2.0, 2.0, size=(n, 2))
    # Non-linear quadrant (XOR) label with a clean margin
    y = ((X[:, 0] * X[:, 1]) > 0).astype(int)
    return X, y
