"""Deterministic data generator for LAB-05."""
from __future__ import annotations
import numpy as np


def generate_lab05_ab_data(seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    a = rng.normal(10.0, 2.0, size=180)
    b = rng.normal(10.8, 3.0, size=220)
    return a, b
