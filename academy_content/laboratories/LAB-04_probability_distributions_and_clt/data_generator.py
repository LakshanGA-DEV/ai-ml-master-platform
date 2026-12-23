"""Deterministic data generator for LAB-04."""
from __future__ import annotations
import numpy as np


def generate_lab04_uniform(n: int = 50_000, seed: int = 42) -> np.ndarray:
    return np.random.default_rng(seed).uniform(0.0, 1.0, size=n)
