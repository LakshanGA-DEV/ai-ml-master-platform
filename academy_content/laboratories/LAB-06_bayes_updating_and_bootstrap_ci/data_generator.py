"""Deterministic data generator for LAB-06."""
from __future__ import annotations
import numpy as np


def generate_lab06_data(seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    bernoulli_obs = rng.binomial(1, 0.32, size=80)
    normal_obs = rng.normal(loc=5.4, scale=2.0, size=60)
    return bernoulli_obs, normal_obs
