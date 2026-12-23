"""Deterministic baseline and drifted feature streams for LAB-12."""
from __future__ import annotations
import numpy as np

def generate_lab12_streams(seed: int = 42):
    rng = np.random.default_rng(seed)
    baseline = rng.normal(loc=0.0, scale=1.0, size=2000)
    stable = rng.normal(loc=0.02, scale=1.01, size=2000)
    drifted = rng.normal(loc=1.2, scale=1.3, size=2000)
    return baseline, stable, drifted
