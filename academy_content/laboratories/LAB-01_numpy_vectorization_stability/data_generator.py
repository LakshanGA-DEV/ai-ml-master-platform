"""Deterministic synthetic data generator for LAB-01."""
import numpy as np

def generate_lab01_data(seed: int = 42):
    rng = np.random.default_rng(seed)
    logits = rng.normal(loc=1000.0, scale=5.0, size=(16, 5))
    A = rng.normal(size=(12, 8))
    B = rng.normal(size=(7, 8))
    return logits, A, B
