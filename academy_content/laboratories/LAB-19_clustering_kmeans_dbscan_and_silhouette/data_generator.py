"""Deterministic 3-blob and outlier cluster datasets for LAB-19."""
from __future__ import annotations
import numpy as np

def generate_three_blobs(seed: int = 42):
    rng = np.random.default_rng(seed)
    c0 = rng.normal([0.0, 0.0], 0.35, size=(40, 2))
    c1 = rng.normal([5.0, 0.0], 0.35, size=(40, 2))
    c2 = rng.normal([2.5, 4.5], 0.35, size=(40, 2))
    X = np.vstack([c0, c1, c2])
    y = np.array([0] * 40 + [1] * 40 + [2] * 40)
    return X, y

def generate_blobs_with_outliers(seed: int = 7):
    X, _ = generate_three_blobs(seed)
    outliers = np.array([[15.0, 15.0], [-12.0, 10.0], [10.0, -10.0]])
    return np.vstack([X, outliers])
