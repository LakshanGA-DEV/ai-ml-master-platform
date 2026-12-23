"""Deterministic linearly-noisy binary classification data for LAB-13."""
import numpy as np

def generate_lab13_data(n: int = 400, seed: int = 42):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4))
    true_w = np.array([1.4, -1.1, 0.7, -0.5])
    logits = 0.2 + X @ true_w
    probs = 1.0 / (1.0 + np.exp(-logits))
    y = (rng.uniform(size=n) < probs).astype(float)
    return X[:300], y[:300], X[300:], y[300:]
