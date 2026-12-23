"""Deterministic overconfident logits and heteroscedastic quantile data for LAB-20."""
from __future__ import annotations
import numpy as np

def generate_overconfident_logits(n: int = 1200, seed: int = 42):
    rng = np.random.default_rng(seed)
    true_z = rng.normal(0.0, 1.5, size=n)
    true_p = 1.0 / (1.0 + np.exp(-true_z))
    y = rng.binomial(1, true_p)
    # Overconfident logits scaled by 3.5x
    over_z = 3.5 * true_z
    mid = n // 2
    return over_z[:mid], y[:mid], over_z[mid:], y[mid:]

def generate_cqr_data(n: int = 1000, seed: int = 42):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, 4.0, size=n)
    sigma = 0.3 + 0.4 * x
    y = np.sin(x) + rng.normal(0.0, sigma)
    # Slightly under-covering base quantile estimates
    q_lo = np.sin(x) - 0.6 * sigma
    q_hi = np.sin(x) + 0.6 * sigma
    mid = n // 2
    return q_lo[:mid], q_hi[:mid], y[:mid], q_lo[mid:], q_hi[mid:], y[mid:]
