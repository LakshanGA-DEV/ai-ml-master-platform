"""Reference solution for LAB-04: Distributions, Inverse-CDF & CLT."""
from __future__ import annotations
import numpy as np


def sample_exponential_inverse_cdf(u: np.ndarray, lam: float) -> np.ndarray:
    u = np.asarray(u, dtype=float)
    if lam <= 0:
        raise ValueError("lam must be > 0")
    u_safe = np.clip(u, 1e-15, 1.0 - 1e-15)
    return -np.log(1.0 - u_safe) / lam


def lognormal_mean_and_median(mu: float, sigma_sq: float) -> tuple[float, float]:
    return float(np.exp(mu + 0.5 * sigma_sq)), float(np.exp(mu))


def clt_sample_means(n_samples: int, n_trials: int, lam: float = 1.0, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    draws = rng.exponential(scale=1.0 / lam, size=(n_trials, n_samples))
    means = draws.mean(axis=1)
    return float(means.mean()), float(means.std(ddof=1))
