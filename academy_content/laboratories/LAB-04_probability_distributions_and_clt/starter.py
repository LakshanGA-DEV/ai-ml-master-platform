"""Starter template for LAB-04: Distributions, Inverse-CDF & CLT."""
from __future__ import annotations
import numpy as np


def sample_exponential_inverse_cdf(u: np.ndarray, lam: float) -> np.ndarray:
    """Transform Uniform(0,1) draws u into Exponential(rate=lam) draws via F^{-1}(u)."""
    raise NotImplementedError("Implement sample_exponential_inverse_cdf")


def lognormal_mean_and_median(mu: float, sigma_sq: float) -> tuple[float, float]:
    """Return exact (mean, median) of Y = exp(X) where X ~ Normal(mu, sigma_sq)."""
    raise NotImplementedError("Implement lognormal_mean_and_median")


def clt_sample_means(n_samples: int, n_trials: int, lam: float = 1.0, seed: int = 42) -> tuple[float, float]:
    """Draw n_trials i.i.d. Exponential(lam) samples of size n_samples; return (mean_of_means, std_of_means)."""
    raise NotImplementedError("Implement clt_sample_means")
