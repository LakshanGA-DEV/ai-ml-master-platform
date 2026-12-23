"""Reference solution for LAB-06: Conjugate Bayes & Bootstrap CIs."""
from __future__ import annotations
from typing import Callable
import numpy as np


def beta_binomial_posterior(
    alpha_prior: float, beta_prior: float, successes: int, trials: int
) -> tuple[float, float, float, float]:
    if alpha_prior <= 0 or beta_prior <= 0:
        raise ValueError("Prior parameters must be strictly positive.")
    if not (0 <= successes <= trials):
        raise ValueError("Must satisfy 0 <= successes <= trials.")
    a_post = float(alpha_prior + successes)
    b_post = float(beta_prior + (trials - successes))
    mean = a_post / (a_post + b_post)
    var = (a_post * b_post) / (((a_post + b_post) ** 2) * (a_post + b_post + 1.0))
    return a_post, b_post, mean, var


def posterior_predictive_prob(alpha_post: float, beta_post: float) -> float:
    return float(alpha_post / (alpha_post + beta_post))


def normal_normal_posterior(
    mu0: float, tau0_sq: float, data: np.ndarray, sigma_sq: float
) -> tuple[float, float]:
    x = np.asarray(data, dtype=float)
    n = len(x)
    prec0 = 1.0 / tau0_sq
    prec_data = n / sigma_sq
    prec_post = prec0 + prec_data
    tau_n_sq = 1.0 / prec_post
    mu_n = tau_n_sq * (prec0 * mu0 + (np.sum(x) / sigma_sq))
    return float(mu_n), float(tau_n_sq)


def bootstrap_confidence_interval(
    data: np.ndarray,
    stat_fn: Callable[[np.ndarray], float],
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float]:
    arr = np.asarray(data, dtype=float)
    point = float(stat_fn(arr))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    samples = arr[idx]
    boot_stats = np.array([float(stat_fn(row)) for row in samples], dtype=float)
    low, high = np.quantile(boot_stats, [alpha / 2.0, 1.0 - alpha / 2.0])
    return point, float(low), float(high)
