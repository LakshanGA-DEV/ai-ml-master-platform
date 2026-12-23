"""Starter template for LAB-06: Conjugate Bayes & Bootstrap CIs."""
from __future__ import annotations
from typing import Callable
import numpy as np


def beta_binomial_posterior(
    alpha_prior: float, beta_prior: float, successes: int, trials: int
) -> tuple[float, float, float, float]:
    """Return (alpha_post, beta_post, post_mean, post_var)."""
    raise NotImplementedError("Implement beta_binomial_posterior")


def posterior_predictive_prob(alpha_post: float, beta_post: float) -> float:
    """Exact predictive probability P(X_new = 1 | data) under Beta(alpha_post, beta_post)."""
    raise NotImplementedError("Implement posterior_predictive_prob")


def normal_normal_posterior(
    mu0: float, tau0_sq: float, data: np.ndarray, sigma_sq: float
) -> tuple[float, float]:
    """Exact Normal-Normal posterior (mu_n, tau_n_sq) for known observation variance sigma_sq."""
    raise NotImplementedError("Implement normal_normal_posterior")


def bootstrap_confidence_interval(
    data: np.ndarray,
    stat_fn: Callable[[np.ndarray], float],
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Return (point_estimate, ci_low, ci_high) using non-parametric percentile bootstrap."""
    raise NotImplementedError("Implement bootstrap_confidence_interval")
