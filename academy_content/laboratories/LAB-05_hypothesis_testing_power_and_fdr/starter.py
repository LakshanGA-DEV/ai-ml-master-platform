"""Starter template for LAB-05: Welch t-test, Power Analysis & BH FDR."""
from __future__ import annotations
import numpy as np


def welch_t_test(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    """Return (t_stat, welch_df, two_sided_p_value) for difference mean(b) - mean(a)."""
    raise NotImplementedError("Implement welch_t_test")


def required_sample_size_per_arm(sigma: float, mde: float, alpha: float = 0.05, power: float = 0.80) -> int:
    """Return integer ceiling sample size per arm for two-sided equal-variance z-test."""
    raise NotImplementedError("Implement required_sample_size_per_arm")


def benjamini_hochberg_reject(p_values: np.ndarray, q: float = 0.05) -> np.ndarray:
    """Return boolean mask of hypotheses rejected by Benjamini-Hochberg at FDR level q."""
    raise NotImplementedError("Implement benjamini_hochberg_reject")
