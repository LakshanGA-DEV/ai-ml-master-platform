"""Starter template for LAB-07: Convex Optimization & Momentum."""
from __future__ import annotations
import numpy as np


def is_psd(H: np.ndarray, tol: float = 1e-10) -> bool:
    """Return True iff symmetric matrix H is positive semidefinite (all eigenvalues >= -tol)."""
    raise NotImplementedError("Implement is_psd")


def minimize_quadratic_gd(
    Q: np.ndarray, b: np.ndarray, x0: np.ndarray, lr: float, steps: int
) -> tuple[np.ndarray, list[float]]:
    """Minimize 0.5 x^T Q x - b^T x via vanilla GD; return (x_final, loss_history)."""
    raise NotImplementedError("Implement minimize_quadratic_gd")


def minimize_quadratic_momentum(
    Q: np.ndarray, b: np.ndarray, x0: np.ndarray, lr: float, beta: float, steps: int
) -> tuple[np.ndarray, list[float]]:
    """Minimize 0.5 x^T Q x - b^T x via Polyak momentum v = beta*v + g, x = x - lr*v."""
    raise NotImplementedError("Implement minimize_quadratic_momentum")


def warmup_cosine_lr(step: int, warmup_steps: int, total_steps: int, lr_max: float, lr_min: float = 0.0) -> float:
    """Linear warmup over [0, warmup_steps], then cosine decay to lr_min at total_steps."""
    raise NotImplementedError("Implement warmup_cosine_lr")
