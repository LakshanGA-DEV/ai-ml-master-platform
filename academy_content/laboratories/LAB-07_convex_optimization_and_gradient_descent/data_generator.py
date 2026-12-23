"""Deterministic ill-conditioned convex quadratic generator for LAB-07."""
from __future__ import annotations
import numpy as np


def generate_lab07_quadratic() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Condition number kappa = 50 / 1 = 50
    Q = np.array([[1.0, 0.0], [0.0, 50.0]])
    b = np.array([2.0, -100.0])
    x0 = np.array([-8.0, 4.0])
    return Q, b, x0
