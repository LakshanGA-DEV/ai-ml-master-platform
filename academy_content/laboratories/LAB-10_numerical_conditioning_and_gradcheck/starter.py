"""Starter template for LAB-10: Conditioning, Cholesky & Gradcheck."""
from __future__ import annotations
from typing import Callable
import numpy as np


def stable_spd_logdet(A: np.ndarray) -> float:
    """Compute ln(det(A)) for SPD matrix A using Cholesky without calling np.linalg.det."""
    raise NotImplementedError("Implement stable_spd_logdet")


def solve_ols_qr(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Solve min ||Xw - y||_2 via thin QR decomposition (avoiding X^T X normal equations)."""
    raise NotImplementedError("Implement solve_ols_qr")


def central_finite_diff_grad(
    fn: Callable[[np.ndarray], float], x: np.ndarray, eps: float = 1e-6
) -> np.ndarray:
    """Compute central finite-difference gradient of scalar fn at float64 vector x."""
    raise NotImplementedError("Implement central_finite_diff_grad")
