"""Reference solution for LAB-07: Convex Optimization & Momentum."""
from __future__ import annotations
import math
import numpy as np


def is_psd(H: np.ndarray, tol: float = 1e-10) -> bool:
    H = np.asarray(H, dtype=float)
    if H.ndim != 2 or H.shape[0] != H.shape[1]:
        return False
    if not np.allclose(H, H.T, atol=tol):
        return False
    return bool(np.all(np.linalg.eigvalsh(H) >= -tol))


def _quad_loss(Q: np.ndarray, b: np.ndarray, x: np.ndarray) -> float:
    return float(0.5 * x @ (Q @ x) - b @ x)


def minimize_quadratic_gd(
    Q: np.ndarray, b: np.ndarray, x0: np.ndarray, lr: float, steps: int
) -> tuple[np.ndarray, list[float]]:
    x = np.asarray(x0, dtype=float).copy()
    hist = [_quad_loss(Q, b, x)]
    for _ in range(steps):
        g = Q @ x - b
        x = x - lr * g
        hist.append(_quad_loss(Q, b, x))
    return x, hist


def minimize_quadratic_momentum(
    Q: np.ndarray, b: np.ndarray, x0: np.ndarray, lr: float, beta: float, steps: int
) -> tuple[np.ndarray, list[float]]:
    x = np.asarray(x0, dtype=float).copy()
    v = np.zeros_like(x)
    hist = [_quad_loss(Q, b, x)]
    for _ in range(steps):
        g = Q @ x - b
        v = beta * v + g
        x = x - lr * v
        hist.append(_quad_loss(Q, b, x))
    return x, hist


def warmup_cosine_lr(step: int, warmup_steps: int, total_steps: int, lr_max: float, lr_min: float = 0.0) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return float(lr_max * (step / warmup_steps))
    if step >= total_steps:
        return float(lr_min)
    prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return float(lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog)))
