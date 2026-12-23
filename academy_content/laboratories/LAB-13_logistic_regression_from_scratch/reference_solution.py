"""Verified reference solution for LAB-13."""
import numpy as np

def bce_loss_and_grad(X: np.ndarray, y: np.ndarray, w0: float, w: np.ndarray, l2_reg: float):
    n = len(y)
    z = w0 + X @ w
    p = 1.0 / (1.0 + np.exp(-np.clip(z, -35.0, 35.0)))
    bce = float(np.mean(np.logaddexp(0.0, z) - y * z))
    reg = 0.5 * (l2_reg / n) * float(np.dot(w, w))
    diff = (p - y) / n
    grad_w0 = float(np.sum(diff))
    grad_w = X.T @ diff + (l2_reg / n) * w
    return bce + reg, grad_w0, grad_w

def fit_logistic_gd(X: np.ndarray, y: np.ndarray, l2_reg: float = 1.0, lr: float = 0.2, steps: int = 300):
    w0 = 0.0
    w = np.zeros(X.shape[1], dtype=float)
    for _ in range(steps):
        _, g0, gw = bce_loss_and_grad(X, y, w0, w, l2_reg)
        w0 -= lr * g0
        w -= lr * gw
    return w0, w
