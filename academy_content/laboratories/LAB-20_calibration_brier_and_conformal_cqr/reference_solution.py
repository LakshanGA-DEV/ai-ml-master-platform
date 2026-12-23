"""Reference solution for LAB-20: Calibration & Split CQR."""
from __future__ import annotations
import numpy as np
from scipy.optimize import minimize_scalar

def sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z))

def fit_temperature_scaling(logits_cal: np.ndarray, y_cal: np.ndarray) -> float:
    y = np.asarray(y_cal, dtype=np.float64)
    z = np.asarray(logits_cal, dtype=np.float64)
    def nll(T: float) -> float:
        p = np.clip(sigmoid(z / T), 1e-12, 1.0 - 1e-12)
        return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
    res = minimize_scalar(nll, bounds=(0.1, 10.0), method="bounded")
    return float(res.x)

def compute_ece(probs: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    for b in range(n_bins):
        mask = (probs >= edges[b]) & (probs <= edges[b + 1] if b == n_bins - 1 else probs < edges[b + 1])
        if np.any(mask):
            ece += (mask.sum() / n) * abs(float(np.mean(probs[mask])) - float(np.mean(y[mask])))
    return float(ece)

def split_cqr_intervals(q_lo_cal, q_hi_cal, y_cal, q_lo_test, q_hi_test, alpha: float = 0.2):
    scores = np.maximum(q_lo_cal - y_cal, y_cal - q_hi_cal)
    n = len(scores)
    q_level = min(1.0, np.ceil((n + 1) * (1.0 - alpha)) / n)
    q_hat = float(np.quantile(scores, q_level, method="higher"))
    return q_lo_test - q_hat, q_hi_test + q_hat, q_hat
