"""Starter code for LAB-20: Calibration & Split CQR."""
from __future__ import annotations
import numpy as np

def fit_temperature_scaling(logits_cal: np.ndarray, y_cal: np.ndarray) -> float:
    raise NotImplementedError("Implement fit_temperature_scaling")

def compute_ece(probs: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    raise NotImplementedError("Implement compute_ece")

def split_cqr_intervals(q_lo_cal, q_hi_cal, y_cal, q_lo_test, q_hi_test, alpha: float = 0.2):
    raise NotImplementedError("Implement split_cqr_intervals")
