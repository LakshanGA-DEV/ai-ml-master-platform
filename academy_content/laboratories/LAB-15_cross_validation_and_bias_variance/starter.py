"""Starter template for LAB-15: GroupKFold, Rolling-Origin CV & Bias-Variance."""
from __future__ import annotations
import numpy as np


def group_kfold_indices(groups: np.ndarray, n_splits: int = 5) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return n_splits (train_idx, val_idx) pairs with zero shared group IDs across train and val."""
    raise NotImplementedError("Implement group_kfold_indices")


def rolling_origin_splits(
    n_steps: int, n_splits: int, val_size: int, embargo: int = 0
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return expanding-window (train_idx, val_idx) pairs with max(train) + embargo < min(val)."""
    raise NotImplementedError("Implement rolling_origin_splits")


def empirical_bias_variance(
    preds_matrix: np.ndarray, y_true: np.ndarray
) -> tuple[float, float, float]:
    """Given preds_matrix (n_runs, n_points) and noise-free y_true (n_points,), return (mean_bias2, mean_var, mean_mse)."""
    raise NotImplementedError("Implement empirical_bias_variance")
