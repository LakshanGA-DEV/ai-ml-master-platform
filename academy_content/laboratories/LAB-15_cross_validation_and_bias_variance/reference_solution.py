"""Reference solution for LAB-15: GroupKFold, Rolling-Origin CV & Bias-Variance."""
from __future__ import annotations
import numpy as np


def group_kfold_indices(groups: np.ndarray, n_splits: int = 5) -> list[tuple[np.ndarray, np.ndarray]]:
    groups = np.asarray(groups)
    uniq = np.unique(groups)
    if n_splits > len(uniq):
        raise ValueError("n_splits cannot exceed number of unique groups.")
    fold_of_group = {g: i % n_splits for i, g in enumerate(uniq)}
    row_folds = np.array([fold_of_group[g] for g in groups])
    splits = []
    for k in range(n_splits):
        val_idx = np.where(row_folds == k)[0]
        tr_idx = np.where(row_folds != k)[0]
        splits.append((tr_idx, val_idx))
    return splits


def rolling_origin_splits(
    n_steps: int, n_splits: int, val_size: int, embargo: int = 0
) -> list[tuple[np.ndarray, np.ndarray]]:
    min_train = n_steps - n_splits * val_size - embargo
    if min_train < 1:
        raise ValueError("Not enough steps for requested n_splits, val_size, and embargo.")
    splits = []
    for k in range(n_splits):
        train_end = min_train + k * val_size
        val_start = train_end + embargo
        val_end = val_start + val_size
        tr_idx = np.arange(0, train_end)
        val_idx = np.arange(val_start, val_end)
        splits.append((tr_idx, val_idx))
    return splits


def empirical_bias_variance(
    preds_matrix: np.ndarray, y_true: np.ndarray
) -> tuple[float, float, float]:
    P = np.asarray(preds_matrix, dtype=float)
    y = np.asarray(y_true, dtype=float)
    mean_pred = P.mean(axis=0)
    bias2 = float(np.mean((mean_pred - y) ** 2))
    var = float(np.mean(np.var(P, axis=0, ddof=0)))
    mse = float(np.mean((P - y[None, :]) ** 2))
    return bias2, var, mse
