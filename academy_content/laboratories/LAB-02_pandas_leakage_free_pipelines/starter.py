"""Starter template for LAB-02: Leakage-Free Tabular & Temporal Pipelines."""
from __future__ import annotations
import numpy as np
import pandas as pd


def temporal_group_split(
    df: pd.DataFrame, time_col: str, cutoff_date: str | pd.Timestamp
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split df into train (time < cutoff) and test (time >= cutoff) without mutating df."""
    raise NotImplementedError("Implement temporal_group_split")


def fit_transform_imputer_scaler(
    train_df: pd.DataFrame, test_df: pd.DataFrame, num_cols: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, tuple[float, float, float]]]:
    """Fit median, mean, and std strictly on train_df (zero-std -> 1.0) and transform both splits."""
    raise NotImplementedError("Implement fit_transform_imputer_scaler")


def leakage_free_target_encode(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    cat_col: str,
    target_col: str,
    m: float = 10.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Leave-one-out Empirical-Bayes encoding on train_df; full-train smoothed encoding on test_df."""
    raise NotImplementedError("Implement leakage_free_target_encode")


def rolling_past_only_mean(
    df: pd.DataFrame, entity_col: str, time_col: str, val_col: str, window: int = 3
) -> pd.Series:
    """Strictly past-only rolling mean per entity ordered by time_col (current row excluded)."""
    raise NotImplementedError("Implement rolling_past_only_mean")
