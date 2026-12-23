"""Reference solution for LAB-02: Leakage-Free Tabular & Temporal Pipelines."""
from __future__ import annotations
import numpy as np
import pandas as pd


def temporal_group_split(
    df: pd.DataFrame, time_col: str, cutoff_date: str | pd.Timestamp
) -> tuple[pd.DataFrame, pd.DataFrame]:
    cutoff = pd.Timestamp(cutoff_date)
    times = pd.to_datetime(df[time_col])
    train_df = df.loc[times < cutoff].copy().reset_index(drop=True)
    test_df = df.loc[times >= cutoff].copy().reset_index(drop=True)
    return train_df, test_df


def fit_transform_imputer_scaler(
    train_df: pd.DataFrame, test_df: pd.DataFrame, num_cols: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, tuple[float, float, float]]]:
    tr = train_df.copy()
    te = test_df.copy()
    stats: dict[str, tuple[float, float, float]] = {}
    for col in num_cols:
        med = float(tr[col].median())
        tr_imp = tr[col].fillna(med)
        te_imp = te[col].fillna(med)
        mean = float(tr_imp.mean())
        std = float(tr_imp.std(ddof=0))
        if std == 0.0 or np.isnan(std):
            std = 1.0
        tr[col] = (tr_imp - mean) / std
        te[col] = (te_imp - mean) / std
        stats[col] = (med, mean, std)
    return tr, te, stats


def leakage_free_target_encode(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    cat_col: str,
    target_col: str,
    m: float = 10.0,
) -> tuple[np.ndarray, np.ndarray]:
    y_train = train_df[target_col].to_numpy(dtype=float)
    cats_train = train_df[cat_col].astype(str).to_numpy()
    cats_test = test_df[cat_col].astype(str).to_numpy()

    total_sum = float(np.sum(y_train))
    n_train = len(y_train)
    global_prior = total_sum / n_train

    # Aggregate sums and counts per category on train
    cat_sums: dict[str, float] = {}
    cat_counts: dict[str, int] = {}
    for c, yv in zip(cats_train, y_train):
        cat_sums[c] = cat_sums.get(c, 0.0) + yv
        cat_counts[c] = cat_counts.get(c, 0) + 1

    # Leave-one-out Empirical-Bayes encoding for train rows
    train_enc = np.empty(n_train, dtype=float)
    for i, (c, yv) in enumerate(zip(cats_train, y_train)):
        loo_sum = cat_sums[c] - yv
        loo_cnt = cat_counts[c] - 1
        loo_prior = (total_sum - yv) / (n_train - 1) if n_train > 1 else global_prior
        train_enc[i] = (loo_sum + m * loo_prior) / (loo_cnt + m)

    # Full-train Empirical-Bayes encoding for test rows
    test_enc = np.empty(len(cats_test), dtype=float)
    for j, c in enumerate(cats_test):
        cnt = cat_counts.get(c, 0)
        s = cat_sums.get(c, 0.0)
        test_enc[j] = (s + m * global_prior) / (cnt + m)

    return train_enc, test_enc


def rolling_past_only_mean(
    df: pd.DataFrame, entity_col: str, time_col: str, val_col: str, window: int = 3
) -> pd.Series:
    ordered = df.sort_values([entity_col, time_col]).copy()
    past_mean = (
        ordered.groupby(entity_col, sort=False)[val_col]
        .transform(lambda s: s.shift(1).rolling(window=window, min_periods=1).mean())
    )
    return past_mean.reindex(df.index)
