"""Strict DEV_SPRING (3-way train/cal/select) / TEST_FINAL partitioning, temporal CV, and grouped CV."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from adaptive_ml_lab.config import (
    COHORT_COLUMN,
    DEV_COHORT_NAME,
    EVENT_ID_COLUMN,
    FINAL_HOLDOUT_COHORT_NAME,
    LEARNER_ID_COLUMN,
    RANDOM_SEED,
    TIMESTAMP_COLUMN,
    LockedHoldoutError,
)


@dataclass(frozen=True)
class FoldSplit:
    """Train and validation positional indices within a development DataFrame."""

    name: str
    train_idx: np.ndarray
    val_idx: np.ndarray


@dataclass(frozen=True)
class DatasetPartitions:
    """Firewall-enforced dataset partitions isolating TEST_FINAL from all development.

    Inside DEV_SPRING, a strict 3-way chronological split separates:
      1. dev_train_idx:  base model training (first ~60%)
      2. dev_cal_idx:    post-hoc calibrator fitting (next ~20%)
      3. dev_select_idx: unseen calibration comparison, champion & threshold selection (final ~20%)
    """

    dev_spring: pd.DataFrame
    test_final: pd.DataFrame
    dev_train_idx: np.ndarray
    dev_cal_idx: np.ndarray
    dev_select_idx: np.ndarray
    dev_cal_boundary_ts: pd.Timestamp
    dev_select_boundary_ts: pd.Timestamp
    test_final_event_ids: frozenset[str]
    temporal_cv_folds: tuple[FoldSplit, ...]
    grouped_cv_folds: tuple[FoldSplit, ...]


def assert_no_holdout_leakage(df: pd.DataFrame, holdout_event_ids: frozenset[str], context: str) -> None:
    """Raise LockedHoldoutError if any TEST_FINAL event_id appears in a development dataframe."""
    if EVENT_ID_COLUMN not in df.columns:
        return
    overlap = set(df[EVENT_ID_COLUMN]).intersection(holdout_event_ids)
    if overlap:
        raise LockedHoldoutError(
            f"Firewall breach in {context}: {len(overlap)} TEST_FINAL rows entered development!"
        )


def expanding_window_temporal_splits(dev_df: pd.DataFrame, n_splits: int = 3) -> list[FoldSplit]:
    """Chronological expanding-window splits strictly inside DEV_SPRING.

    Ensures strict timestamp separation max(train_ts) < min(val_ts).
    """
    n = len(dev_df)
    ts = dev_df[TIMESTAMP_COLUMN].to_numpy()
    block_edges = np.linspace(0, n, n_splits + 2, dtype=int)
    folds: list[FoldSplit] = []
    for k in range(n_splits):
        raw_cut = int(block_edges[k + 1])
        val_end = int(block_edges[k + 2])
        cut_ts = ts[raw_cut]
        train_idx = np.where(ts[:val_end] < cut_ts)[0]
        val_idx = np.where((ts >= cut_ts) & (np.arange(n) < val_end))[0]
        if len(train_idx) == 0 or len(val_idx) == 0:
            raise ValueError(f"Empty temporal CV fold {k + 1}.")
        folds.append(FoldSplit(name=f"temporal_fold_{k + 1}", train_idx=train_idx, val_idx=val_idx))
    return folds


def grouped_learner_kfold(
    dev_df: pd.DataFrame,
    n_splits: int = 5,
    seed: int = RANDOM_SEED,
) -> list[FoldSplit]:
    """Deterministic GroupKFold on learner_id strictly inside DEV_SPRING."""
    learners = np.array(sorted(dev_df[LEARNER_ID_COLUMN].unique()))
    rng = np.random.default_rng(seed)
    shuffled = learners.copy()
    rng.shuffle(shuffled)
    learner_folds = np.array_split(shuffled, n_splits)

    learner_series = dev_df[LEARNER_ID_COLUMN].to_numpy()
    folds: list[FoldSplit] = []
    for k, val_learners in enumerate(learner_folds):
        val_set = set(val_learners.tolist())
        val_mask = np.isin(learner_series, list(val_set))
        val_idx = np.where(val_mask)[0]
        train_idx = np.where(~val_mask)[0]
        folds.append(FoldSplit(name=f"group_fold_{k + 1}", train_idx=train_idx, val_idx=val_idx))
    return folds


def create_partitions(
    cleaned_events: pd.DataFrame,
    dev_train_fraction: float = 0.60,
    dev_cal_fraction: float = 0.20,
) -> DatasetPartitions:
    """Partition cleaned events into 3-way DEV_SPRING and locked TEST_FINAL with strict assertions."""
    df = cleaned_events.sort_values([TIMESTAMP_COLUMN, EVENT_ID_COLUMN], kind="mergesort").reset_index(drop=True)

    dev_spring = df.loc[df[COHORT_COLUMN] == DEV_COHORT_NAME].reset_index(drop=True)
    test_final = df.loc[df[COHORT_COLUMN] == FINAL_HOLDOUT_COHORT_NAME].reset_index(drop=True)

    if len(dev_spring) == 0 or len(test_final) == 0:
        raise ValueError("Both spring_pilot and autumn_rollout cohorts must be non-empty.")

    # Verify strict temporal and learner separation between DEV_SPRING and TEST_FINAL
    max_dev_ts = dev_spring[TIMESTAMP_COLUMN].max()
    min_test_ts = test_final[TIMESTAMP_COLUMN].min()
    if not (max_dev_ts < min_test_ts):
        raise ValueError(f"Temporal overlap between DEV_SPRING ({max_dev_ts}) and TEST_FINAL ({min_test_ts}).")

    learner_overlap = set(dev_spring[LEARNER_ID_COLUMN]).intersection(set(test_final[LEARNER_ID_COLUMN]))
    if learner_overlap:
        raise ValueError(f"Learner overlap between DEV_SPRING and TEST_FINAL: {sorted(learner_overlap)}")

    # 3-way chronological split strictly inside DEV_SPRING: DEV_TRAIN < DEV_CAL < DEV_SELECT
    n_dev = len(dev_spring)
    cal_pos = int(n_dev * dev_train_fraction)
    sel_pos = int(n_dev * (dev_train_fraction + dev_cal_fraction))
    cal_ts = pd.Timestamp(dev_spring.iloc[cal_pos][TIMESTAMP_COLUMN])
    sel_ts = pd.Timestamp(dev_spring.iloc[sel_pos][TIMESTAMP_COLUMN])

    dev_ts = dev_spring[TIMESTAMP_COLUMN]
    dev_train_idx = np.where(dev_ts < cal_ts)[0]
    dev_cal_idx = np.where((dev_ts >= cal_ts) & (dev_ts < sel_ts))[0]
    dev_select_idx = np.where(dev_ts >= sel_ts)[0]

    if len(dev_train_idx) == 0 or len(dev_cal_idx) == 0 or len(dev_select_idx) == 0:
        raise ValueError("3-way DEV_TRAIN / DEV_CAL / DEV_SELECT split produced an empty partition.")

    temporal_folds = tuple(expanding_window_temporal_splits(dev_spring, n_splits=3))
    grouped_folds = tuple(grouped_learner_kfold(dev_spring, n_splits=5, seed=RANDOM_SEED))

    return DatasetPartitions(
        dev_spring=dev_spring,
        test_final=test_final,
        dev_train_idx=dev_train_idx,
        dev_cal_idx=dev_cal_idx,
        dev_select_idx=dev_select_idx,
        dev_cal_boundary_ts=cal_ts,
        dev_select_boundary_ts=sel_ts,
        test_final_event_ids=frozenset(test_final[EVENT_ID_COLUMN].astype(str).tolist()),
        temporal_cv_folds=temporal_folds,
        grouped_cv_folds=grouped_folds,
    )
