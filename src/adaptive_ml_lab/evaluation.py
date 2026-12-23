"""Exact classification/calibration metrics, sliced evaluation, and leaky-vs-clean proof."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from adaptive_ml_lab.config import RANDOM_SEED, TARGET_COLUMN
from adaptive_ml_lab.features import add_missing_history_indicators
from adaptive_ml_lab.modeling import EPS, L2LogisticRegression


def roc_auc_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Exact ROC-AUC via the Mann-Whitney U rank statistic (properly averages ties)."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(y_prob, dtype=float)
    pos = y == 1
    n_pos = int(np.sum(pos))
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(p)
    sum_pos_ranks = float(np.sum(ranks[pos]))
    return float((sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def pr_auc_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Exact Average Precision (step-wise PR-AUC) aggregated across unique descending thresholds."""
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(y_prob, dtype=float)
    n_pos = int(np.sum(y == 1))
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-p, kind="mergesort")
    p_s = p[order]
    y_s = y[order]

    # Identify end indices of each distinct threshold block (tie-safe)
    distinct_idx = np.where(np.diff(p_s) != 0)[0]
    threshold_ends = np.concatenate([distinct_idx, [len(p_s) - 1]])

    tps = np.cumsum(y_s)[threshold_ends]
    totals = threshold_ends + 1
    precisions = tps / totals
    recalls = tps / n_pos
    prev_recalls = np.concatenate([[0.0], recalls[:-1]])
    return float(np.sum((recalls - prev_recalls) * precisions))


def brier_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Mean squared probability error (strictly proper scoring rule)."""
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_prob, dtype=float)
    return float(np.mean((p - y) ** 2))


def log_loss_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Binary cross-entropy loss."""
    y = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(y_prob, dtype=float), EPS, 1.0 - EPS)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def expected_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> tuple[float, list[dict[str, float]]]:
    """Compute Expected Calibration Error (ECE) and per-bin reliability statistics."""
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_prob, dtype=float)
    n = len(y)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins_info: list[dict[str, float]] = []
    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        mask = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            conf = float(np.mean(p[mask]))
            acc = float(np.mean(y[mask]))
            gap = abs(acc - conf)
            ece += (cnt / n) * gap
            bins_info.append(
                {
                    "bin_low": lo,
                    "bin_high": hi,
                    "count": float(cnt),
                    "mean_pred": conf,
                    "empirical_rate": acc,
                    "signed_residual": acc - conf,
                }
            )
    return float(ece), bins_info


def confusion_matrix_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.50,
) -> dict[str, float]:
    """Compute TP, FP, TN, FN, accuracy, precision, recall, and F1 at an explicit threshold."""
    y = np.asarray(y_true, dtype=int)
    pred = (np.asarray(y_prob, dtype=float) >= threshold).astype(int)
    tp = int(np.sum((y == 1) & (pred == 1)))
    fp = int(np.sum((y == 0) & (pred == 1)))
    tn = int(np.sum((y == 0) & (pred == 0)))
    fn = int(np.sum((y == 1) & (pred == 0)))
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    acc = (tp + tn) / len(y) if len(y) > 0 else 0.0
    return {
        "threshold": float(threshold),
        "tp": float(tp),
        "fp": float(fp),
        "tn": float(tn),
        "fn": float(fn),
        "accuracy": float(acc),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


def select_f1_threshold(y_val: np.ndarray, p_val: np.ndarray) -> float:
    """Select F1-maximizing threshold strictly on held-out development validation data."""
    best_th = 0.50
    best_f1 = -1.0
    for th in np.linspace(0.25, 0.75, 51):
        m = confusion_matrix_metrics(y_val, p_val, threshold=float(th))
        if m["f1"] > best_f1:
            best_f1 = m["f1"]
            best_th = float(th)
    return round(best_th, 4)


def compute_all_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.50,
) -> dict[str, Any]:
    """Return full discrimination, classification, and calibration metric dictionary."""
    ece, bins_info = expected_calibration_error(y_true, y_prob, n_bins=10)
    cm_05 = confusion_matrix_metrics(y_true, y_prob, threshold=0.50)
    cm_th = confusion_matrix_metrics(y_true, y_prob, threshold=threshold)
    return {
        "n": int(len(y_true)),
        "base_rate": float(np.mean(y_true)),
        "mean_pred_prob": float(np.mean(y_prob)),
        "roc_auc": roc_auc_score(y_true, y_prob),
        "pr_auc": pr_auc_score(y_true, y_prob),
        "log_loss": log_loss_score(y_true, y_prob),
        "brier_score": brier_score(y_true, y_prob),
        "ece": ece,
        "at_050": cm_05,
        "at_tuned_threshold": cm_th,
        "reliability_bins": bins_info,
    }


def evaluate_slices(
    df: pd.DataFrame,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.50,
) -> dict[str, list[dict[str, Any]]]:
    """Slice performance by difficulty, device, month, and cold-start indicators."""
    work = add_missing_history_indicators(df).reset_index(drop=True)
    work["month"] = pd.to_datetime(work["event_timestamp"]).dt.to_period("M").astype(str)
    y = np.asarray(y_true, dtype=int)
    p = np.asarray(y_prob, dtype=float)

    slice_cols = [
        "month",
        "topic_difficulty_1_to_5",
        "device",
        "is_first_topic_attempt",
        "is_first_learner_event",
    ]
    results: dict[str, list[dict[str, Any]]] = {}
    for col in slice_cols:
        rows: list[dict[str, Any]] = []
        for val, grp in work.groupby(col, sort=True):
            idx = grp.index.to_numpy()
            if len(idx) < 5:
                continue
            ece_s, _ = expected_calibration_error(y[idx], p[idx], n_bins=5)
            cm_s = confusion_matrix_metrics(y[idx], p[idx], threshold=threshold)
            rows.append(
                {
                    "slice_value": str(val),
                    "n": int(len(idx)),
                    "base_rate": float(np.mean(y[idx])),
                    "mean_pred": float(np.mean(p[idx])),
                    "mean_residual": float(np.mean(y[idx] - p[idx])),
                    "roc_auc": roc_auc_score(y[idx], p[idx]),
                    "brier_score": brier_score(y[idx], p[idx]),
                    "ece": ece_s,
                    "f1": cm_s["f1"],
                }
            )
        results[col] = rows
    return results


def run_leaky_vs_clean_demonstration(
    raw_events: pd.DataFrame,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Controlled proof of how post-session/future features + duplicates + random split inflate metrics."""
    df = raw_events.copy()
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(df))
    split = int(len(df) * 0.80)
    tr_idx, te_idx = perm[:split], perm[split:]

    leaky_cols = [
        "post_session_quiz_score",
        "next_attempt_passed_future",
        "minutes_spent_in_session",
        "topic_difficulty_1_to_5",
    ]
    X_all = df[leaky_cols].fillna(0.0).to_numpy(dtype=float)
    y_all = df[TARGET_COLUMN].to_numpy(dtype=float)

    # Deliberately leaky global scaling (anti-pattern)
    mu = np.mean(X_all, axis=0)
    sd = np.where(np.std(X_all, axis=0) < 1e-8, 1.0, np.std(X_all, axis=0))
    X_scaled = (X_all - mu) / sd

    model = L2LogisticRegression(l2_reg=1.0).fit(X_scaled[tr_idx], y_all[tr_idx])
    p_te = model.predict_proba(X_scaled[te_idx])
    metrics = compute_all_metrics(y_all[te_idx], p_te, threshold=0.50)

    dup_overlap = len(set(df.iloc[tr_idx]["event_id"]).intersection(set(df.iloc[te_idx]["event_id"])))
    return {
        "description": (
            "Deliberately leaky pipeline: retains 74 duplicate rows, uses random 80/20 split, "
            "global scaling, and includes post_session_quiz_score, next_attempt_passed_future, "
            "and minutes_spent_in_session."
        ),
        "duplicate_event_ids_in_both_train_and_test": int(dup_overlap),
        "metrics": {
            "roc_auc": metrics["roc_auc"],
            "pr_auc": metrics["pr_auc"],
            "brier_score": metrics["brier_score"],
            "accuracy_050": metrics["at_050"]["accuracy"],
            "f1_050": metrics["at_050"]["f1"],
        },
    }
