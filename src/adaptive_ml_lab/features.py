"""Fit-on-train-only feature engineering with out-of-fold Empirical-Bayes imputation (zero self-leakage)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import numpy as np
import pandas as pd

from adaptive_ml_lab.config import (
    FORBIDDEN_LEAKY_COLUMNS,
    HISTORY_FEATURE_SCALES,
    LEARNER_ID_COLUMN,
    MISSING_HISTORY_INDICATOR_FEATURES,
    PRE_SESSION_CATEGORICAL_FEATURES,
    PRE_SESSION_NUMERIC_FEATURES,
    RANDOM_SEED,
    TOPIC_ID_COLUMN,
)


def assert_no_forbidden_columns(columns: Iterable[str], context: str = "feature matrix") -> None:
    """Reject any post-session, future, identifier, or cohort-confounded columns."""
    bad = sorted(set(columns).intersection(FORBIDDEN_LEAKY_COLUMNS))
    if bad:
        raise ValueError(f"Leakage contract violated in {context}: forbidden columns {bad}")


def add_missing_history_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Create explicit pre-session indicators separating structural cold-start from telemetry loss."""
    out = df.copy()
    attempt_num = out["attempt_number_on_topic_before_session"].to_numpy(dtype=float)
    is_first_topic = (attempt_num == 1).astype(float)

    if "learner_event_idx" in out.columns:
        is_first_learner = (out["learner_event_idx"].to_numpy(dtype=float) == 1).astype(float)
    else:
        is_first_learner = np.zeros(len(out), dtype=float)

    prior_topic_na = out["prior_accuracy_on_topic"].isna().to_numpy()
    prior_all_na = out["prior_accuracy_all_topics"].isna().to_numpy()
    conf_na = out["confidence_before_session_1_to_5"].isna().to_numpy()
    prereq_na = (
        out["prereq_avg_prior_accuracy"].isna().to_numpy()
        if "prereq_avg_prior_accuracy" in out.columns
        else np.ones(len(out), dtype=bool)
    )

    out["is_first_topic_attempt"] = is_first_topic
    out["is_first_learner_event"] = is_first_learner
    out["missing_prior_acc_topic_telemetry"] = ((attempt_num > 1) & prior_topic_na).astype(float)
    out["missing_prior_acc_all_telemetry"] = ((is_first_learner == 0) & prior_all_na).astype(float)
    out["missing_confidence_before_session"] = conf_na.astype(float)
    out["missing_prereq_prior_acc"] = prereq_na.astype(float)
    return out


def extract_pre_session_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Return ONLY strictly allowed pre-session columns plus missing-history indicators."""
    enriched = add_missing_history_indicators(df)
    allowed = (
        list(PRE_SESSION_NUMERIC_FEATURES)
        + list(MISSING_HISTORY_INDICATOR_FEATURES)
        + list(PRE_SESSION_CATEGORICAL_FEATURES)
    )
    missing = [c for c in allowed if c not in enriched.columns]
    if missing:
        raise ValueError(f"Missing required pre-session columns: {missing}")
    frame = enriched[allowed].copy()
    assert_no_forbidden_columns(frame.columns, context="extract_pre_session_frame")
    return frame


def _fit_eb_priors(
    topic_ids: np.ndarray,
    diffs: np.ndarray,
    first_mask: np.ndarray,
    y_arr: np.ndarray,
    smoothing_m: float,
) -> tuple[float, float, dict[int, float], dict[str, float]]:
    """Compute Empirical-Bayes topic priors and difficulty first-attempt rates on a given subset."""
    global_rate = float(np.mean(y_arr)) if len(y_arr) > 0 else 0.5
    first_rate = float(np.mean(y_arr[first_mask])) if np.any(first_mask) else global_rate

    diff_rates: dict[int, float] = {}
    for d in sorted(np.unique(diffs)):
        m = first_mask & (diffs == d)
        diff_rates[int(d)] = float(np.mean(y_arr[m])) if np.any(m) else first_rate

    topic_priors: dict[str, float] = {}
    for tid in sorted(np.unique(topic_ids)):
        t_mask = topic_ids == tid
        n_t = int(np.sum(t_mask))
        k_t = float(np.sum(y_arr[t_mask]))
        d_t = int(diffs[t_mask][0])
        prior_d = diff_rates.get(d_t, first_rate)
        topic_priors[str(tid)] = (k_t + smoothing_m * prior_d) / (n_t + smoothing_m)

    return global_rate, first_rate, diff_rates, topic_priors


@dataclass
class TabularPreprocessor:
    """Fit-on-train-only preprocessor with out-of-fold Empirical-Bayes imputation.

    - During fit_transform(X_train, y_train): missing prior-accuracy entries on training rows are
      imputed using strictly out-of-fold (grouped by learner_id when available, else K-fold)
      Empirical-Bayes priors so NO training row ever sees its own target label y_i.
    - During transform(X_unseen): missing entries are imputed using the full training-fold priors
      stored during fit().
    - Outcome-history aggregate columns use fixed, outcome-independent scaling constants.
      Fitting a scaler to OOF-encoded values otherwise reintroduces a training-row self-label
      dependency through other folds' encoded rows (a subtle indirect leakage channel).
    """

    smoothing_m: float = 10.0
    scale_numeric: bool = True
    oof_folds: int = 5
    seed: int = RANDOM_SEED
    global_base_rate_: float = 0.5
    first_attempt_base_rate_: float = 0.5
    difficulty_first_rates_: dict[int, float] = field(default_factory=dict)
    topic_eb_priors_: dict[str, float] = field(default_factory=dict)
    numeric_medians_: dict[str, float] = field(default_factory=dict)
    scaler_mean_: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    scaler_std_: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    ohe_categories_: dict[str, list[str]] = field(default_factory=dict)
    feature_names_: list[str] = field(default_factory=list)
    is_fitted_: bool = False

    def _compute_oof_fold_ids(self, X_df: pd.DataFrame) -> np.ndarray:
        """Assign deterministic OOF fold IDs (grouped by learner_id when present)."""
        n = len(X_df)
        k = min(self.oof_folds, max(2, n))
        if LEARNER_ID_COLUMN in X_df.columns and X_df[LEARNER_ID_COLUMN].nunique() >= k:
            learners = np.array(sorted(X_df[LEARNER_ID_COLUMN].astype(str).unique()))
            rng = np.random.default_rng(self.seed)
            shuffled = learners.copy()
            rng.shuffle(shuffled)
            groups = np.array_split(shuffled, k)
            l_to_fold: dict[str, int] = {}
            for f_idx, grp in enumerate(groups):
                for lid in grp:
                    l_to_fold[str(lid)] = f_idx
            return np.array([l_to_fold[str(v)] for v in X_df[LEARNER_ID_COLUMN].astype(str)], dtype=int)
        # Fallback deterministic K-fold by positional index
        rng = np.random.default_rng(self.seed)
        perm = rng.permutation(n)
        fold_ids = np.zeros(n, dtype=int)
        for idx_pos, row_i in enumerate(perm):
            fold_ids[row_i] = idx_pos % k
        return fold_ids

    def _build_oof_imputed_numeric(self, X_df: pd.DataFrame, frame: pd.DataFrame, y_arr: np.ndarray) -> np.ndarray:
        """Build training-row numeric matrix using strictly out-of-fold Empirical-Bayes priors."""
        n = len(frame)
        out = np.zeros((n, len(PRE_SESSION_NUMERIC_FEATURES)), dtype=float)
        topic_ids = frame[TOPIC_ID_COLUMN].astype(str).to_numpy()
        diffs = frame["topic_difficulty_1_to_5"].to_numpy(dtype=int)
        first_mask = frame["is_first_topic_attempt"].to_numpy() == 1.0
        fold_ids = self._compute_oof_fold_ids(X_df)

        # Precompute out-of-fold priors per fold
        fold_priors: dict[int, tuple[float, dict[int, float], dict[str, float]]] = {}
        for f in np.unique(fold_ids):
            tr_m = fold_ids != f
            _, f_first, f_diff, f_topic = _fit_eb_priors(
                topic_ids[tr_m], diffs[tr_m], first_mask[tr_m], y_arr[tr_m], self.smoothing_m
            )
            fold_priors[int(f)] = (f_first, f_diff, f_topic)

        for j, col in enumerate(PRE_SESSION_NUMERIC_FEATURES):
            vals = frame[col].to_numpy(dtype=float).copy()
            na_mask = np.isnan(vals)
            if np.any(na_mask):
                if col == "prior_accuracy_on_topic":
                    for i in np.where(na_mask)[0]:
                        f_first, f_diff, f_topic = fold_priors[int(fold_ids[i])]
                        tid = topic_ids[i]
                        vals[i] = f_topic.get(tid, f_diff.get(int(diffs[i]), f_first))
                elif col == "prior_accuracy_all_topics":
                    for i in np.where(na_mask)[0]:
                        f_first, _, _ = fold_priors[int(fold_ids[i])]
                        vals[i] = f_first
                else:
                    vals[na_mask] = self.numeric_medians_.get(col, 0.0)
            out[:, j] = vals
        return out

    def _build_transform_imputed_numeric(self, frame: pd.DataFrame) -> np.ndarray:
        """Impute unseen validation/test rows using full training-fold priors."""
        n = len(frame)
        out = np.zeros((n, len(PRE_SESSION_NUMERIC_FEATURES)), dtype=float)
        topic_ids = frame[TOPIC_ID_COLUMN].astype(str).to_numpy()
        diffs = frame["topic_difficulty_1_to_5"].to_numpy(dtype=int)

        for j, col in enumerate(PRE_SESSION_NUMERIC_FEATURES):
            vals = frame[col].to_numpy(dtype=float).copy()
            na_mask = np.isnan(vals)
            if np.any(na_mask):
                if col == "prior_accuracy_on_topic":
                    for i in np.where(na_mask)[0]:
                        tid = topic_ids[i]
                        if tid in self.topic_eb_priors_:
                            vals[i] = self.topic_eb_priors_[tid]
                        else:
                            vals[i] = self.difficulty_first_rates_.get(int(diffs[i]), self.first_attempt_base_rate_)
                elif col == "prior_accuracy_all_topics":
                    vals[na_mask] = self.first_attempt_base_rate_
                else:
                    vals[na_mask] = self.numeric_medians_.get(col, 0.0)
            out[:, j] = vals
        return out

    def _assemble_matrix(self, frame: pd.DataFrame, num_mat: np.ndarray) -> np.ndarray:
        if self.scale_numeric:
            num_mat = (num_mat - self.scaler_mean_) / self.scaler_std_
        ind_mat = frame[list(MISSING_HISTORY_INDICATOR_FEATURES)].to_numpy(dtype=float)

        ohe_blocks: list[np.ndarray] = []
        n = len(frame)
        for col in PRE_SESSION_CATEGORICAL_FEATURES:
            cats = self.ohe_categories_[col]
            cat_to_idx = {c: idx for idx, c in enumerate(cats)}
            block = np.zeros((n, len(cats)), dtype=float)
            col_vals = frame[col].astype(str).to_numpy()
            for i, val in enumerate(col_vals):
                idx = cat_to_idx.get(val)
                if idx is not None:
                    block[i, idx] = 1.0
            ohe_blocks.append(block)
        return np.hstack([num_mat, ind_mat] + ohe_blocks)

    def fit(self, X_df: pd.DataFrame, y: np.ndarray) -> "TabularPreprocessor":
        """Fit full training-fold priors, medians, scaler, and OHE strictly on training data."""
        frame = extract_pre_session_frame(X_df)
        y_arr = np.asarray(y, dtype=float)
        if len(frame) != len(y_arr):
            raise ValueError("X_df and y length mismatch.")

        topic_ids = frame[TOPIC_ID_COLUMN].astype(str).to_numpy()
        diffs = frame["topic_difficulty_1_to_5"].to_numpy(dtype=int)
        first_mask = frame["is_first_topic_attempt"].to_numpy() == 1.0

        (
            self.global_base_rate_,
            self.first_attempt_base_rate_,
            self.difficulty_first_rates_,
            self.topic_eb_priors_,
        ) = _fit_eb_priors(topic_ids, diffs, first_mask, y_arr, self.smoothing_m)

        self.numeric_medians_ = {}
        for col in ("days_since_last_topic_practice", "confidence_before_session_1_to_5", "prereq_avg_prior_accuracy"):
            vals = frame[col].dropna().to_numpy(dtype=float)
            self.numeric_medians_[col] = float(np.median(vals)) if len(vals) > 0 else 0.0

        # Data-dependent scaling of *target-derived* historical accuracy features is unsafe:
        # changing y_i influences other rows' OOF priors, shifting their fitted mean/std,
        # which then changes the transformed representation of row i itself.
        # Use explicit, fixed, label-independent scaling for all accuracy aggregates.
        # Remaining pre-session numeric features are not target derived and can use
        # ordinary train-only scaling. This preserves 5-fold OOF prior fitting.
        oof_num = self._build_oof_imputed_numeric(X_df, frame, y_arr)
        self.scaler_mean_ = np.mean(oof_num, axis=0)
        raw_std = np.std(oof_num, axis=0)
        self.scaler_std_ = np.where(raw_std < 1e-8, 1.0, raw_std)
        for j, col in enumerate(PRE_SESSION_NUMERIC_FEATURES):
            if col in (
                "prior_accuracy_on_topic",
                "prior_accuracy_all_topics",
                "prereq_avg_prior_accuracy",
            ):
                self.scaler_mean_[j] = 0.5
                self.scaler_std_[j] = 0.25
            elif col in HISTORY_FEATURE_SCALES:
                self.scaler_mean_[j] = 0.0
                self.scaler_std_[j] = HISTORY_FEATURE_SCALES[col]

        self.ohe_categories_ = {}
        for col in PRE_SESSION_CATEGORICAL_FEATURES:
            self.ohe_categories_[col] = sorted(frame[col].astype(str).unique().tolist())

        names: list[str] = list(PRE_SESSION_NUMERIC_FEATURES) + list(MISSING_HISTORY_INDICATOR_FEATURES)
        for col in PRE_SESSION_CATEGORICAL_FEATURES:
            for cat in self.ohe_categories_[col]:
                names.append(f"{col}__{cat}")
        self.feature_names_ = names
        self.is_fitted_ = True
        return self

    def transform(self, X_df: pd.DataFrame) -> np.ndarray:
        """Transform unseen validation/test rows using parameters frozen during fit()."""
        if not self.is_fitted_:
            raise RuntimeError("TabularPreprocessor must be fit before calling transform().")
        frame = extract_pre_session_frame(X_df)
        num_mat = self._build_transform_imputed_numeric(frame)
        return self._assemble_matrix(frame, num_mat)

    def fit_transform(self, X_df: pd.DataFrame, y: np.ndarray) -> np.ndarray:
        """Fit on training data and return OOF-imputed, self-label-independent training rows."""
        self.fit(X_df, y)
        frame = extract_pre_session_frame(X_df)
        y_arr = np.asarray(y, dtype=float)
        oof_num = self._build_oof_imputed_numeric(X_df, frame, y_arr)
        return self._assemble_matrix(frame, oof_num)

    def parameter_snapshot(self) -> dict[str, object]:
        """Return a serializable snapshot of all fitted parameters (for invariance tests)."""
        return {
            "global_base_rate": self.global_base_rate_,
            "first_attempt_base_rate": self.first_attempt_base_rate_,
            "difficulty_first_rates": dict(self.difficulty_first_rates_),
            "topic_eb_priors": dict(self.topic_eb_priors_),
            "numeric_medians": dict(self.numeric_medians_),
            "scaler_mean": self.scaler_mean_.tolist(),
            "scaler_std": self.scaler_std_.tolist(),
            "ohe_categories": {k: list(v) for k, v in self.ohe_categories_.items()},
        }
