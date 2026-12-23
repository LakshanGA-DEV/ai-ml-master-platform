"""Covariate shift (P(X)) vs. suspected conditional/concept drift (P(Y|X)) diagnostics."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from adaptive_ml_lab.config import LEARNER_ID_COLUMN, PRE_SESSION_NUMERIC_FEATURES, RANDOM_SEED
from adaptive_ml_lab.evaluation import roc_auc_score
from adaptive_ml_lab.features import TabularPreprocessor, add_missing_history_indicators
from adaptive_ml_lab.modeling import L2LogisticRegression


def compute_psi(expected: np.ndarray, actual: np.ndarray, n_bins: int = 10) -> float:
    """Compute Population Stability Index (PSI) between expected (DEV) and actual (TEST) arrays."""
    exp = np.asarray(expected, dtype=float)
    act = np.asarray(actual, dtype=float)
    exp = exp[~np.isnan(exp)]
    act = act[~np.isnan(act)]
    if len(exp) == 0 or len(act) == 0:
        return float("nan")

    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(exp, quantiles))
    if len(edges) < 2:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf

    exp_counts, _ = np.histogram(exp, bins=edges)
    act_counts, _ = np.histogram(act, bins=edges)
    exp_pct = np.clip(exp_counts / max(1, np.sum(exp_counts)), 1e-4, 1.0)
    act_pct = np.clip(act_counts / max(1, np.sum(act_counts)), 1e-4, 1.0)
    return float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))


def run_covariate_shift_audit(
    dev_df: pd.DataFrame,
    test_df: pd.DataFrame,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Quantify multivariate P(X) covariate shift via a grouped-learner domain classifier + PSI.

    Uses strictly pre-session features (never target y).
    """
    feature_shifts: list[dict[str, Any]] = []
    for col in PRE_SESSION_NUMERIC_FEATURES:
        d_vals = dev_df[col].dropna().to_numpy(dtype=float)
        t_vals = test_df[col].dropna().to_numpy(dtype=float)
        d_mean, d_std = float(np.mean(d_vals)), float(np.std(d_vals))
        t_mean, t_std = float(np.mean(t_vals)), float(np.std(t_vals))
        pooled = float(np.sqrt(0.5 * (d_std**2 + t_std**2)))
        smd = (t_mean - d_mean) / pooled if pooled > 1e-8 else 0.0
        feature_shifts.append(
            {
                "feature": col,
                "dev_mean": d_mean,
                "test_mean": t_mean,
                "std_mean_diff": float(smd),
                "psi": compute_psi(d_vals, t_vals),
            }
        )

    # Domain classifier (y_domain = 0 for DEV_SPRING, 1 for TEST_FINAL) with GroupKFold on learner_id
    combined = pd.concat([dev_df.assign(_domain=0), test_df.assign(_domain=1)], ignore_index=True)
    y_dom = combined["_domain"].to_numpy(dtype=float)
    learners = np.array(sorted(combined[LEARNER_ID_COLUMN].unique()))
    rng = np.random.default_rng(seed)
    rng.shuffle(learners)
    learner_folds = np.array_split(learners, 5)
    learner_arr = combined[LEARNER_ID_COLUMN].to_numpy()

    oof_preds = np.zeros(len(combined), dtype=float)
    fold_aucs: list[float] = []
    for val_learners in learner_folds:
        val_mask = np.isin(learner_arr, val_learners)
        tr_mask = ~val_mask
        prep = TabularPreprocessor(scale_numeric=True)
        X_tr = prep.fit_transform(combined.loc[tr_mask], y_dom[tr_mask])
        X_va = prep.transform(combined.loc[val_mask])
        clf = L2LogisticRegression(l2_reg=5.0).fit(X_tr, y_dom[tr_mask])
        p_va = clf.predict_proba(X_va)
        oof_preds[val_mask] = p_va
        fold_aucs.append(roc_auc_score(y_dom[val_mask], p_va))

    return {
        "domain_classifier_oof_roc_auc": roc_auc_score(y_dom, oof_preds),
        "domain_classifier_fold_aucs": [float(a) for a in fold_aucs],
        "feature_shifts": feature_shifts,
        "interpretation": (
            "Domain classifier AUC near 0.50 indicates weak cross-cohort marginal P(X) separation; "
            "higher AUC indicates multivariate covariate shift in pre-session inputs."
        ),
    }


def _bootstrap_mean_ci(
    values: np.ndarray,
    n_bootstrap: int = 500,
    seed: int = RANDOM_SEED,
) -> tuple[float, float, float]:
    """Return (mean, 2.5% CI, 97.5% CI) via non-parametric bootstrap."""
    arr = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    n = len(arr)
    idx = rng.integers(0, n, size=(n_bootstrap, n))
    means = np.mean(arr[idx], axis=1)
    return float(np.mean(arr)), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def run_conditional_shift_audit(
    test_df: pd.DataFrame,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bootstrap: int = 500,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Audit signed calibration residuals E[y - p_hat(x)] across probability quintiles and strata.

    Explicitly caveats that non-zero residuals on TEST_FINAL can reflect P(Y|X) concept drift
    and/or unobserved learner-cohort heterogeneity across disjoint cohorts.
    """
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_prob, dtype=float)
    residuals = y - p
    overall_mean, overall_lo, overall_hi = _bootstrap_mean_ci(residuals, n_bootstrap=n_bootstrap, seed=seed)

    # Quintiles of predicted probability
    edges = np.quantile(p, np.linspace(0.0, 1.0, 6))
    edges[0] -= 1e-9
    edges[-1] += 1e-9
    quintile_rows: list[dict[str, Any]] = []
    for q in range(5):
        mask = (p > edges[q]) & (p <= edges[q + 1])
        if np.sum(mask) < 10:
            continue
        m_r, lo_r, hi_r = _bootstrap_mean_ci(residuals[mask], n_bootstrap=n_bootstrap, seed=seed + q + 1)
        quintile_rows.append(
            {
                "quintile": q + 1,
                "n": int(np.sum(mask)),
                "mean_pred": float(np.mean(p[mask])),
                "empirical_rate": float(np.mean(y[mask])),
                "mean_residual": m_r,
                "ci_low_95": lo_r,
                "ci_high_95": hi_r,
            }
        )

    # Multivariate strata: difficulty_bucket x is_first_topic_attempt
    work = add_missing_history_indicators(test_df).reset_index(drop=True)
    work["diff_bucket"] = np.where(work["topic_difficulty_1_to_5"] <= 2, "easy_1_2", "hard_3_5")
    strata_rows: list[dict[str, Any]] = []
    for (db, fa), grp in work.groupby(["diff_bucket", "is_first_topic_attempt"], sort=True):
        idx = grp.index.to_numpy()
        if len(idx) < 20:
            continue
        m_r, lo_r, hi_r = _bootstrap_mean_ci(residuals[idx], n_bootstrap=n_bootstrap, seed=seed + len(strata_rows) + 20)
        strata_rows.append(
            {
                "stratum": f"{db}_first={int(fa)}",
                "n": int(len(idx)),
                "mean_pred": float(np.mean(p[idx])),
                "empirical_rate": float(np.mean(y[idx])),
                "mean_residual": m_r,
                "ci_low_95": lo_r,
                "ci_high_95": hi_r,
            }
        )

    return {
        "overall_signed_residual": {
            "mean": overall_mean,
            "ci_low_95": overall_lo,
            "ci_high_95": overall_hi,
            "zero_outside_95_ci": bool(overall_hi < 0.0 or overall_lo > 0.0),
        },
        "predicted_prob_quintiles": quintile_rows,
        "multivariate_strata": strata_rows,
        "epistemic_caveat": (
            "A negative signed residual E[y - p_hat(x)] < 0 on TEST_FINAL is consistent with "
            "conditional shift (concept drift), but because autumn_rollout consists of 30 disjoint "
            "learners, observational logs alone cannot separate true P(Y|X) environment drift "
            "from unobserved cohort-level learner propensity differences."
        ),
    }
