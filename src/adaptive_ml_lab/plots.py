"""Reproducible offline Matplotlib plots for evaluation, calibration, drift, and ZPD analysis."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from adaptive_ml_lab.recommender import zpd_challenge_score


def _roc_curve_points(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Tie-safe ROC curve evaluated at unique descending probability thresholds."""
    order = np.argsort(-y_prob, kind="mergesort")
    p_s = y_prob[order]
    y_s = y_true[order]
    distinct_idx = np.where(np.diff(p_s) != 0)[0]
    ends = np.concatenate([distinct_idx, [len(p_s) - 1]])
    tps = np.cumsum(y_s)[ends]
    fps = (ends + 1) - tps
    tpr = np.concatenate([[0.0], tps / max(1, np.sum(y_s))])
    fpr = np.concatenate([[0.0], fps / max(1, np.sum(1 - y_s))])
    return fpr, tpr


def _pr_curve_points(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Tie-safe Precision-Recall curve evaluated at unique descending probability thresholds."""
    order = np.argsort(-y_prob, kind="mergesort")
    p_s = y_prob[order]
    y_s = y_true[order]
    distinct_idx = np.where(np.diff(p_s) != 0)[0]
    ends = np.concatenate([distinct_idx, [len(p_s) - 1]])
    tps = np.cumsum(y_s)[ends]
    prec = tps / (ends + 1)
    rec = tps / max(1, np.sum(y_s))
    return np.concatenate([[0.0], rec]), np.concatenate([[prec[0]], prec])


def plot_roc_pr_curves(
    y_test: np.ndarray,
    model_probs: dict[str, np.ndarray],
    output_path: Path,
) -> Path:
    """Save side-by-side ROC and PR curves on TEST_FINAL."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), dpi=140)
    colors = ["#7f8c8d", "#2980b9", "#16a085", "#d35400", "#8e44ad"]

    for (name, probs), color in zip(model_probs.items(), colors):
        fpr, tpr = _roc_curve_points(y_test, probs)
        rec, prec = _pr_curve_points(y_test, probs)
        axes[0].plot(fpr, tpr, label=name, lw=2.0, color=color)
        axes[1].plot(rec, prec, label=name, lw=2.0, color=color)

    axes[0].plot([0, 1], [0, 1], "--", color="#bdc3c7", lw=1.2)
    axes[0].set_title("ROC Curve — TEST_FINAL (autumn_rollout)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(fontsize=8.5, loc="lower right")
    axes[0].grid(alpha=0.25)

    base = float(np.mean(y_test))
    axes[1].axhline(base, linestyle="--", color="#bdc3c7", lw=1.2, label=f"Base rate ({base:.2f})")
    axes[1].set_title("Precision-Recall Curve — TEST_FINAL", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(fontsize=8.5, loc="upper right")
    axes[1].grid(alpha=0.25)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def plot_calibration_reliability(
    select_bins: list[dict[str, float]],
    test_bins: list[dict[str, float]],
    model_label: str,
    output_path: Path,
) -> Path:
    """Save reliability diagrams comparing unseen DEV_SELECT vs. TEST_FINAL calibration."""
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.5), dpi=140)
    for ax, bins, title, color in [
        (axes[0], select_bins, f"DEV_SELECT — Unseen Cal Eval ({model_label})", "#2980b9"),
        (axes[1], test_bins, f"TEST_FINAL ({model_label})", "#c0392b"),
    ]:
        xs = [b["mean_pred"] for b in bins]
        ys = [b["empirical_rate"] for b in bins]
        ax.plot([0, 1], [0, 1], "--", color="#7f8c8d", lw=1.2, label="Perfect calibration")
        ax.plot(xs, ys, "o-", color=color, lw=2.0, markersize=6, label="Observed bin rate")
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Mean Predicted Probability")
        ax.set_ylabel("Observed Pass Rate")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.legend(fontsize=8.5, loc="upper left")
        ax.grid(alpha=0.25)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def plot_drift_diagnostics(
    monthly_rows: list[dict[str, Any]],
    conditional_audit: dict[str, Any],
    output_path: Path,
) -> Path:
    """Plot chronological monthly covariate shift and conditional signed residuals with 95% CIs."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=140)

    ordered = sorted(monthly_rows, key=lambda r: (r["month"], 0 if r["cohort"] == "spring_pilot" else 1))
    labels = [f"{r['month']}\n({'spr' if r['cohort'] == 'spring_pilot' else 'aut'})" for r in ordered]
    diffs = [r["mean_difficulty"] for r in ordered]
    rates = [r["pass_rate"] for r in ordered]
    x = np.arange(len(labels))

    ax1 = axes[0]
    ax1.bar(x, diffs, color="#3498db", alpha=0.65, label="Mean Difficulty (1-5)")
    ax1.set_ylabel("Mean Topic Difficulty", color="#2980b9")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8)
    ax1.set_title("Chronological Monthly Covariate Shift & Pass Rate", fontsize=10.5, fontweight="bold")
    ax1.grid(axis="y", alpha=0.25)

    ax1_r = ax1.twinx()
    ax1_r.plot(x, rates, "o-", color="#c0392b", lw=2.2, label="Observed Pass Rate")
    ax1_r.set_ylabel("Observed Pass Rate", color="#c0392b")
    ax1_r.set_ylim(0.25, 0.80)

    ax2 = axes[1]
    q_rows = conditional_audit["predicted_prob_quintiles"]
    q_x = [f"Q{r['quintile']}\n(p={r['mean_pred']:.2f})" for r in q_rows]
    means = np.array([r["mean_residual"] for r in q_rows])
    lo = np.array([r["ci_low_95"] for r in q_rows])
    hi = np.array([r["ci_high_95"] for r in q_rows])
    yerr = np.vstack([means - lo, hi - means])

    ax2.axhline(0.0, linestyle="--", color="#7f8c8d", lw=1.2)
    ax2.errorbar(np.arange(len(q_x)), means, yerr=yerr, fmt="o-", color="#8e44ad", capsize=4, lw=2.0)
    ax2.set_xticks(np.arange(len(q_x)))
    ax2.set_xticklabels(q_x, fontsize=8.5)
    ax2.set_ylabel("Signed Residual E[y - p_hat]")
    ax2.set_title("TEST_FINAL Conditional Residuals (95% Bootstrap CI)", fontsize=10.5, fontweight="bold")
    ax2.grid(alpha=0.25)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def plot_zpd_and_dag(depth_dist: dict[int, int], output_path: Path) -> Path:
    """Plot ZPD challenge kernel vs. naive (1 - p) and DAG depth distribution."""
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.4), dpi=140)

    ps = np.linspace(0.0, 1.0, 200)
    zpd_vals = [zpd_challenge_score(float(p)) for p in ps]
    naive_vals = 1.0 - ps

    axes[0].plot(ps, zpd_vals, lw=2.4, color="#16a085", label="ZPD Kernel (p*=0.55, sigma=0.22)")
    axes[0].plot(ps, naive_vals, "--", lw=1.8, color="#e74c3c", label="Naive Weakness (1 - p_hat)")
    axes[0].axvline(0.55, linestyle=":", color="#7f8c8d")
    axes[0].set_title("Recommender Challenge Kernel vs. Naive (1 - p)", fontsize=10.5, fontweight="bold")
    axes[0].set_xlabel("Calibrated Predicted Pass Probability (p_hat)")
    axes[0].set_ylabel("Challenge Weight")
    axes[0].legend(fontsize=8.5)
    axes[0].grid(alpha=0.25)

    depths = sorted(depth_dist.keys())
    counts = [depth_dist[d] for d in depths]
    axes[1].bar([str(d) for d in depths], counts, color="#34495e", alpha=0.85)
    axes[1].set_title("56-Topic Seed DAG Depth Distribution", fontsize=10.5, fontweight="bold")
    axes[1].set_xlabel("Longest Prerequisite Chain Depth")
    axes[1].set_ylabel("Number of Lab Topics")
    axes[1].grid(axis="y", alpha=0.25)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)
    return output_path
