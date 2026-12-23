"""Protocol 2.3.0. Final trajectories are generated only after candidate freeze."""

import hashlib
import json
import platform
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from adaptive_ml_lab.cli import train_and_freeze_models
from adaptive_ml_lab.config import TARGET_COLUMN
from adaptive_ml_lab.drift import run_covariate_shift_audit
from adaptive_ml_lab.evaluation import (
    compute_all_metrics,
    evaluate_slices,
    select_f1_threshold,
    roc_auc_score,
    pr_auc_score,
    brier_score,
    log_loss_score,
)
from adaptive_ml_lab.ingestion import compute_strictly_prior_features, load_all_data
from .store import ROOT, digest

SEED = 221103
BASE = "logistic_regression_platt"
PROTOCOL = "2.3.0"
GATE = {
    "brier_gain": 0.005,
    "lower_bound": 0,
    "max_rank_drop": 0.01,
    "max_cold_brier_increase": 0.01,
}


def simulate(ds):
    rng = np.random.default_rng(SEED)
    labs = ds.lab_topics_56.to_dict("records")
    events = []
    for learner in range(100):
        ability = rng.normal()
        passes = 0
        history = {}
        choices = rng.choice(len(labs), 8, replace=False)
        for t in range(24):
            topic = labs[rng.choice(choices)]
            tid = topic["topic_id"]
            difficulty = int(topic["base_difficulty_1_to_5"])
            count, success, last = history.get(tid, (0, 0, None))
            confidence = float(np.clip(3 + 0.65 * ability + rng.normal(0, 0.8), 1, 5))
            p = 1 / (
                1
                + np.exp(
                    -(
                        0.85 * ability
                        - 0.55 * (difficulty - 3)
                        + 0.25 * (confidence - 3)
                        + 0.15 * np.log1p(count)
                    )
                )
            )
            outcome = int(rng.random() < p)
            events.append(
                dict(
                    event_id=f"fresh-{learner}-{t}",
                    learner_id=f"fresh-{learner}",
                    event_timestamp=pd.Timestamp("2027-01-01")
                    + pd.Timedelta(days=t, minutes=learner),
                    topic_id=tid,
                    study_mode_planned=rng.choice(["quiz", "reading", "coding"]),
                    device=rng.choice(["laptop", "tablet"]),
                    attempt_number_on_topic_before_session=count + 1,
                    prior_accuracy_on_topic=success / count if count else np.nan,
                    prior_accuracy_all_topics=passes / t if t else np.nan,
                    days_since_last_topic_practice=t - last if count else np.nan,
                    confidence_before_session_1_to_5=confidence
                    if rng.random() > 0.1
                    else np.nan,
                    topic_difficulty_1_to_5=difficulty,
                    passed_current_attempt=outcome,
                )
            )
            history[tid] = (count + 1, success + outcome, t)
            passes += outcome
    return compute_strictly_prior_features(
        pd.DataFrame(events), ds.catalog_400, ds.prerequisite_edges
    )


def experiment():
    package = Path(__file__).resolve().parents[1]
    start = time.perf_counter()
    ds = load_all_data(ROOT / "data")
    fit = train_and_freeze_models(ds.cleaned_events, train_only_cv=True)
    sel = fit.partitions.dev_spring.iloc[fit.partitions.dev_select_idx]
    blend = "equal_lr_tree"

    def predictions(frame):
        preds = {k: m.predict_proba(frame) for k, m in fit.pipelines.items()}
        preds[blend] = (preds[BASE] + preds["gbdt_platt"]) / 2
        return preds

    development = predictions(sel)
    options = [k for k in development if k not in ("dummy", "heuristic_first_attempt")]
    winner = min(
        options, key=lambda k: np.mean((sel[TARGET_COLUMN] - development[k]) ** 2)
    )
    thresholds = {
        k: select_f1_threshold(sel[TARGET_COLUMN].to_numpy(), p)
        for k, p in development.items()
    }
    manifest = dict(
        protocol=PROTOCOL,
        seed=SEED,
        gate=GATE,
        candidate=winner,
        baseline=BASE,
        thresholds=thresholds,
        source_hash=digest(
            {
                str(p.relative_to(package)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(package.rglob("*.py"))
            }
        ),
        data_hashes={
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (ROOT / "data").glob("*.csv")
        },
        software={k: version(k) for k in ("numpy", "pandas", "scipy")},
        python=platform.python_version(),
        splits={
            name: digest(fit.partitions.dev_spring.iloc[idx].event_id.tolist())
            for name, idx in [
                ("train", fit.partitions.dev_train_idx),
                ("cal", fit.partitions.dev_cal_idx),
                ("select", fit.partitions.dev_select_idx),
            ]
        },
    )
    training = time.perf_counter() - start
    final = simulate(ds)
    y = final[TARGET_COLUMN].to_numpy()
    start = time.perf_counter()
    preds = predictions(final)
    inference = time.perf_counter() - start
    metrics = {k: compute_all_metrics(y, p, thresholds[k]) for k, p in preds.items()}
    slices = {
        k: evaluate_slices(final, y, preds[k], thresholds[k]) for k in {BASE, winner}
    }
    gain = (y - preds[BASE]) ** 2 - (y - preds[winner]) ** 2
    grouped = (
        pd.DataFrame({"learner": final.learner_id, "gain": gain})
        .groupby("learner")
        .gain.mean()
        .to_numpy()
    )
    rng = np.random.default_rng(42)
    ci = np.quantile(
        rng.choice(grouped, (2000, len(grouped)), replace=True).mean(axis=1),
        [0.025, 0.975],
    ).tolist()
    cold = final.attempt_number_on_topic_before_session == 1
    passed = (
        gain.mean() >= GATE["brier_gain"]
        and ci[0] > 0
        and all(
            metrics[winner][k] >= metrics[BASE][k] - 0.01 for k in ("roc_auc", "pr_auc")
        )
        and gain[cold].mean() >= -0.01
    )
    # Report absolute uncertainty even when selection retains the baseline.
    groups = list(final.groupby("learner_id", sort=True).indices.values())
    estimators = {
        "roc_auc": roc_auc_score,
        "pr_auc": pr_auc_score,
        "brier_score": brier_score,
        "log_loss": log_loss_score,
    }
    bootstrap = {name: [] for name in estimators}
    for _ in range(400):
        idx = np.concatenate(
            [groups[i] for i in rng.integers(0, len(groups), len(groups))]
        )
        for name, fn in estimators.items():
            bootstrap[name].append(fn(y[idx], preds[winner][idx]))
    intervals = {
        k: np.quantile(v, [0.025, 0.975]).tolist() for k, v in bootstrap.items()
    }
    for column in ("track", "prior_accuracy_all_topics"):
        categories = (
            final[column]
            if column == "track"
            else final[column].isna().map({True: "missing", False: "present"})
        )
        slices[winner][column] = []
        for val, idx in categories.groupby(categories).groups.items():
            sub = compute_all_metrics(y[idx], preds[winner][idx], thresholds[winner])
            slices[winner][column].append(
                dict(
                    slice_value=str(val),
                    **{
                        k: sub[k]
                        for k in (
                            "n",
                            "base_rate",
                            "roc_auc",
                            "pr_auc",
                            "brier_score",
                            "log_loss",
                            "ece",
                        )
                    },
                )
            )
    start = time.perf_counter()
    for _ in range(15):
        fit.pipelines[BASE].predict_proba(final.iloc[:1])
    single_ms = (time.perf_counter() - start) * 1000 / 15
    result = dict(
        champion_metric_ci95=intervals,
        baseline_single_row_ms=single_ms,
        manifest=manifest,
        development_brier={
            k: float(np.mean((sel[TARGET_COLUMN] - p) ** 2))
            for k, p in development.items()
        },
        cv=fit.cv_summary,
        metrics=metrics,
        slices=slices,
        paired_brier_gain=float(gain.mean()),
        ci95=ci,
        promote=bool(passed),
        training_seconds=training,
        all_models_batch_seconds=inference,
        drift=run_covariate_shift_audit(fit.partitions.dev_spring, final, seed=42),
        origin="Independent synthetic simulator; 100 learners × 24 sessions. Repeat runs reproduce this same benchmark.",
    )
    # Strict JSON for local browsers and portable exports.
    return json.loads(
        json.dumps(result, default=lambda x: x.item()), parse_constant=lambda _: None
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--recipe", choices=("benchmark", "development"), default="benchmark"
    )
    parser.add_argument("--regularization", type=float, default=2)
    args = parser.parse_args()
    if args.recipe == "development":
        from .development import development

        result = development(args.regularization)
    else:
        result = experiment()
    print(json.dumps(result, allow_nan=False))
