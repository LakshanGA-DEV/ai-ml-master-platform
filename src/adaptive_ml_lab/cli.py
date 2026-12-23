"""Command-line interface orchestrating audit, 3-way DEV_SPRING training/calibration, evaluation, and recommendations."""

from __future__ import annotations

import argparse
import json
import pickle
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from adaptive_ml_lab.audit import build_audit_summary, write_audit_reports
from adaptive_ml_lab.config import RANDOM_SEED, TARGET_COLUMN, default_repo_root
from adaptive_ml_lab.drift import run_conditional_shift_audit, run_covariate_shift_audit
from adaptive_ml_lab.evaluation import (
    compute_all_metrics,
    evaluate_slices,
    run_leaky_vs_clean_demonstration,
    select_f1_threshold,
)
from adaptive_ml_lab.graph import CurriculumDAG
from adaptive_ml_lab.ingestion import load_all_data
from adaptive_ml_lab.modeling import TabularModelPipeline
from adaptive_ml_lab.plots import (
    plot_calibration_reliability,
    plot_drift_diagnostics,
    plot_roc_pr_curves,
    plot_zpd_and_dag,
)
from adaptive_ml_lab.recommender import AdaptiveRecommender, run_demo_scenarios
from adaptive_ml_lab.splits import DatasetPartitions, assert_no_holdout_leakage, create_partitions


@dataclass(frozen=True)
class FrozenTrainingResult:
    """All development-only artifacts frozen strictly before TEST_FINAL is ever touched."""

    partitions: DatasetPartitions
    cv_summary: dict[str, Any]
    dev_select_metrics: dict[str, Any]
    pipelines: dict[str, TabularModelPipeline]
    champion_name: str
    champion_pipeline: TabularModelPipeline


def _cv_evaluate_model(
    dev_df: pd.DataFrame,
    folds: tuple[Any, ...],
    model_type: str,
    model_params: dict[str, Any],
) -> dict[str, float]:
    """Evaluate a model specification across CV folds strictly inside DEV_SPRING."""
    aucs, pr_aucs, briers, loglosses, eces = [], [], [], [], []
    y_all = dev_df[TARGET_COLUMN].to_numpy(dtype=float)
    for fold in folds:
        tr_df = dev_df.iloc[fold.train_idx]
        va_df = dev_df.iloc[fold.val_idx]
        pipe = TabularModelPipeline(
            name=model_type,
            model_type=model_type,  # type: ignore[arg-type]
            model_params=model_params,
            calibration="none",
        ).fit_base(tr_df, y_all[fold.train_idx])
        p_va = pipe.predict_proba(va_df)
        m = compute_all_metrics(y_all[fold.val_idx], p_va, threshold=0.50)
        aucs.append(m["roc_auc"])
        pr_aucs.append(m["pr_auc"])
        briers.append(m["brier_score"])
        loglosses.append(m["log_loss"])
        eces.append(m["ece"])
    return {
        "roc_auc_mean": float(np.mean(aucs)),
        "roc_auc_std": float(np.std(aucs)),
        "pr_auc_mean": float(np.mean(pr_aucs)),
        "brier_mean": float(np.mean(briers)),
        "log_loss_mean": float(np.mean(loglosses)),
        "ece_mean": float(np.mean(eces)),
    }


def train_and_freeze_models(cleaned_events: pd.DataFrame, *, train_only_cv: bool = False) -> FrozenTrainingResult:
    """Run ALL tuning, base fitting, calibration, and champion selection strictly inside DEV_SPRING.

    Protocol (zero leakage):
      1. Partition cleaned_events into DEV_SPRING and locked TEST_FINAL.
      2. Tune hyperparameters via temporal + grouped CV strictly inside DEV_SPRING (reusing CV stats).
      3. Fit base models strictly on DEV_TRAIN (first 60% of DEV_SPRING).
      4. Fit post-hoc calibrators (Platt, Isotonic) strictly on DEV_CAL (next 20% of DEV_SPRING).
      5. Evaluate uncalibrated + calibrated models, select champion, and tune F1 thresholds
         strictly on unseen DEV_SELECT (final 20% of DEV_SPRING).
    """
    partitions = create_partitions(cleaned_events)
    dev_df = partitions.dev_spring
    assert_no_holdout_leakage(dev_df, partitions.test_final_event_ids, context="DEV_SPRING development")

    y_dev = dev_df[TARGET_COLUMN].to_numpy(dtype=float)
    dev_train_df = dev_df.iloc[partitions.dev_train_idx]
    dev_cal_df = dev_df.iloc[partitions.dev_cal_idx]
    dev_select_df = dev_df.iloc[partitions.dev_select_idx]

    y_dev_train = y_dev[partitions.dev_train_idx]
    y_dev_cal = y_dev[partitions.dev_cal_idx]
    y_dev_select = y_dev[partitions.dev_select_idx]

    cv_frame = dev_df
    temporal_folds, grouped_folds = partitions.temporal_cv_folds, partitions.grouped_cv_folds
    if train_only_cv:
        from adaptive_ml_lab.splits import expanding_window_temporal_splits, grouped_learner_kfold
        cv_frame = dev_train_df.reset_index(drop=True)
        temporal_folds = expanding_window_temporal_splits(cv_frame)
        grouped_folds = grouped_learner_kfold(cv_frame)

    # 1. Hyperparameter tuning strictly inside DEV_SPRING (zero redundant CV refits)
    lr_candidates = [0.5, 2.0, 10.0, 25.0, 60.0, 120.0, 240.0]
    lr_tuning: list[dict[str, Any]] = []
    for reg in lr_candidates:
        t_cv = _cv_evaluate_model(cv_frame, temporal_folds, "logistic_regression", {"l2_reg": reg})
        g_cv = _cv_evaluate_model(cv_frame, grouped_folds, "logistic_regression", {"l2_reg": reg})
        lr_tuning.append({"l2_reg": reg, "temporal_cv": t_cv, "grouped_cv": g_cv})
    best_lr_entry = min(lr_tuning, key=lambda r: r["temporal_cv"]["brier_mean"] + r["grouped_cv"]["brier_mean"])
    best_lr_reg = best_lr_entry["l2_reg"]

    gbdt_candidates = [
        {"n_estimators": 45, "learning_rate": 0.06, "max_depth": 2, "min_samples_leaf": 30, "l2_reg": 10.0, "seed": RANDOM_SEED},
        {"n_estimators": 60, "learning_rate": 0.05, "max_depth": 3, "min_samples_leaf": 30, "l2_reg": 12.0, "seed": RANDOM_SEED},
    ]
    gbdt_tuning: list[dict[str, Any]] = []
    for params in gbdt_candidates:
        t_cv = _cv_evaluate_model(cv_frame, temporal_folds, "gbdt", params)
        g_cv = _cv_evaluate_model(cv_frame, grouped_folds, "gbdt", params)
        gbdt_tuning.append({"params": params, "temporal_cv": t_cv, "grouped_cv": g_cv})
    best_gbdt_entry = min(gbdt_tuning, key=lambda r: r["temporal_cv"]["brier_mean"] + r["grouped_cv"]["brier_mean"])
    best_gbdt_params = best_gbdt_entry["params"]

    cv_summary = {
        "dummy": {
            "temporal_cv": _cv_evaluate_model(cv_frame, temporal_folds, "dummy", {}),
            "grouped_cv": _cv_evaluate_model(cv_frame, grouped_folds, "dummy", {}),
        },
        "heuristic_first_attempt": {
            "temporal_cv": _cv_evaluate_model(cv_frame, temporal_folds, "heuristic_first_attempt", {}),
            "grouped_cv": _cv_evaluate_model(cv_frame, grouped_folds, "heuristic_first_attempt", {}),
        },
        "logistic_regression": {
            "selected_l2_reg": best_lr_reg,
            "temporal_cv": best_lr_entry["temporal_cv"],
            "grouped_cv": best_lr_entry["grouped_cv"],
        },
        "gbdt": {
            "selected_params": best_gbdt_params,
            "temporal_cv": best_gbdt_entry["temporal_cv"],
            "grouped_cv": best_gbdt_entry["grouped_cv"],
        },
    }

    # 2. Fit base models ONCE strictly on DEV_TRAIN, then clone for independent calibrators
    dummy_base = TabularModelPipeline("dummy", "dummy").fit_base(dev_train_df, y_dev_train)
    heur_base = TabularModelPipeline("heuristic_first_attempt", "heuristic_first_attempt").fit_base(
        dev_train_df, y_dev_train
    )
    lr_base = TabularModelPipeline(
        "logistic_regression_uncal", "logistic_regression", model_params={"l2_reg": best_lr_reg}, calibration="none"
    ).fit_base(dev_train_df, y_dev_train)
    gbdt_base = TabularModelPipeline(
        "gbdt_uncal", "gbdt", model_params=best_gbdt_params, calibration="none"
    ).fit_base(dev_train_df, y_dev_train)

    pipelines: dict[str, TabularModelPipeline] = {
        "dummy": dummy_base,
        "heuristic_first_attempt": heur_base,
        "logistic_regression_uncal": lr_base,
        "logistic_regression_platt": lr_base.clone_with_calibration("logistic_regression_platt", "platt"),
        "gbdt_uncal": gbdt_base,
        "gbdt_platt": gbdt_base.clone_with_calibration("gbdt_platt", "platt"),
        "gbdt_isotonic": gbdt_base.clone_with_calibration("gbdt_isotonic", "isotonic"),
    }

    # 3. Fit calibrators strictly on DEV_CAL, then evaluate & select champion/thresholds strictly on unseen DEV_SELECT
    dev_select_metrics: dict[str, Any] = {}
    for name, pipe in pipelines.items():
        pipe.fit_calibrator(dev_cal_df, y_dev_cal)
        p_sel = pipe.predict_proba(dev_select_df)
        pipe.decision_threshold_ = select_f1_threshold(y_dev_select, p_sel)
        dev_select_metrics[name] = compute_all_metrics(y_dev_select, p_sel, threshold=pipe.decision_threshold_)

    candidate_names = [
        "logistic_regression_uncal",
        "logistic_regression_platt",
        "gbdt_uncal",
        "gbdt_platt",
        "gbdt_isotonic",
    ]
    champion_name = min(candidate_names, key=lambda n: dev_select_metrics[n]["brier_score"])

    return FrozenTrainingResult(
        partitions=partitions,
        cv_summary=cv_summary,
        dev_select_metrics=dev_select_metrics,
        pipelines=pipelines,
        champion_name=champion_name,
        champion_pipeline=pipelines[champion_name],
    )


def write_model_report(summary: dict[str, Any], report_path: Path) -> Path:
    """Write docs/MODEL_REPORT.md from evaluation_summary.json so the two can never disagree."""
    p = summary["partitions"]
    cv = summary["dev_spring_cv"]
    te = summary["test_final_metrics"]
    champ = summary["selected_champion_from_dev"]
    leaky = summary["leaky_vs_clean_demo"]
    drift_auc = summary["covariate_shift_audit"]["domain_classifier_oof_roc_auc"]
    residual = summary["conditional_shift_audit"]["overall_signed_residual"]

    lines = [
        "# Model report",
        "",
        "Generated by `python -m adaptive_ml_lab run-all` from `outputs/reports/evaluation_summary.json`. Do not edit by hand.",
        "",
        "**Question:** at the start of a study session, how likely is the learner to pass it? All data is synthetic.",
        "",
        "## Data split",
        "",
        "| Part | Rows | Used for |",
        "| :--- | ---: | :--- |",
        f"| Spring, first 60% | {p['dev_train_rows']} | fitting |",
        f"| Spring, next 20% | {p['dev_cal_rows']} | calibration |",
        f"| Spring, last 20% | {p['dev_select_rows']} | choosing the model and threshold |",
        f"| Autumn, new learners | {p['test_final_rows']} | final score only |",
        "",
        "Autumn summary statistics were looked at while auditing the data, and the autumn score has been computed for "
        "more than one model version. It is a held-out set, not a blind one.",
        "",
        "## Cross-validation inside spring",
        "",
        "| Model | Temporal ROC-AUC | Temporal Brier | New-learner ROC-AUC | New-learner Brier |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for name in ("dummy", "heuristic_first_attempt", "logistic_regression", "gbdt"):
        t_cv, g_cv = cv[name]["temporal_cv"], cv[name]["grouped_cv"]
        lines.append(
            f"| `{name}` | {t_cv['roc_auc_mean']:.4f} | {t_cv['brier_mean']:.4f} | "
            f"{g_cv['roc_auc_mean']:.4f} | {g_cv['brier_mean']:.4f} |"
        )
    for title, metrics in (
        ("Model selection (last 20% of spring)", summary["dev_select_metrics"]),
        ("Final score (autumn, new learners)", te),
    ):
        lines += [
            "",
            f"## {title}",
            "",
            "| Model | ROC-AUC | PR-AUC | Brier | ECE | Accuracy at 0.5 |",
            "| :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for name, m in metrics.items():
            tag = " **(selected)**" if name == champ else ""
            lines.append(
                f"| `{name}`{tag} | {m['roc_auc']:.4f} | {m['pr_auc']:.4f} | {m['brier_score']:.4f} | "
                f"{m['ece']:.4f} | {m['at_050']['accuracy']:.4f} |"
            )
    lines += ["", "Selected model on autumn, split by attempt:", ""]
    for r in summary["test_final_slices"]["is_first_topic_attempt"]:
        label = "First attempts" if r["slice_value"] == "1.0" else "Repeat attempts"
        lines.append(
            f"- {label} ({r['n']} rows): ROC-AUC {r['roc_auc']:.4f}, Brier {r['brier_score']:.4f}, ECE {r['ece']:.4f}"
        )
    lines += [
        "",
        "## Why leakage matters",
        "",
        f"A deliberately broken version uses columns recorded after the session, a random split and duplicate rows. It scores "
        f"ROC-AUC {leaky['metrics']['roc_auc']:.4f}, which looks great and means nothing.",
        "",
        "## Drift",
        "",
        f"- A classifier telling spring from autumn rows reaches ROC-AUC {drift_auc:.4f} (0.5 means no difference).",
        f"- Average autumn residual: {residual['mean']:+.4f} (95% interval {residual['ci_low_95']:+.4f} to "
        f"{residual['ci_high_95']:+.4f}). A negative value means the model is a little too optimistic about autumn learners.",
        "",
        "## Limits",
        "",
        "- Synthetic learners do not show how the model would do with real students.",
        "- Outcomes contain a lot of random noise, which limits how well any model can score on this data.",
        "- Recommendation weights are hand-picked. Whether the plans help people learn needs a real trial.",
    ]
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path


def run_train_and_evaluate(data_dir: Path, output_dir: Path) -> dict[str, Any]:
    """Execute strict DEV_SPRING development/selection, freeze models, then evaluate once on TEST_FINAL."""
    t_start = time.perf_counter()
    dataset = load_all_data(data_dir)
    frozen = train_and_freeze_models(dataset.cleaned_events)

    partitions = frozen.partitions
    dev_df = partitions.dev_spring
    test_df = partitions.test_final
    dev_select_df = dev_df.iloc[partitions.dev_select_idx]
    y_dev_select = dev_select_df[TARGET_COLUMN].to_numpy(dtype=float)
    y_test = test_df[TARGET_COLUMN].to_numpy(dtype=float)

    champion_name = frozen.champion_name
    champion_pipe = frozen.champion_pipeline

    # Save frozen champion model bundle BEFORE touching TEST_FINAL
    models_dir = output_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / "frozen_champion_pipeline.pkl"
    with model_path.open("wb") as f:
        pickle.dump(
            {
                "champion_name": champion_name,
                "pipeline": champion_pipe,
                "dev_cal_boundary_ts": str(partitions.dev_cal_boundary_ts),
                "dev_select_boundary_ts": str(partitions.dev_select_boundary_ts),
            },
            f,
        )

    # Single-pass final evaluation on locked TEST_FINAL (autumn_rollout)
    test_final_metrics: dict[str, Any] = {}
    test_probs_map: dict[str, np.ndarray] = {}
    for name, pipe in frozen.pipelines.items():
        p_te = pipe.predict_proba(test_df)
        test_probs_map[name] = p_te
        test_final_metrics[name] = compute_all_metrics(y_test, p_te, threshold=pipe.decision_threshold_)

    champ_test_probs = test_probs_map[champion_name]
    test_slices = evaluate_slices(test_df, y_test, champ_test_probs, threshold=champion_pipe.decision_threshold_)
    dev_select_slices = evaluate_slices(
        dev_select_df, y_dev_select, champion_pipe.predict_proba(dev_select_df), threshold=champion_pipe.decision_threshold_
    )

    cov_shift = run_covariate_shift_audit(dev_df, test_df, seed=RANDOM_SEED)
    cond_shift = run_conditional_shift_audit(test_df, y_test, champ_test_probs, n_bootstrap=500, seed=RANDOM_SEED)
    leaky_demo = run_leaky_vs_clean_demonstration(dataset.raw_events, seed=RANDOM_SEED)

    plots_dir = output_dir / "plots"
    audit_summary = build_audit_summary(dataset)
    write_audit_reports(audit_summary, output_dir / "reports")

    plot_roc_pr_curves(
        y_test,
        {
            "Dummy": test_probs_map["dummy"],
            "Heuristic (1st-Att/Diff)": test_probs_map["heuristic_first_attempt"],
            "LogReg (Platt)": test_probs_map["logistic_regression_platt"],
            "GBDT (Platt)": test_probs_map["gbdt_platt"],
            "GBDT (Isotonic)": test_probs_map["gbdt_isotonic"],
        },
        plots_dir / "roc_pr_curves.png",
    )
    plot_calibration_reliability(
        frozen.dev_select_metrics[champion_name]["reliability_bins"],
        test_final_metrics[champion_name]["reliability_bins"],
        champion_name,
        plots_dir / "calibration_reliability.png",
    )
    plot_drift_diagnostics(
        audit_summary["monthly_progression"],
        cond_shift,
        plots_dir / "drift_diagnostics.png",
    )
    plot_zpd_and_dag(
        audit_summary["dag_summary"]["depth_distribution"],
        plots_dir / "zpd_and_dag_analysis.png",
    )

    dag = CurriculumDAG(set(dataset.lab_topics_56["topic_id"]), dataset.prerequisite_edges)
    recommender = AdaptiveRecommender(dataset.catalog_400, dataset.lab_topics_56, dag, champion_pipe)
    scenarios = run_demo_scenarios(recommender, dev_df)

    elapsed_sec = float(time.perf_counter() - t_start)
    reports_dir = output_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    summary_payload = {
        "pipeline_wall_seconds": round(elapsed_sec, 3),
        "partitions": {
            "dev_spring_rows": int(len(dev_df)),
            "dev_train_rows": int(len(partitions.dev_train_idx)),
            "dev_cal_rows": int(len(partitions.dev_cal_idx)),
            "dev_select_rows": int(len(partitions.dev_select_idx)),
            "dev_cal_boundary_ts": str(partitions.dev_cal_boundary_ts),
            "dev_select_boundary_ts": str(partitions.dev_select_boundary_ts),
            "test_final_rows": int(len(test_df)),
            "non_blind_note": audit_summary["non_blind_holdout_caveat"],
        },
        "dev_spring_cv": frozen.cv_summary,
        "dev_select_metrics": frozen.dev_select_metrics,
        "selected_champion_from_dev": champion_name,
        "test_final_metrics": test_final_metrics,
        "dev_select_slices": dev_select_slices,
        "test_final_slices": test_slices,
        "covariate_shift_audit": cov_shift,
        "conditional_shift_audit": cond_shift,
        "leaky_vs_clean_demo": leaky_demo,
        "scenarios": scenarios,
    }
    (reports_dir / "evaluation_summary.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    write_model_report(summary_payload, default_repo_root() / "docs" / "MODEL_REPORT.md")

    # Write human-readable scenario report
    scen_lines = ["# Adaptive Recommender — 3 Learner Scenario Walkthroughs", ""]
    for sc in scenarios:
        scen_lines.append(f"## {sc['scenario_title']}")
        scen_lines.append(
            f"- **Prior Events**: {sc['prior_events_count']} | **Cold-Start Learner**: {sc['is_cold_start_learner']} "
            f"| **Budget**: {sc['budget_minutes']} min (Scheduled: {sc['scheduled_minutes']} min)"
        )
        scen_lines.append("")
        scen_lines.append("| Topic | Track | Diff | Est. Min | Mode | ML P(pass) | ZPD | Unlock | Recency | Total Score |")
        scen_lines.append("| :--- | :--- | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: |")
        for item in sc["recommended_plan"]:
            scen_lines.append(
                f"| `{item['topic_id']}` {item['topic_name']} | {item['track']} | {item['base_difficulty']} | "
                f"{item['estimated_minutes']} | `{item['study_mode_tag']}` | {item['learned_pass_probability']:.3f} | "
                f"{item['heuristic_zpd_score']:.3f} | {item['heuristic_unlock_centrality']:.3f} | "
                f"{item['heuristic_recency_score']:.3f} | **{item['composite_priority_score']:.3f}** |"
            )
        scen_lines.append("")
        if sc["blocked_preview"]:
            b0 = sc["blocked_preview"][0]
            scen_lines.append(
                f"- **Sample Blocked Topic**: `{b0['topic_id']}` ({b0['topic_name']}) — waiting on `{', '.join(b0['unmet_prerequisites'])}`."
            )
        scen_lines.append(
            f"- **Unmodeled Catalog Queue**: {sc['unmodeled_catalog_count']} topics outside the 56-topic lab "
            "(explicitly separated with `prereq_graph_coverage='missing'` and no fabricated probabilities)."
        )
        scen_lines.append("")
    (reports_dir / "scenarios_report.md").write_text("\n".join(scen_lines), encoding="utf-8")

    return summary_payload


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(prog="adaptive-ml-lab", description="Offline Adaptive AI Learning & ML Lab")
    parser.add_argument("--data-dir", type=Path, default=default_repo_root() / "data")
    parser.add_argument("--output-dir", type=Path, default=default_repo_root() / "outputs")

    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("audit", help="Run forensic data audit and generate reports")
    sub.add_parser("train", help="Train, tune, calibrate inside DEV_SPRING, and freeze champion pipeline")
    sub.add_parser("evaluate", help="Run full DEV_SPRING CV, frozen TEST_FINAL evaluation, drift & plots")
    sub.add_parser("scenarios", help="Run 3 deterministic learner recommendation scenarios")
    sub.add_parser("run-all", help="Execute full offline pipeline end-to-end")

    rec_p = sub.add_parser("recommend", help="Generate study plan for a specific or brand-new learner")
    rec_p.add_argument("--learner-id", type=str, default="NEW_LEARNER_001")
    rec_p.add_argument("--budget", type=int, default=60, help="Available study minutes")

    args = parser.parse_args(argv)

    if args.command == "audit":
        dataset = load_all_data(args.data_dir)
        summary = build_audit_summary(dataset)
        json_p, md_p = write_audit_reports(summary, args.output_dir / "reports")
        print(f"Audit complete: {summary['cleaned_event_rows']} events ({summary['duplicate_rows_removed']} duplicates removed).")
        print(f"Reports written to: {json_p} and {md_p}")
        return 0

    if args.command in ("train", "evaluate", "run-all"):
        summary = run_train_and_evaluate(args.data_dir, args.output_dir)
        champ = summary["selected_champion_from_dev"]
        m_te = summary["test_final_metrics"][champ]
        print(f"Completed in {summary['pipeline_wall_seconds']:.2f}s | Champion (strictly on DEV_SELECT): {champ}")
        print(
            f"TEST_FINAL ({champ}): ROC-AUC={m_te['roc_auc']:.4f}, PR-AUC={m_te['pr_auc']:.4f}, "
            f"Brier={m_te['brier_score']:.4f}, ECE={m_te['ece']:.4f}"
        )
        return 0

    if args.command == "recommend":
        model_path = args.output_dir / "models" / "frozen_champion_pipeline.pkl"
        if not model_path.exists():
            run_train_and_evaluate(args.data_dir, args.output_dir)
        with model_path.open("rb") as f:
            bundle = pickle.load(f)
        dataset = load_all_data(args.data_dir)
        dag = CurriculumDAG(set(dataset.lab_topics_56["topic_id"]), dataset.prerequisite_edges)
        rec = AdaptiveRecommender(dataset.catalog_400, dataset.lab_topics_56, dag, bundle["pipeline"])
        result = rec.recommend(args.learner_id, dataset.cleaned_events, budget_minutes=args.budget)
        print(json.dumps(result, indent=2))
        return 0

    if args.command == "scenarios":
        summary = run_train_and_evaluate(args.data_dir, args.output_dir)
        print(f"Generated {len(summary['scenarios'])} learner scenarios at {args.output_dir / 'reports' / 'scenarios_report.md'}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
