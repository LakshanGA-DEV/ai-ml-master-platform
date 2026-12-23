"""Automated data audit report generator for curriculum, DAG, and synthetic event logs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


from adaptive_ml_lab.config import COHORT_COLUMN, LEARNER_ID_COLUMN, TARGET_COLUMN, TIMESTAMP_COLUMN
from adaptive_ml_lab.graph import CurriculumDAG
from adaptive_ml_lab.ingestion import LoadedDataset


def build_audit_summary(dataset: LoadedDataset) -> dict[str, Any]:
    """Compute complete forensic audit metrics across all input files."""
    raw = dataset.raw_events
    clean = dataset.cleaned_events
    dag = CurriculumDAG(set(dataset.lab_topics_56["topic_id"]), dataset.prerequisite_edges)

    first_topic = clean["attempt_number_on_topic_before_session"] == 1
    first_learner = clean["learner_event_idx"] == 1

    # Post-outcome / future leakage correlations
    leakage_corrs: dict[str, float] = {}
    for col in ("post_session_quiz_score", "next_attempt_passed_future", "minutes_spent_in_session"):
        leakage_corrs[col] = float(clean[[col, TARGET_COLUMN]].corr().iloc[0, 1])

    # Cohort summary
    cohort_rows: list[dict[str, Any]] = []
    for cohort, grp in clean.groupby(COHORT_COLUMN, sort=True):
        cohort_rows.append(
            {
                "cohort": str(cohort),
                "events": int(len(grp)),
                "learners": int(grp[LEARNER_ID_COLUMN].nunique()),
                "pass_rate": float(grp[TARGET_COLUMN].mean()),
                "min_timestamp": str(grp[TIMESTAMP_COLUMN].min()),
                "max_timestamp": str(grp[TIMESTAMP_COLUMN].max()),
                "mean_difficulty": float(grp["topic_difficulty_1_to_5"].mean()),
            }
        )

    # Monthly progression
    tmp = clean.copy()
    tmp["month"] = tmp[TIMESTAMP_COLUMN].dt.to_period("M").astype(str)
    monthly_rows: list[dict[str, Any]] = []
    for (cohort, month), grp in tmp.groupby([COHORT_COLUMN, "month"], sort=True):
        monthly_rows.append(
            {
                "cohort": str(cohort),
                "month": str(month),
                "events": int(len(grp)),
                "pass_rate": float(grp[TARGET_COLUMN].mean()),
                "mean_difficulty": float(grp["topic_difficulty_1_to_5"].mean()),
            }
        )

    return {
        "catalog_topics": int(len(dataset.catalog_400)),
        "lab_topics": int(len(dataset.lab_topics_56)),
        "raw_event_rows": int(len(raw)),
        "cleaned_event_rows": int(len(clean)),
        "duplicate_rows_removed": int(dataset.duplicate_rows_removed),
        "out_of_order_timestamp_pairs_raw": int(dataset.out_of_order_pairs_raw),
        "unique_learners": int(clean[LEARNER_ID_COLUMN].nunique()),
        "overall_pass_rate": float(clean[TARGET_COLUMN].mean()),
        "missingness_decomposition": {
            "first_topic_attempts_total": int(first_topic.sum()),
            "prior_acc_topic_missing_on_first_attempt": int(clean.loc[first_topic, "prior_accuracy_on_topic"].isna().sum()),
            "prior_acc_topic_missing_on_repeat_telemetry": int(clean.loc[~first_topic, "prior_accuracy_on_topic"].isna().sum()),
            "first_learner_events_total": int(first_learner.sum()),
            "prior_acc_all_missing_on_first_event": int(clean.loc[first_learner, "prior_accuracy_all_topics"].isna().sum()),
            "prior_acc_all_missing_on_later_telemetry": int(clean.loc[~first_learner, "prior_accuracy_all_topics"].isna().sum()),
            "confidence_missing_total": int(clean["confidence_before_session_1_to_5"].isna().sum()),
        },
        "leakage_feature_correlations_with_target": leakage_corrs,
        "dag_summary": dag.summary_stats(dataset.catalog_400),
        "cohorts": cohort_rows,
        "monthly_progression": monthly_rows,
        "non_blind_holdout_caveat": (
            "Descriptive statistics for autumn_rollout were inspected during data auditing. "
            "Therefore, autumn_rollout is a strictly isolated prospective holdout (zero fitting, "
            "tuning, or calibration access) rather than a completely blind evaluation set."
        ),
    }


def write_audit_reports(summary: dict[str, Any], output_dir: Path) -> tuple[Path, Path]:
    """Write machine-readable JSON and human-readable Markdown audit reports."""
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "audit_report.json"
    md_path = output_dir / "audit_report.md"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    m = summary["missingness_decomposition"]
    l = summary["leakage_feature_correlations_with_target"]
    d = summary["dag_summary"]

    lines = [
        "# Adaptive ML Lab — Forensic Data Audit Report",
        "",
        "## 1. Input Integrity Summary",
        f"- **Authoritative Catalog**: {summary['catalog_topics']} unique topics.",
        f"- **Experimental Lab Subset**: {summary['lab_topics']} unique topics ({d['num_edges']} seed prerequisite edges, max depth {d['max_depth']}, 0 cycles).",
        f"- **Unmodeled Catalog Topics**: {d['unmodeled_catalog_topics_count']} topics have no seed prerequisite edges and no training logs.",
        f"- **Event Logs**: {summary['raw_event_rows']} raw rows -> **{summary['cleaned_event_rows']}** unique events after removing **{summary['duplicate_rows_removed']}** exact `event_id` duplicates.",
        f"- **Unsorted Raw Timestamps**: {summary['out_of_order_timestamp_pairs_raw']} adjacent out-of-order timestamp pairs in raw CSV.",
        "",
        "## 2. Post-Session & Future Leakage Columns (Strictly Excluded)",
        f"- `post_session_quiz_score`: Pearson $r = {l['post_session_quiz_score']:.4f}$ with target (measured AFTER session).",
        f"- `next_attempt_passed_future`: Pearson $r = {l['next_attempt_passed_future']:.4f}$ with target (FUTURE label).",
        f"- `minutes_spent_in_session`: Pearson $r = {l['minutes_spent_in_session']:.4f}$ with target (measured AFTER session).",
        "",
        "## 3. Structural vs. Telemetry Missingness",
        f"- `prior_accuracy_on_topic`: {m['prior_acc_topic_missing_on_first_attempt']} structural first-attempt NaNs + {m['prior_acc_topic_missing_on_repeat_telemetry']} repeat-attempt telemetry NaNs.",
        f"- `prior_accuracy_all_topics`: {m['prior_acc_all_missing_on_first_event']} first-learner-event NaNs + {m['prior_acc_all_missing_on_later_telemetry']} later telemetry NaNs.",
        f"- `confidence_before_session_1_to_5`: {m['confidence_missing_total']} missing values.",
        "",
        "## 4. Cohort Boundaries & Epistemic Caveat",
        "| Cohort | Events | Learners | Pass Rate | Mean Difficulty | Time Window |",
        "| :--- | ---: | ---: | ---: | ---: | :--- |",
    ]
    for c in summary["cohorts"]:
        lines.append(
            f"| `{c['cohort']}` | {c['events']} | {c['learners']} | {c['pass_rate']:.4f} | "
            f"{c['mean_difficulty']:.3f} | {c['min_timestamp']} to {c['max_timestamp']} |"
        )
    lines.extend(
        [
            "",
            f"> **Non-Blind Holdout Disclosure**: {summary['non_blind_holdout_caveat']}",
        ]
    )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, md_path
