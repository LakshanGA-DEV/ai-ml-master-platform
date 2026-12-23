"""Automated tests for modeling reproducibility, calibration, reference metrics, and report sync."""

from __future__ import annotations

import json
import unittest

import numpy as np

from adaptive_ml_lab.config import RANDOM_SEED, TARGET_COLUMN, default_repo_root
from adaptive_ml_lab.evaluation import (
    brier_score,
    expected_calibration_error,
    log_loss_score,
    pr_auc_score,
    roc_auc_score,
)
from adaptive_ml_lab.features import TabularPreprocessor
from adaptive_ml_lab.ingestion import load_all_data
from adaptive_ml_lab.modeling import IsotonicCalibrator, PlattCalibrator, TabularModelPipeline
from adaptive_ml_lab.splits import create_partitions


class TestModelingAndCalibration(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.dataset = load_all_data(default_repo_root() / "data")
        cls.partitions = create_partitions(cls.dataset.cleaned_events)
        cls.dev_tr = cls.partitions.dev_spring.iloc[cls.partitions.dev_train_idx]
        cls.dev_cal = cls.partitions.dev_spring.iloc[cls.partitions.dev_cal_idx]
        cls.dev_sel = cls.partitions.dev_spring.iloc[cls.partitions.dev_select_idx]
        cls.y_tr = cls.dev_tr[TARGET_COLUMN].to_numpy(dtype=float)
        cls.y_cal = cls.dev_cal[TARGET_COLUMN].to_numpy(dtype=float)
        cls.y_sel = cls.dev_sel[TARGET_COLUMN].to_numpy(dtype=float)

    def test_dummy_baseline_tie_safe_metrics(self) -> None:
        dummy = TabularModelPipeline("dummy", "dummy").fit_base(self.dev_tr, self.y_tr)
        p_sel = dummy.predict_proba(self.dev_sel)
        self.assertAlmostEqual(roc_auc_score(self.y_sel, p_sel), 0.5, places=6)
        self.assertAlmostEqual(pr_auc_score(self.y_sel, p_sel), float(np.mean(self.y_sel)), places=6)

    def test_metrics_match_exact_analytical_references(self) -> None:
        """Verify ROC-AUC, tie-safe PR-AUC, Brier, Log-Loss, and ECE against closed-form answers."""
        # Case 1: Distinct probabilities -> exact closed-form ROC-AUC and AP
        y = np.array([1, 0, 1, 0])
        p = np.array([0.9, 0.7, 0.4, 0.1])
        # Positives beat 2 and 1 negatives out of 2*2=4 pairs => ROC-AUC = 3/4 = 0.75
        self.assertAlmostEqual(roc_auc_score(y, p), 0.75, places=10)
        # AP: at 0.9 (TP=1, n=1, P=1.0, dR=0.5); at 0.4 (TP=2, n=3, P=2/3, dR=0.5) => 0.5*1 + 0.5*(2/3) = 5/6
        self.assertAlmostEqual(pr_auc_score(y, p), 5.0 / 6.0, places=10)
        # Brier: ((0.1)^2 + (0.7)^2 + (0.6)^2 + (0.1)^2) / 4 = (0.01 + 0.49 + 0.36 + 0.01)/4 = 0.2175
        self.assertAlmostEqual(brier_score(y, p), 0.2175, places=10)
        expected_ll = -0.25 * (np.log(0.9) + np.log(0.3) + np.log(0.4) + np.log(0.9))
        self.assertAlmostEqual(log_loss_score(y, p), float(expected_ll), places=10)

        # Case 2: Tied probabilities -> tie-safe AP matches scikit-learn average_precision_score
        y_tie = np.array([1, 0, 0, 1])
        p_tie = np.array([0.8, 0.8, 0.2, 0.2])
        # Threshold 0.8: TP=1, total=2, P=0.5, R=0.5; Threshold 0.2: TP=2, total=4, P=0.5, R=1.0 => AP = 0.5
        self.assertAlmostEqual(pr_auc_score(y_tie, p_tie), 0.5, places=10)
        ece, _ = expected_calibration_error(y_tie, p_tie, n_bins=2)
        # Bin [0,0.5): conf=0.2, acc=0.5 (gap=0.3); Bin [0.5,1]: conf=0.8, acc=0.5 (gap=0.3) => ECE=0.3
        self.assertAlmostEqual(ece, 0.3, places=10)

    def test_gbdt_reproducible_and_bounded(self) -> None:
        params = {"n_estimators": 15, "learning_rate": 0.08, "max_depth": 2, "seed": RANDOM_SEED}
        p1 = TabularModelPipeline("gbdt1", "gbdt", params, calibration="platt").fit_base(self.dev_tr, self.y_tr)
        p1.fit_calibrator(self.dev_cal, self.y_cal)

        p2 = TabularModelPipeline("gbdt2", "gbdt", params, calibration="platt").fit_base(self.dev_tr, self.y_tr)
        p2.fit_calibrator(self.dev_cal, self.y_cal)

        probs1 = p1.predict_proba(self.dev_sel)
        probs2 = p2.predict_proba(self.dev_sel)
        np.testing.assert_allclose(probs1, probs2, rtol=0, atol=1e-12)
        self.assertTrue(np.all((probs1 > 0.0) & (probs1 < 1.0)))

    def test_isotonic_calibrator_monotonicity(self) -> None:
        raw = np.array([0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9])
        y = np.array([0, 1, 0, 0, 1, 0, 1, 1], dtype=float)
        cal = IsotonicCalibrator().fit(raw, y)
        out = cal.transform(np.linspace(0.05, 0.95, 20))
        self.assertTrue(np.all(np.diff(out) >= -1e-12))

    def test_platt_calibrator_bounded(self) -> None:
        raw = np.array([0.1, 0.2, 0.4, 0.6, 0.8, 0.9])
        y = np.array([0, 0, 0, 1, 1, 1], dtype=float)
        cal = PlattCalibrator().fit(raw, y)
        out = cal.transform(raw)
        self.assertTrue(np.all((out > 0.0) & (out < 1.0)))

    def test_graceful_missing_data_and_unseen_category_handling(self) -> None:
        pipe = TabularModelPipeline("lr", "logistic_regression", {"l2_reg": 2.0}).fit_base(self.dev_tr, self.y_tr)
        sample = self.dev_sel.head(3).copy()
        sample["prior_accuracy_on_topic"] = np.nan
        sample["prior_accuracy_all_topics"] = np.nan
        sample["days_since_last_topic_practice"] = np.nan
        sample["confidence_before_session_1_to_5"] = np.nan
        sample["prereq_avg_prior_accuracy"] = np.nan
        sample["device"] = "unseen_vr_headset"
        probs = pipe.predict_proba(sample)
        self.assertEqual(len(probs), 3)
        self.assertFalse(np.any(np.isnan(probs)))
        self.assertTrue(np.all((probs > 0.0) & (probs < 1.0)))

    def test_empirical_bayes_prior_shrinkage(self) -> None:
        prep = TabularPreprocessor(smoothing_m=10.0).fit(self.dev_tr, self.y_tr)
        for val in prep.topic_eb_priors_.values():
            self.assertGreater(val, 0.0)
            self.assertLess(val, 1.0)

    def test_report_numbers_match_evaluation_summary_json(self) -> None:
        """Ensure docs/MODEL_REPORT.md never drifts from outputs/reports/evaluation_summary.json."""
        root = default_repo_root()
        json_path = root / "outputs" / "reports" / "evaluation_summary.json"
        md_path = root / "docs" / "MODEL_REPORT.md"
        if not json_path.exists() or not md_path.exists():
            self.skipTest("Run `adaptive_ml_lab run-all` first to generate report artifacts.")
        summary = json.loads(json_path.read_text(encoding="utf-8"))
        md_text = md_path.read_text(encoding="utf-8")
        for mname, m in summary["test_final_metrics"].items():
            expected_fragment = f"| {m['roc_auc']:.4f} | {m['pr_auc']:.4f} | {m['brier_score']:.4f} | {m['ece']:.4f} |"
            self.assertIn(expected_fragment, md_text, f"Report mismatch for {mname}: {expected_fragment}")


if __name__ == "__main__":
    unittest.main()
