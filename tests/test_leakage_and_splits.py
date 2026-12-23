"""Automated tests for leakage contract, OOF EB self-leakage, 3-way split, and end-to-end holdout invariance."""

from __future__ import annotations

import unittest

import numpy as np

from adaptive_ml_lab.cli import train_and_freeze_models
from adaptive_ml_lab.config import (
    COHORT_COLUMN,
    FINAL_HOLDOUT_COHORT_NAME,
    LEARNER_ID_COLUMN,
    TARGET_COLUMN,
    TIMESTAMP_COLUMN,
    LockedHoldoutError,
    default_repo_root,
)
from adaptive_ml_lab.features import TabularPreprocessor, assert_no_forbidden_columns, extract_pre_session_frame
from adaptive_ml_lab.ingestion import load_all_data
from adaptive_ml_lab.splits import assert_no_holdout_leakage, create_partitions


class TestLeakageAndSplits(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.dataset = load_all_data(default_repo_root() / "data")
        cls.partitions = create_partitions(cls.dataset.cleaned_events)

    def test_forbidden_columns_rejected(self) -> None:
        for col in [
            "post_session_quiz_score",
            "minutes_spent_in_session",
            "next_attempt_passed_future",
            "cohort",
            "passed_current_attempt",
        ]:
            with self.assertRaises(ValueError):
                assert_no_forbidden_columns(["topic_difficulty_1_to_5", col])

        frame = extract_pre_session_frame(self.partitions.dev_spring)
        assert_no_forbidden_columns(frame.columns)

    def test_three_way_dev_and_test_final_strict_separation(self) -> None:
        dev = self.partitions.dev_spring
        test = self.partitions.test_final
        tr = dev.iloc[self.partitions.dev_train_idx]
        cal = dev.iloc[self.partitions.dev_cal_idx]
        sel = dev.iloc[self.partitions.dev_select_idx]

        # Strict chronological boundaries across all 4 partitions
        self.assertLess(tr[TIMESTAMP_COLUMN].max(), cal[TIMESTAMP_COLUMN].min())
        self.assertLess(cal[TIMESTAMP_COLUMN].max(), sel[TIMESTAMP_COLUMN].min())
        self.assertLess(sel[TIMESTAMP_COLUMN].max(), test[TIMESTAMP_COLUMN].min())

        # Zero learner overlap between DEV_SPRING and TEST_FINAL
        self.assertEqual(
            len(set(dev[LEARNER_ID_COLUMN]).intersection(set(test[LEARNER_ID_COLUMN]))),
            0,
        )
        # Firewall raises if TEST_FINAL rows leak into dev check
        with self.assertRaises(LockedHoldoutError):
            assert_no_holdout_leakage(test.head(5), self.partitions.test_final_event_ids, context="unit_test")

    def test_grouped_cv_zero_learner_overlap(self) -> None:
        dev = self.partitions.dev_spring
        for fold in self.partitions.grouped_cv_folds:
            tr_l = set(dev.iloc[fold.train_idx][LEARNER_ID_COLUMN])
            va_l = set(dev.iloc[fold.val_idx][LEARNER_ID_COLUMN])
            self.assertEqual(len(tr_l.intersection(va_l)), 0)

    def test_temporal_cv_strict_future_validation(self) -> None:
        dev = self.partitions.dev_spring
        for fold in self.partitions.temporal_cv_folds:
            self.assertLess(
                dev.iloc[fold.train_idx][TIMESTAMP_COLUMN].max(),
                dev.iloc[fold.val_idx][TIMESTAMP_COLUMN].min(),
            )

    def test_oof_empirical_bayes_zero_self_target_leakage(self) -> None:
        """Flipping y_i on a training row must leave row i's OOF-imputed prior_accuracy bit-for-bit identical."""
        dev_tr = self.partitions.dev_spring.iloc[self.partitions.dev_train_idx].reset_index(drop=True)
        y_orig = dev_tr[TARGET_COLUMN].to_numpy(dtype=float)

        # Pick a training row where prior_accuracy_on_topic is NaN (first topic attempt)
        na_rows = np.where(dev_tr["prior_accuracy_on_topic"].isna().to_numpy())[0]
        target_row = int(na_rows[0])

        y_flipped = y_orig.copy()
        y_flipped[target_row] = 1.0 - y_flipped[target_row]

        prep_a = TabularPreprocessor(scale_numeric=False)
        X_a = prep_a.fit_transform(dev_tr, y_orig)

        prep_b = TabularPreprocessor(scale_numeric=False)
        X_b = prep_b.fit_transform(dev_tr, y_flipped)

        # Row target_row must be bit-for-bit invariant to its own target label y_i
        np.testing.assert_array_equal(X_a[target_row], X_b[target_row])

    def test_scaled_oof_features_have_no_indirect_self_target_leakage(self) -> None:
        """Changing y_i must not change row i even via training-fitted scaler statistics.

        This catches a subtle leak omitted by testing only scale_numeric=False:
        y_i can enter the OOF encodings for other folds and change their global
        normalization mean/standard deviation.
        """
        dev_tr = self.partitions.dev_spring.iloc[self.partitions.dev_train_idx].reset_index(drop=True)
        y_orig = dev_tr[TARGET_COLUMN].to_numpy(dtype=float)
        candidate_rows = np.where(dev_tr["prior_accuracy_on_topic"].isna().to_numpy())[0]
        target_row = int(candidate_rows[0])
        y_flip = y_orig.copy()
        y_flip[target_row] = 1.0 - y_flip[target_row]

        original = TabularPreprocessor(scale_numeric=True).fit_transform(dev_tr, y_orig)
        mutated = TabularPreprocessor(scale_numeric=True).fit_transform(dev_tr, y_flip)
        np.testing.assert_array_equal(original[target_row], mutated[target_row])

    def test_end_to_end_holdout_mutation_invariance(self) -> None:
        """Running full train_and_freeze_models with aggressively mutated TEST_FINAL produces identical parameters."""
        full_orig = self.dataset.cleaned_events.copy()
        full_mut = self.dataset.cleaned_events.copy()

        holdout_mask = full_mut[COHORT_COLUMN] == FINAL_HOLDOUT_COHORT_NAME
        full_mut.loc[holdout_mask, TARGET_COLUMN] = 1 - full_mut.loc[holdout_mask, TARGET_COLUMN]
        full_mut.loc[holdout_mask, "topic_difficulty_1_to_5"] = 5
        full_mut.loc[holdout_mask, "confidence_before_session_1_to_5"] = 1.0
        full_mut.loc[holdout_mask, "prior_accuracy_on_topic"] = 0.0

        res_orig = train_and_freeze_models(full_orig)
        res_mut = train_and_freeze_models(full_mut)

        self.assertEqual(res_orig.champion_name, res_mut.champion_name)
        self.assertEqual(
            res_orig.champion_pipeline.decision_threshold_,
            res_mut.champion_pipeline.decision_threshold_,
        )
        assert res_orig.champion_pipeline.preprocessor is not None
        assert res_mut.champion_pipeline.preprocessor is not None
        self.assertEqual(
            res_orig.champion_pipeline.preprocessor.parameter_snapshot(),
            res_mut.champion_pipeline.preprocessor.parameter_snapshot(),
        )
        # Verify LR weights and calibrator parameters are bit-for-bit identical
        lr_orig = res_orig.pipelines["logistic_regression_platt"]
        lr_mut = res_mut.pipelines["logistic_regression_platt"]
        np.testing.assert_array_equal(lr_orig.estimator.coef_, lr_mut.estimator.coef_)
        self.assertEqual(lr_orig.estimator.intercept_, lr_mut.estimator.intercept_)
        self.assertEqual(lr_orig.calibrator.a_, lr_mut.calibrator.a_)
        self.assertEqual(lr_orig.calibrator.b_, lr_mut.calibrator.b_)

        # Verify GBDT predictions on DEV_SELECT are bit-for-bit identical
        sel_df = res_orig.partitions.dev_spring.iloc[res_orig.partitions.dev_select_idx]
        np.testing.assert_array_equal(
            res_orig.pipelines["gbdt_platt"].predict_proba(sel_df),
            res_mut.pipelines["gbdt_platt"].predict_proba(sel_df),
        )


if __name__ == "__main__":
    unittest.main()
