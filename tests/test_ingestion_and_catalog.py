"""Automated tests for 400-topic catalog, 56-topic lab integrity, deduplication, and chronological sorting."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from adaptive_ml_lab.config import TIMESTAMP_COLUMN, default_repo_root
from adaptive_ml_lab.ingestion import (
    compute_strictly_prior_features,
    deduplicate_and_sort_events,
    load_all_data,
)


class TestIngestionAndCatalog(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.data_dir = default_repo_root() / "data"
        cls.dataset = load_all_data(cls.data_dir)

    def test_catalog_400_and_lab_56_integrity(self) -> None:
        self.assertEqual(len(self.dataset.catalog_400), 400)
        self.assertEqual(self.dataset.catalog_400["topic_id"].nunique(), 400)
        self.assertEqual(len(self.dataset.lab_topics_56), 56)
        self.assertTrue(
            set(self.dataset.lab_topics_56["topic_id"]).issubset(set(self.dataset.catalog_400["topic_id"]))
        )

    def test_exact_deduplication_and_chronological_order(self) -> None:
        self.assertEqual(len(self.dataset.raw_events), 6829)
        self.assertEqual(self.dataset.duplicate_rows_removed, 74)
        self.assertEqual(len(self.dataset.cleaned_events), 6755)
        self.assertEqual(self.dataset.cleaned_events["event_id"].nunique(), 6755)
        self.assertGreater(self.dataset.out_of_order_pairs_raw, 0)
        self.assertTrue(self.dataset.cleaned_events[TIMESTAMP_COLUMN].is_monotonic_increasing)

    def test_conflicting_duplicate_raises_error(self) -> None:
        bad = self.dataset.raw_events.head(2).copy()
        bad.iloc[1, bad.columns.get_loc("event_id")] = bad.iloc[0]["event_id"]
        bad.iloc[1, bad.columns.get_loc("passed_current_attempt")] = 1 - int(bad.iloc[0]["passed_current_attempt"])
        with self.assertRaises(ValueError):
            deduplicate_and_sort_events(bad)

    def test_strictly_prior_prereq_accuracy_no_same_timestamp_leakage(self) -> None:
        # Synthetic edge case: prerequisite M009 and dependent M003 logged at exact same timestamp
        synth = pd.DataFrame(
            [
                {
                    "event_id": "E1",
                    "learner_id": "L1",
                    "event_timestamp": pd.Timestamp("2026-06-01 10:00:00"),
                    "topic_id": "M009",
                    "topic_difficulty_1_to_5": 2,
                    "passed_current_attempt": 1,
                },
                {
                    "event_id": "E2",
                    "learner_id": "L1",
                    "event_timestamp": pd.Timestamp("2026-06-01 10:00:00"),
                    "topic_id": "M003",
                    "topic_difficulty_1_to_5": 2,
                    "passed_current_attempt": 0,
                },
                {
                    "event_id": "E3",
                    "learner_id": "L1",
                    "event_timestamp": pd.Timestamp("2026-06-02 10:00:00"),
                    "topic_id": "M003",
                    "topic_difficulty_1_to_5": 2,
                    "passed_current_attempt": 1,
                },
            ]
        )
        out = compute_strictly_prior_features(synth, self.dataset.catalog_400, self.dataset.prerequisite_edges)
        # Same-timestamp E2 must NOT see E1's outcome
        self.assertTrue(np.isnan(out.loc[out["event_id"] == "E2", "prereq_avg_prior_accuracy"].iloc[0]))
        # Next-day E3 MUST see E1's prior pass (1.0)
        self.assertAlmostEqual(
            float(out.loc[out["event_id"] == "E3", "prereq_avg_prior_accuracy"].iloc[0]), 1.0, places=6
        )


if __name__ == "__main__":
    unittest.main()
