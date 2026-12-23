"""Automated tests for ZPD scoring, deterministic ranking, budget packing, and cold-start behavior."""

from __future__ import annotations

import unittest

from adaptive_ml_lab.config import TARGET_COLUMN, default_repo_root
from adaptive_ml_lab.graph import CurriculumDAG
from adaptive_ml_lab.ingestion import load_all_data
from adaptive_ml_lab.modeling import TabularModelPipeline
from adaptive_ml_lab.recommender import AdaptiveRecommender, zpd_challenge_score
from adaptive_ml_lab.splits import create_partitions


class TestAdaptiveRecommender(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.dataset = load_all_data(default_repo_root() / "data")
        cls.partitions = create_partitions(cls.dataset.cleaned_events)
        dev_tr = cls.partitions.dev_spring.iloc[cls.partitions.dev_train_idx]
        dev_cal = cls.partitions.dev_spring.iloc[cls.partitions.dev_cal_idx]
        cls.pipe = TabularModelPipeline("lr", "logistic_regression", {"l2_reg": 2.0}, calibration="platt").fit_base(
            dev_tr, dev_tr[TARGET_COLUMN].to_numpy(dtype=float)
        )
        cls.pipe.fit_calibrator(dev_cal, dev_cal[TARGET_COLUMN].to_numpy(dtype=float))
        cls.dag = CurriculumDAG(set(cls.dataset.lab_topics_56["topic_id"]), cls.dataset.prerequisite_edges)
        cls.recommender = AdaptiveRecommender(
            cls.dataset.catalog_400, cls.dataset.lab_topics_56, cls.dag, cls.pipe
        )

    def test_zpd_rejects_lowest_probability_trap(self) -> None:
        self.assertGreater(zpd_challenge_score(0.55), zpd_challenge_score(0.05))
        self.assertGreater(zpd_challenge_score(0.55), zpd_challenge_score(0.95))
        self.assertAlmostEqual(zpd_challenge_score(0.33), zpd_challenge_score(0.77), places=6)

    def test_deterministic_unseen_learner_and_prerequisite_gating(self) -> None:
        r1 = self.recommender.recommend("BRAND_NEW_USER", self.partitions.dev_spring, budget_minutes=60)
        r2 = self.recommender.recommend("BRAND_NEW_USER", self.partitions.dev_spring, budget_minutes=60)
        self.assertEqual(r1["recommended_plan"], r2["recommended_plan"])
        self.assertTrue(r1["is_cold_start_learner"])
        self.assertLessEqual(r1["scheduled_minutes"], 60)
        self.assertGreater(len(r1["recommended_plan"]), 0)

        for item in r1["recommended_plan"]:
            self.assertEqual(item["prereq_status"], "known_ready")
            self.assertEqual(len(self.dag.prerequisites_of(item["topic_id"])), 0)

        self.assertEqual(r1["unmodeled_catalog_count"], 344)
        for u in r1["unmodeled_catalog_preview"]:
            self.assertIsNone(u["learned_pass_probability"])
            self.assertEqual(u["prereq_status"], "unknown_catalog_only")

    def test_insufficient_time_budget_handled_gracefully(self) -> None:
        res = self.recommender.recommend("BRAND_NEW_USER", self.partitions.dev_spring, budget_minutes=10)
        self.assertEqual(len(res["recommended_plan"]), 0)
        self.assertIsNotNone(res["budget_warning"])


if __name__ == "__main__":
    unittest.main()
