"""Automated tests for DAG acyclicity, cycle rejection, Kahn's order, and 3-state readiness."""

from __future__ import annotations

import unittest

import pandas as pd

from adaptive_ml_lab.config import default_repo_root
from adaptive_ml_lab.graph import CurriculumDAG
from adaptive_ml_lab.ingestion import load_all_data


class TestCurriculumDAG(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.dataset = load_all_data(default_repo_root() / "data")
        cls.dag = CurriculumDAG(set(cls.dataset.lab_topics_56["topic_id"]), cls.dataset.prerequisite_edges)

    def test_dag_structure_and_topological_validity(self) -> None:
        self.assertEqual(len(self.dag.topological_order), 56)
        for _, row in self.dataset.prerequisite_edges.iterrows():
            u = str(row["prerequisite_topic_id"])
            v = str(row["dependent_topic_id"])
            self.assertLess(self.dag.topological_rank[u], self.dag.topological_rank[v])

    def test_cycle_detection_raises_error(self) -> None:
        bad_edges = pd.concat(
            [
                self.dataset.prerequisite_edges,
                pd.DataFrame([{"prerequisite_topic_id": "M023", "dependent_topic_id": "M009"}]),
            ],
            ignore_index=True,
        )
        with self.assertRaises(ValueError):
            CurriculumDAG(set(self.dataset.lab_topics_56["topic_id"]), bad_edges)

    def test_three_state_readiness(self) -> None:
        # M009 is a root -> known_ready even for cold-start learner
        r_root = self.dag.evaluate_readiness("M009", {})
        self.assertEqual(r_root.status, "known_ready")

        # M003 requires M009 -> known_blocked until M009 >= 0.60
        r_blocked = self.dag.evaluate_readiness("M003", {"M009": 0.40}, ready_threshold=0.60)
        self.assertEqual(r_blocked.status, "known_blocked")
        self.assertEqual(r_blocked.unmet_prerequisites, ("M009",))

        r_ready = self.dag.evaluate_readiness("M003", {"M009": 0.75}, ready_threshold=0.60)
        self.assertEqual(r_ready.status, "known_ready")

        # M001 is in curriculum_400 but NOT in lab_topics_56 -> unknown_catalog_only
        r_unknown = self.dag.evaluate_readiness("M001", {})
        self.assertEqual(r_unknown.status, "unknown_catalog_only")
        self.assertEqual(r_unknown.prereq_graph_coverage, "missing")


if __name__ == "__main__":
    unittest.main()
