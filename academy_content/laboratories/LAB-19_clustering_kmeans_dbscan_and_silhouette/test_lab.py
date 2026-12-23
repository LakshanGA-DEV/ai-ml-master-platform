"""Automated unit tests for LAB-19."""
import importlib, os, unittest
import numpy as np
from data_generator import generate_three_blobs, generate_blobs_with_outliers

TARGET = os.environ.get("LAB_TEST_TARGET", "reference_solution")
mod = importlib.import_module(TARGET)

class TestLab19(unittest.TestCase):
    def test_kmeans_pp_recovers_three_blobs(self):
        X, _ = generate_three_blobs(42)
        C, labels = mod.kmeans_pp(X, k=3, seed=42)
        self.assertEqual(C.shape, (3, 2))
        self.assertEqual(len(np.unique(labels)), 3)
        sil = mod.silhouette_score_scratch(X, labels)
        self.assertGreater(sil, 0.75)

    def test_dbscan_flags_outliers_as_noise(self):
        X = generate_blobs_with_outliers(7)
        labels = mod.dbscan(X, eps=1.2, min_samples=5)
        self.assertTrue(np.all(labels[-3:] == -1))
        self.assertEqual(len(set(labels[:-3]) - {-1}), 3)

    def test_silhouette_bounds_and_exact_value(self):
        X = np.array([[0.0, 0.0], [0.0, 1.0], [10.0, 0.0], [10.0, 1.0]])
        labels = np.array([0, 0, 1, 1])
        s = mod.silhouette_score_scratch(X, labels)
        self.assertGreaterEqual(s, -1.0)
        self.assertLessEqual(s, 1.0)
        self.assertGreater(s, 0.85)

if __name__ == "__main__":
    unittest.main()
