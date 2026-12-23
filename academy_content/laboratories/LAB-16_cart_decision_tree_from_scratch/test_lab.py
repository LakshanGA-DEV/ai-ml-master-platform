"""Automated unit tests for LAB-16."""
import importlib
import os
import unittest
import numpy as np
from data_generator import generate_lab16_data

TARGET = os.environ.get("LAB_TEST_TARGET", "reference_solution")
mod = importlib.import_module(TARGET)


class TestLab16(unittest.TestCase):
    def test_gini_impurity_exact(self):
        self.assertAlmostEqual(mod.gini_impurity(np.array([])), 0.0, places=12)
        self.assertAlmostEqual(mod.gini_impurity(np.array([1, 1, 1])), 0.0, places=12)
        self.assertAlmostEqual(mod.gini_impurity(np.array([0, 1, 0, 1])), 0.5, places=12)

    def test_best_split_separable_1d(self):
        X = np.array([[1.0], [2.0], [3.0], [10.0], [11.0], [12.0]])
        y = np.array([0, 0, 0, 1, 1, 1])
        feat, thresh, gain = mod.best_split(X, y, min_samples_leaf=2)
        self.assertEqual(feat, 0)
        self.assertAlmostEqual(thresh, 6.5, places=10)
        self.assertAlmostEqual(gain, 0.5, places=10)

    def test_cart_solves_nonlinear_xor_quadrants(self):
        X, y = generate_lab16_data(42)
        tree = mod.DecisionTreeClassifierCART(max_depth=4, min_samples_leaf=3).fit(X, y)
        acc = float(np.mean(tree.predict(X) == y))
        self.assertGreaterEqual(acc, 0.94)

    def test_depth_zero_predicts_majority_class(self):
        X = np.array([[0.0], [1.0], [2.0], [3.0], [4.0]])
        y = np.array([1, 1, 1, 0, 0])
        stump = mod.DecisionTreeClassifierCART(max_depth=0).fit(X, y)
        np.testing.assert_array_equal(stump.predict(X), np.ones(len(y), dtype=int))


if __name__ == "__main__":
    unittest.main()
