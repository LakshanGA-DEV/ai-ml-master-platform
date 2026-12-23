"""Automated unit tests for LAB-05."""
import importlib, os, unittest
import numpy as np
from scipy.stats import ttest_ind
from data_generator import generate_lab05_ab_data

TARGET = os.environ.get("LAB_TEST_TARGET", "reference_solution")
mod = importlib.import_module(TARGET)


class TestLab05(unittest.TestCase):
    def test_welch_matches_scipy(self):
        a, b = generate_lab05_ab_data(42)
        t_stat, df, pval = mod.welch_t_test(a, b)
        ref = ttest_ind(b, a, equal_var=False)
        self.assertAlmostEqual(t_stat, float(ref.statistic), places=10)
        self.assertAlmostEqual(pval, float(ref.pvalue), places=10)
        self.assertGreater(df, 100.0)

    def test_sample_size_scaling(self):
        n1 = mod.required_sample_size_per_arm(sigma=10.0, mde=2.0, alpha=0.05, power=0.80)
        n2 = mod.required_sample_size_per_arm(sigma=10.0, mde=1.0, alpha=0.05, power=0.80)
        self.assertTrue(390 <= n1 <= 400)
        self.assertAlmostEqual(n2 / n1, 4.0, delta=0.05)

    def test_benjamini_hochberg_step_up(self):
        p = np.array([0.25, 0.001, 0.041, 0.008, 0.72, 0.039])
        rej = mod.benjamini_hochberg_reject(p, q=0.05)
        self.assertEqual(rej.tolist(), [False, True, False, True, False, False])


if __name__ == "__main__":
    unittest.main()
