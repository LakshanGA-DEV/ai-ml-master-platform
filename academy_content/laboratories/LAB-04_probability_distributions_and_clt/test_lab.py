"""Automated unit tests for LAB-04."""
import importlib, os, unittest
import numpy as np
from data_generator import generate_lab04_uniform

TARGET = os.environ.get("LAB_TEST_TARGET", "reference_solution")
mod = importlib.import_module(TARGET)


class TestLab04(unittest.TestCase):
    def test_inverse_cdf_exponential(self):
        u = generate_lab04_uniform(50_000, seed=42)
        x = mod.sample_exponential_inverse_cdf(u, lam=2.5)
        self.assertTrue(np.all(x > 0))
        self.assertAlmostEqual(float(x.mean()), 1.0 / 2.5, delta=0.015)
        self.assertAlmostEqual(float(x.std()), 1.0 / 2.5, delta=0.015)

    def test_lognormal_mean_exceeds_median(self):
        mean, med = mod.lognormal_mean_and_median(mu=4.0, sigma_sq=0.5)
        self.assertAlmostEqual(mean, float(np.exp(4.25)), places=10)
        self.assertAlmostEqual(med, float(np.exp(4.0)), places=10)
        self.assertGreater(mean, med)

    def test_clt_standard_error_scaling(self):
        m1, se1 = mod.clt_sample_means(n_samples=25, n_trials=15_000, lam=1.0, seed=7)
        m2, se2 = mod.clt_sample_means(n_samples=100, n_trials=15_000, lam=1.0, seed=7)
        self.assertAlmostEqual(m1, 1.0, delta=0.02)
        self.assertAlmostEqual(se1, 1.0 / 5.0, delta=0.01)
        self.assertAlmostEqual(se2, 1.0 / 10.0, delta=0.01)
        self.assertAlmostEqual(se1 / se2, 2.0, delta=0.15)


if __name__ == "__main__":
    unittest.main()
