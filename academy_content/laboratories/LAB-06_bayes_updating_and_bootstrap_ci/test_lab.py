"""Automated unit tests for LAB-06."""
import importlib
import os
import unittest
import numpy as np
from data_generator import generate_lab06_data

TARGET = os.environ.get("LAB_TEST_TARGET", "reference_solution")
mod = importlib.import_module(TARGET)


class TestLab06(unittest.TestCase):
    def test_beta_binomial_exact_and_sequential_invariance(self):
        a1, b1, m1, v1 = mod.beta_binomial_posterior(2.0, 3.0, 12, 40)
        a2, b2, m2, v2 = mod.beta_binomial_posterior(a1, b1, 15, 40)
        ac, bc, mc, vc = mod.beta_binomial_posterior(2.0, 3.0, 27, 80)
        self.assertAlmostEqual(a2, ac, places=12)
        self.assertAlmostEqual(b2, bc, places=12)
        self.assertAlmostEqual(m2, mc, places=12)
        self.assertAlmostEqual(v2, vc, places=12)
        self.assertAlmostEqual(mod.posterior_predictive_prob(ac, bc), mc, places=12)

    def test_normal_normal_precision_weighting_and_shrinkage(self):
        _, x = generate_lab06_data(42)
        mu_n, tau_n_sq = mod.normal_normal_posterior(mu0=0.0, tau0_sq=4.0, data=x, sigma_sq=4.0)
        # With tau0_sq == sigma_sq, mu_n = (sum(x)) / (n + 1)
        expected_mu = float(np.sum(x) / (len(x) + 1))
        expected_var = float(4.0 / (len(x) + 1))
        self.assertAlmostEqual(mu_n, expected_mu, places=12)
        self.assertAlmostEqual(tau_n_sq, expected_var, places=12)
        # Posterior mean shrinks strictly between prior mean (0) and sample mean
        self.assertTrue(0.0 < mu_n < float(np.mean(x)))

    def test_bootstrap_ci_reproducible_and_valid(self):
        _, x = generate_lab06_data(42)
        p1, lo1, hi1 = mod.bootstrap_confidence_interval(x, np.mean, n_boot=1500, alpha=0.05, seed=7)
        p2, lo2, hi2 = mod.bootstrap_confidence_interval(x, np.mean, n_boot=1500, alpha=0.05, seed=7)
        self.assertEqual((p1, lo1, hi1), (p2, lo2, hi2))
        self.assertTrue(lo1 < p1 < hi1)
        # Width should be close to 2 * 1.96 * s / sqrt(n)
        approx_se = float(np.std(x, ddof=1) / np.sqrt(len(x)))
        self.assertAlmostEqual((hi1 - lo1) / (2 * 1.96), approx_se, delta=0.12)


if __name__ == "__main__":
    unittest.main()
