"""Automated unit tests for LAB-14."""
import importlib, os, unittest
import numpy as np
from data_generator import generate_lab14_sparse_data

TARGET = os.environ.get("LAB_TEST_TARGET", "reference_solution")
mod = importlib.import_module(TARGET)


class TestLab14(unittest.TestCase):
    def test_ridge_intercept_shift_invariance(self):
        X, y, _ = generate_lab14_sparse_data(42)
        b1, w1 = mod.fit_ridge_unpenalized_intercept(X, y, lam=10.0)
        b2, w2 = mod.fit_ridge_unpenalized_intercept(X, y + 1000.0, lam=10.0)
        # Shifting y by +1000 must shift b by +1000 and leave w completely unchanged!
        self.assertAlmostEqual(b2 - b1, 1000.0, places=8)
        np.testing.assert_allclose(w1, w2, atol=1e-8)

    def test_lasso_zeros_out_noise_features(self):
        X, y, _ = generate_lab14_sparse_data(42)
        b, w = mod.fit_elastic_net_cd(X, y, lam=0.25, l1_ratio=1.0)
        # First 3 true features must stay large; most of the 7 noise features must be exact 0.0
        self.assertTrue(np.all(np.abs(w[:3]) > 1.5))
        self.assertGreaterEqual(int(np.sum(w[3:] == 0.0)), 6)
        self.assertAlmostEqual(b, 5.0, delta=0.3)

    def test_elastic_net_l1_ratio_zero_matches_ridge(self):
        X, y, _ = generate_lab14_sparse_data(42)
        n = len(y)
        lam = 0.5
        b_en, w_en = mod.fit_elastic_net_cd(X, y, lam=lam, l1_ratio=0.0)
        # Objective (1/(2n))||Xw+b-y||^2 + (lam/2)||w||^2 == (1/(2n))[||Xw+b-y||^2 + (n*lam)||w||^2]
        b_r, w_r = mod.fit_ridge_unpenalized_intercept(X, y, lam=n * lam)
        self.assertAlmostEqual(b_en, b_r, places=5)
        np.testing.assert_allclose(w_en, w_r, atol=1e-5)


if __name__ == "__main__":
    unittest.main()
