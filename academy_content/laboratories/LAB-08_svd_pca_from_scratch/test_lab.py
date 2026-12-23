"""Automated unit tests for LAB-08."""
import importlib
import os
import unittest
import numpy as np
from data_generator import generate_lab08_data

TARGET = os.environ.get("LAB_TEST_TARGET", "reference_solution")
mod = importlib.import_module(TARGET)


class TestLab08(unittest.TestCase):
    def setUp(self):
        self.X = generate_lab08_data(42)

    def test_pca_orthonormality_and_sign_convention(self):
        model = mod.fit_pca_svd(self.X, n_components=3)
        C = model["components"]
        self.assertEqual(C.shape, (3, self.X.shape[1]))
        np.testing.assert_allclose(C @ C.T, np.eye(3), atol=1e-10)
        for row in C:
            self.assertGreater(row[np.argmax(np.abs(row))], 0.0)
        # First 3 components should capture > 95% variance on rank-3+noise data
        self.assertGreater(float(np.sum(model["explained_variance_ratio"])), 0.95)

    def test_full_rank_reconstruction_is_exact(self):
        d = self.X.shape[1]
        model = mod.fit_pca_svd(self.X, n_components=d)
        Z = mod.transform_pca(self.X, model)
        X_hat = mod.inverse_transform_pca(Z, model)
        np.testing.assert_allclose(X_hat, self.X, atol=1e-10)
        self.assertAlmostEqual(float(np.sum(model["explained_variance_ratio"])), 1.0, places=10)

    def test_eckart_young_mirsky_frobenius_identity(self):
        s_all = np.linalg.svd(self.X, compute_uv=False)
        for k in (1, 2, 3):
            A_k, err = mod.optimal_rank_k_approximation(self.X, k)
            self.assertEqual(np.linalg.matrix_rank(A_k), k)
            expected_err = float(np.sqrt(np.sum(s_all[k:] ** 2)))
            self.assertAlmostEqual(err, expected_err, places=10)


if __name__ == "__main__":
    unittest.main()
