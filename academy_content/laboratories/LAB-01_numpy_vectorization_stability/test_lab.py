"""Automated unit tests for LAB-01."""
import importlib, os, unittest
import numpy as np
from data_generator import generate_lab01_data

TARGET = os.environ.get("LAB_TEST_TARGET", "reference_solution")
mod = importlib.import_module(TARGET)

class TestLab01(unittest.TestCase):
    def test_stable_softmax_no_overflow(self):
        logits, _, _ = generate_lab01_data(42)
        probs = mod.stable_softmax(logits)
        self.assertEqual(probs.shape, logits.shape)
        self.assertFalse(np.any(np.isnan(probs)))
        np.testing.assert_allclose(np.sum(probs, axis=1), np.ones(len(logits)), atol=1e-10)

    def test_log_sum_exp_exact(self):
        z = np.array([[1000.0, 1000.0], [0.0, 0.0]])
        out = mod.log_sum_exp(z)
        np.testing.assert_allclose(out, [1000.0 + np.log(2.0), np.log(2.0)], atol=1e-10)

    def test_pairwise_sq_dists_matches_naive(self):
        _, A, B = generate_lab01_data(42)
        got = mod.pairwise_sq_dists(A, B)
        expected = np.array([[np.sum((a - b) ** 2) for b in B] for a in A])
        np.testing.assert_allclose(got, expected, atol=1e-10)

if __name__ == "__main__":
    unittest.main()
