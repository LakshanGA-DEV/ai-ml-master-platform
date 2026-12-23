"""Automated unit tests for LAB-09."""
import importlib, os, unittest
import numpy as np
from data_generator import generate_lab09_distributions

TARGET = os.environ.get("LAB_TEST_TARGET", "reference_solution")
mod = importlib.import_module(TARGET)


class TestLab09(unittest.TestCase):
    def test_entropy_zero_handling_and_bits(self):
        self.assertAlmostEqual(mod.shannon_entropy([1.0, 0.0, 0.0], base="bits"), 0.0, places=12)
        p, _, _, _ = generate_lab09_distributions()
        self.assertAlmostEqual(mod.shannon_entropy(p, base="bits"), 1.75, places=12)

    def test_cross_entropy_equals_entropy_plus_kl_and_asymmetry(self):
        p, q, _, _ = generate_lab09_distributions()
        h_p = mod.shannon_entropy(p, base="nats")
        kl_pq = mod.kl_divergence(p, q)
        ce_pq = mod.cross_entropy_probs(p, q)
        self.assertAlmostEqual(ce_pq, h_p + kl_pq, places=12)
        self.assertGreater(kl_pq, 0.0)
        q_asym = np.array([0.1, 0.2, 0.3, 0.4])
        self.assertNotAlmostEqual(mod.kl_divergence(p, q_asym), mod.kl_divergence(q_asym, p), places=3)

    def test_stable_cross_entropy_extreme_logits(self):
        _, _, logits, targets = generate_lab09_distributions()
        loss = mod.stable_cross_entropy_from_logits(logits, targets)
        self.assertTrue(np.isfinite(loss))
        # Row 0: [0, 2, -1] -> -log(e^2 / (1 + e^2 + e^-1)), Row 1: equal -> log(3)
        expected0 = -(2.0 - np.log(1.0 + np.exp(2.0) + np.exp(-1.0)))
        expected1 = np.log(3.0)
        self.assertAlmostEqual(loss, 0.5 * (expected0 + expected1), places=10)


if __name__ == "__main__":
    unittest.main()
