"""Automated unit tests for LAB-07."""
import importlib, os, unittest
import numpy as np
from data_generator import generate_lab07_quadratic

TARGET = os.environ.get("LAB_TEST_TARGET", "reference_solution")
mod = importlib.import_module(TARGET)


class TestLab07(unittest.TestCase):
    def test_is_psd(self):
        self.assertTrue(mod.is_psd(np.array([[2.0, 1.0], [1.0, 2.0]])))
        self.assertFalse(mod.is_psd(np.array([[1.0, 3.0], [3.0, 1.0]])))

    def test_momentum_beats_gd_on_ill_conditioned_quadratic(self):
        Q, b, x0 = generate_lab07_quadratic()
        x_star = np.linalg.solve(Q, b)
        # Safe step lr = 1 / L = 1 / 50 = 0.02
        x_gd, h_gd = mod.minimize_quadratic_gd(Q, b, x0, lr=0.02, steps=60)
        x_mom, h_mom = mod.minimize_quadratic_momentum(Q, b, x0, lr=0.02, beta=0.8, steps=60)
        # Monotonic decrease for vanilla GD at lr = 1/L
        self.assertTrue(all(h_gd[i + 1] <= h_gd[i] + 1e-12 for i in range(len(h_gd) - 1)))
        # Momentum should get much closer to x_star in 60 steps
        self.assertLess(np.linalg.norm(x_mom - x_star), 0.1 * np.linalg.norm(x_gd - x_star))

    def test_warmup_cosine_endpoints(self):
        self.assertAlmostEqual(mod.warmup_cosine_lr(0, 10, 110, 1e-3, 1e-5), 0.0, places=12)
        self.assertAlmostEqual(mod.warmup_cosine_lr(10, 10, 110, 1e-3, 1e-5), 1e-3, places=12)
        self.assertAlmostEqual(mod.warmup_cosine_lr(60, 10, 110, 1e-3, 1e-5), 0.505e-3, places=12)
        self.assertAlmostEqual(mod.warmup_cosine_lr(110, 10, 110, 1e-3, 1e-5), 1e-5, places=12)


if __name__ == "__main__":
    unittest.main()
