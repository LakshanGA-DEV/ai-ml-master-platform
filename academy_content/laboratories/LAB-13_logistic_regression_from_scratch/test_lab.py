"""Automated unit tests including finite-difference gradient check for LAB-13."""
import importlib, os, unittest
import numpy as np
from data_generator import generate_lab13_data

TARGET = os.environ.get("LAB_TEST_TARGET", "reference_solution")
mod = importlib.import_module(TARGET)

class TestLab13(unittest.TestCase):
    def test_analytical_gradient_matches_finite_difference(self):
        X_tr, y_tr, _, _ = generate_lab13_data(200, seed=7)
        w0 = 0.3
        w = np.array([0.4, -0.2, 0.1, -0.5])
        l2 = 2.0
        _, g0, gw = mod.bce_loss_and_grad(X_tr, y_tr, w0, w, l2)
        eps = 1e-6
        num_g0 = (mod.bce_loss_and_grad(X_tr, y_tr, w0 + eps, w, l2)[0] - mod.bce_loss_and_grad(X_tr, y_tr, w0 - eps, w, l2)[0]) / (2 * eps)
        self.assertAlmostEqual(g0, num_g0, places=6)
        for j in range(len(w)):
            wp, wm = w.copy(), w.copy()
            wp[j] += eps; wm[j] -= eps
            num_gj = (mod.bce_loss_and_grad(X_tr, y_tr, w0, wp, l2)[0] - mod.bce_loss_and_grad(X_tr, y_tr, w0, wm, l2)[0]) / (2 * eps)
            self.assertAlmostEqual(float(gw[j]), float(num_gj), places=6)

    def test_fit_achieves_high_test_accuracy(self):
        X_tr, y_tr, X_te, y_te = generate_lab13_data(400, seed=42)
        w0, w = mod.fit_logistic_gd(X_tr, y_tr, l2_reg=1.0, lr=0.2, steps=300)
        preds = (1.0 / (1.0 + np.exp(-(w0 + X_te @ w))) >= 0.5).astype(float)
        acc = float(np.mean(preds == y_te))
        self.assertGreater(acc, 0.78)

if __name__ == "__main__":
    unittest.main()
