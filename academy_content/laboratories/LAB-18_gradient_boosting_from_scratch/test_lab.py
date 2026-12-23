"""Automated unit tests for LAB-18."""
import importlib, os, unittest
import numpy as np
from data_generator import generate_lab18_data

TARGET = os.environ.get("LAB_TEST_TARGET", "reference_solution")
mod = importlib.import_module(TARGET)

class TestLab18(unittest.TestCase):
    def test_gbdt_mse_decreases_monotonically_on_train(self):
        X_tr, y_tr, _, _ = generate_lab18_data()
        gb = mod.GradientBoostingScratch(n_estimators=30, learning_rate=0.1, loss="mse").fit(X_tr, y_tr)
        diffs = np.diff(gb.train_losses_)
        self.assertTrue(np.all(diffs <= 1e-10))
        self.assertLess(gb.train_losses_[-1], gb.train_losses_[0] * 0.6)

    def test_pinball_gbdt_orders_quantiles(self):
        X_tr, y_tr, X_va, _ = generate_lab18_data()
        q10 = mod.GradientBoostingScratch(n_estimators=40, learning_rate=0.1, loss="quantile", alpha=0.1).fit(X_tr, y_tr).predict(X_va)
        q50 = mod.GradientBoostingScratch(n_estimators=40, learning_rate=0.1, loss="quantile", alpha=0.5).fit(X_tr, y_tr).predict(X_va)
        q90 = mod.GradientBoostingScratch(n_estimators=40, learning_rate=0.1, loss="quantile", alpha=0.9).fit(X_tr, y_tr).predict(X_va)
        self.assertGreater(float(np.mean(q90 > q50)), 0.90)
        self.assertGreater(float(np.mean(q50 > q10)), 0.90)

    def test_early_stopping_halts_on_val_plateau(self):
        rng = np.random.default_rng(1)
        X_tr = rng.normal(size=(80, 2)); y_tr = X_tr[:, 0] + rng.normal(0, 0.2, size=80)
        X_va = rng.normal(size=(40, 2)); y_va = rng.normal(0, 2.0, size=40)  # pure noise val -> immediate plateau
        gb = mod.GradientBoostingScratch(n_estimators=100, learning_rate=0.2, loss="mse").fit(X_tr, y_tr, X_va, y_va, patience=5)
        self.assertLess(len(gb.stumps_), 50)

if __name__ == "__main__":
    unittest.main()
