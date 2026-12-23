"""Automated unit tests for LAB-17."""
import importlib, os, unittest
import numpy as np
from data_generator import generate_lab17_data

TARGET = os.environ.get("LAB_TEST_TARGET", "reference_solution")
mod = importlib.import_module(TARGET)

class TestLab17(unittest.TestCase):
    def test_rf_beats_single_tree_on_val_mse(self):
        X_tr, y_tr, X_va, y_va = generate_lab17_data()
        single = mod.RandomForestRegressorScratch(n_estimators=1, max_depth=6, max_features=None, seed=42).fit(X_tr, y_tr)
        rf = mod.RandomForestRegressorScratch(n_estimators=30, max_depth=6, max_features=3, seed=42).fit(X_tr, y_tr)
        mse_single = float(np.mean((y_va - single.predict(X_va)) ** 2))
        mse_rf = float(np.mean((y_va - rf.predict(X_va)) ** 2))
        self.assertLess(mse_rf, mse_single)

    def test_feature_subsampling_lowers_tree_correlation(self):
        X_tr, y_tr, X_va, _ = generate_lab17_data()
        bagged = mod.RandomForestRegressorScratch(n_estimators=20, max_depth=5, max_features=6, seed=7).fit(X_tr, y_tr)
        rf_sub = mod.RandomForestRegressorScratch(n_estimators=20, max_depth=5, max_features=2, seed=7).fit(X_tr, y_tr)
        c_bag = mod.mean_pairwise_tree_corr(bagged, X_va)
        c_sub = mod.mean_pairwise_tree_corr(rf_sub, X_va)
        self.assertLess(c_sub, c_bag)

    def test_oob_matches_holdout_within_tolerance(self):
        X_tr, y_tr, X_va, y_va = generate_lab17_data()
        rf = mod.RandomForestRegressorScratch(n_estimators=30, max_depth=6, max_features=3, seed=42).fit(X_tr, y_tr)
        val_mse = float(np.mean((y_va - rf.predict(X_va)) ** 2))
        self.assertIsNotNone(rf.oob_mse_)
        self.assertLess(abs(rf.oob_mse_ - val_mse), 4.0)

if __name__ == "__main__":
    unittest.main()
