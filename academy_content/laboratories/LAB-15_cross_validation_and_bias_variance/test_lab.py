"""Automated unit tests for LAB-15."""
import importlib, os, unittest
import numpy as np
from data_generator import generate_lab15_groups

TARGET = os.environ.get("LAB_TEST_TARGET", "reference_solution")
mod = importlib.import_module(TARGET)


class TestLab15(unittest.TestCase):
    def test_group_kfold_zero_group_overlap(self):
        groups = generate_lab15_groups(n_groups=10, rows_per_group=5)
        splits = mod.group_kfold_indices(groups, n_splits=5)
        self.assertEqual(len(splits), 5)
        seen_val = set()
        for tr, va in splits:
            self.assertEqual(len(set(groups[tr]) & set(groups[va])), 0)
            seen_val.update(va.tolist())
        self.assertEqual(len(seen_val), len(groups))

    def test_rolling_origin_strict_embargo_and_expanding_train(self):
        splits = mod.rolling_origin_splits(n_steps=60, n_splits=4, val_size=8, embargo=3)
        self.assertEqual(len(splits), 4)
        prev_len = 0
        for tr, va in splits:
            self.assertGreater(len(tr), prev_len)
            self.assertEqual(len(va), 8)
            self.assertGreaterEqual(int(va[0]) - int(tr[-1]), 4)  # embargo=3 means gap of 3 indices between
            prev_len = len(tr)

    def test_exact_bias_variance_mse_identity(self):
        rng = np.random.default_rng(42)
        y_true = np.array([1.0, 2.0, 3.0, 4.0])
        preds = y_true[None, :] + 0.5 + rng.normal(0.0, 1.2, size=(500, 4))
        b2, v, mse = mod.empirical_bias_variance(preds, y_true)
        self.assertAlmostEqual(b2 + v, mse, places=10)
        self.assertGreater(b2, 0.1)
        self.assertGreater(v, 1.0)


if __name__ == "__main__":
    unittest.main()
