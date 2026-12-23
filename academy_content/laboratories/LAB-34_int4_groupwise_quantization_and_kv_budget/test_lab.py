"""Automated unit tests for LAB-34."""
import importlib, os, unittest
import numpy as np
from data_generator import generate_outlier_weights

TARGET = os.environ.get("LAB_TEST_TARGET", "reference_solution")
mod = importlib.import_module(TARGET)

class TestLab34(unittest.TestCase):
    def test_groupwise_int4_beats_per_tensor_on_outliers(self):
        W = generate_outlier_weights()
        mse_pt = float(np.mean((W - mod.quantize_per_tensor_int4(W)) ** 2))
        mse_gw = float(np.mean((W - mod.quantize_groupwise_int4(W, group_size=16)) ** 2))
        self.assertLess(mse_gw, mse_pt * 0.25)

    def test_mha_vs_gqa_kv_cache_exact(self):
        mha = mod.kv_cache_bytes(32, 32, 128, 2048, 1, 2)
        gqa = mod.kv_cache_bytes(32, 8, 128, 2048, 1, 2)
        self.assertEqual(mha, 1024 * 1024 * 1024)  # 1 GB exact
        self.assertEqual(mha // gqa, 4)

if __name__ == "__main__":
    unittest.main()
