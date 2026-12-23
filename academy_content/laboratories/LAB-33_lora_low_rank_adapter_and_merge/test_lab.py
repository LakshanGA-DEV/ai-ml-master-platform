"""Automated unit tests for LAB-33."""
import importlib, os, unittest
import numpy as np
from data_generator import generate_lab33_data

TARGET = os.environ.get("LAB_TEST_TARGET", "reference_solution")
mod = importlib.import_module(TARGET)

class TestLab33(unittest.TestCase):
    def test_zero_init_B_preserves_base_output(self):
        W0, X, _ = generate_lab33_data()
        layer = mod.LoRALinear(W0, rank=4, alpha=8.0, seed=42)
        np.testing.assert_allclose(layer.forward(X), X @ W0.T, atol=1e-12)

    def test_trainable_param_count_and_lossless_merge(self):
        W0, X, Y = generate_lab33_data(32, 24, 64, 42)
        layer = mod.LoRALinear(W0, rank=4, alpha=8.0, seed=42)
        self.assertEqual(layer.trainable_param_count(), 4 * (32 + 24))
        losses = [layer.step_mse(X, Y, lr=0.5) for _ in range(40)]
        self.assertLess(losses[-1], losses[0] * 0.2)
        W_merged = layer.merge_weights()
        np.testing.assert_allclose(layer.forward(X), X @ W_merged.T, atol=1e-10)

if __name__ == "__main__":
    unittest.main()
