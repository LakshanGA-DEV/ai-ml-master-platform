"""Automated unit tests for LAB-29."""
import importlib, os, unittest
import numpy as np
from data_generator import generate_lab29_data

TARGET = os.environ.get("LAB_TEST_TARGET", "reference_solution")
mod = importlib.import_module(TARGET)

class TestLab29(unittest.TestCase):
    def test_attention_shapes_and_row_sums(self):
        Q, K, V = generate_lab29_data(6, 8, 10)
        out, w = mod.scaled_dot_product_attention(Q, K, V, causal=False)
        self.assertEqual(out.shape, (6, 10))
        self.assertEqual(w.shape, (6, 6))
        np.testing.assert_allclose(np.sum(w, axis=-1), np.ones(6), atol=1e-10)

    def test_causal_mask_blocks_future_leakage(self):
        Q, K, V = generate_lab29_data(6, 8, 10)
        out1, w = mod.scaled_dot_product_attention(Q, K, V, causal=True)
        upper = np.triu(w, k=1)
        np.testing.assert_allclose(upper, 0.0, atol=1e-12)
        # Mutating future token V[5] must not alter outputs 0..4
        V_mut = V.copy()
        V_mut[5] += 999.0
        out2, _ = mod.scaled_dot_product_attention(Q, K, V_mut, causal=True)
        np.testing.assert_allclose(out1[:5], out2[:5], atol=1e-12)

if __name__ == "__main__":
    unittest.main()
