"""Automated unit tests for LAB-25."""
import importlib, os, unittest
import numpy as np
from data_generator import generate_xor_blobs

TARGET = os.environ.get("LAB_TEST_TARGET", "reference_solution")
mod = importlib.import_module(TARGET)

class TestLab25(unittest.TestCase):
    def test_unbroadcast_reduces_bias_axis(self):
        g = np.ones((5, 3))
        out = mod.unbroadcast(g, (1, 3))
        self.assertEqual(out.shape, (1, 3))
        np.testing.assert_allclose(out, [[5.0, 5.0, 5.0]])

    def test_mlp_backward_matches_float64_gradcheck(self):
        rng = np.random.default_rng(7)
        X = rng.normal(size=(4, 3))
        W1 = rng.normal(0.5, 0.3, size=(3, 5))
        b1 = rng.normal(0.2, 0.1, size=(1, 5))
        W2 = rng.normal(0.5, 0.3, size=(5, 1))

        tX, tW1, tb1, tW2 = mod.Tensor(X), mod.Tensor(W1), mod.Tensor(b1), mod.Tensor(W2)
        loss = (((tX @ tW1) + tb1).relu() @ tW2).sum()
        loss.backward()

        num_W1 = mod.central_diff_gradcheck(lambda w: float(np.sum(np.maximum(0.0, X @ w + b1) @ W2)), W1)
        num_b1 = mod.central_diff_gradcheck(lambda b: float(np.sum(np.maximum(0.0, X @ W1 + b) @ W2)), b1)
        np.testing.assert_allclose(tW1.grad, num_W1, atol=1e-6, rtol=1e-5)
        np.testing.assert_allclose(tb1.grad, num_b1, atol=1e-6, rtol=1e-5)

    def test_xor_loss_decreases_with_gd(self):
        X, y = generate_xor_blobs(40, 42)
        rng = np.random.default_rng(1)
        W1 = mod.Tensor(rng.normal(0, 0.5, (2, 8)))
        b1 = mod.Tensor(np.zeros((1, 8)))
        W2 = mod.Tensor(rng.normal(0, 0.5, (8, 1)))
        losses = []
        for _ in range(30):
            for p in (W1, b1, W2): p.grad = np.zeros_like(p.data)
            pred = ((mod.Tensor(X) @ W1) + b1).relu() @ W2
            diff = pred + mod.Tensor(-y)
            loss = (diff * diff).sum()
            loss.backward()
            losses.append(float(loss.data))
            for p in (W1, b1, W2): p.data -= 0.002 * p.grad
        self.assertLess(losses[-1], losses[0] * 0.6)

if __name__ == "__main__":
    unittest.main()
