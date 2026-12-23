"""Automated unit tests for LAB-10."""
import importlib, os, unittest
import numpy as np
from data_generator import generate_lauchli_problem

TARGET = os.environ.get("LAB_TEST_TARGET", "reference_solution")
mod = importlib.import_module(TARGET)


class TestLab10(unittest.TestCase):
    def test_stable_spd_logdet_no_overflow(self):
        # 500x500 diagonal matrix with entries 100.0 -> det = 100^500 overflows float64!
        A = 100.0 * np.eye(500)
        got = mod.stable_spd_logdet(A)
        self.assertTrue(np.isfinite(got))
        self.assertAlmostEqual(got, 500.0 * np.log(100.0), places=9)

    def test_qr_ols_beats_normal_equations_on_lauchli(self):
        X, y = generate_lauchli_problem(eps=1e-7)
        w_qr = mod.solve_ols_qr(X, y)
        w_ref, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        np.testing.assert_allclose(w_qr, w_ref, rtol=1e-5, atol=1e-6)

    def test_central_gradcheck_matches_analytic(self):
        A = np.array([[3.0, 1.0], [1.0, 4.0]])
        b = np.array([-2.0, 5.0])
        fn = lambda x: float(0.5 * x @ (A @ x) + b @ x + np.sum(np.sin(x)))
        analytic = lambda x: A @ x + b + np.cos(x)
        x0 = np.array([1.2, -0.7])
        num = mod.central_finite_diff_grad(fn, x0, eps=1e-6)
        np.testing.assert_allclose(num, analytic(x0), rtol=1e-7, atol=1e-8)


if __name__ == "__main__":
    unittest.main()
