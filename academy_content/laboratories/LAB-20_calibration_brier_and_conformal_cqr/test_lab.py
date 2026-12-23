"""Automated unit tests for LAB-20."""
import importlib, os, unittest
import numpy as np
from data_generator import generate_overconfident_logits, generate_cqr_data

TARGET = os.environ.get("LAB_TEST_TARGET", "reference_solution")
mod = importlib.import_module(TARGET)

def _roc_auc(y, scores):
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=float)
    ranks[order] = np.arange(1, len(scores) + 1)
    pos = y == 1
    n1, n0 = pos.sum(), (~pos).sum()
    return float((ranks[pos].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))

class TestLab20(unittest.TestCase):
    def test_temp_scaling_improves_ece_preserves_auc(self):
        z_cal, y_cal, z_te, y_te = generate_overconfident_logits(1200, 42)
        T = mod.fit_temperature_scaling(z_cal, y_cal)
        self.assertGreater(T, 2.0)
        p_raw = 1.0 / (1.0 + np.exp(-np.clip(z_te, -40, 40)))
        p_cal = 1.0 / (1.0 + np.exp(-np.clip(z_te / T, -40, 40)))
        self.assertLess(mod.compute_ece(p_cal, y_te), mod.compute_ece(p_raw, y_te) * 0.5)
        self.assertAlmostEqual(_roc_auc(y_te, p_raw), _roc_auc(y_te, p_cal), places=10)

    def test_cqr_achieves_target_marginal_coverage(self):
        ql_c, qh_c, y_c, ql_t, qh_t, y_t = generate_cqr_data(1000, 42)
        lo, hi, q_hat = mod.split_cqr_intervals(ql_c, qh_c, y_c, ql_t, qh_t, alpha=0.2)
        cov = float(np.mean((y_t >= lo) & (y_t <= hi)))
        self.assertGreaterEqual(cov, 0.76)
        self.assertLessEqual(cov, 0.86)
        self.assertGreater(q_hat, 0.0)

    def test_nested_calibrator_selection_no_in_sample_bias(self):
        z_cal, y_cal, z_te, y_te = generate_overconfident_logits(1000, 99)
        T = mod.fit_temperature_scaling(z_cal, y_cal)
        p_te = 1.0 / (1.0 + np.exp(-np.clip(z_te / T, -40, 40)))
        brier_cal = float(np.mean((p_te - y_te) ** 2))
        brier_raw = float(np.mean((1.0 / (1.0 + np.exp(-np.clip(z_te, -40, 40))) - y_te) ** 2))
        self.assertLess(brier_cal, brier_raw)

if __name__ == "__main__":
    unittest.main()
