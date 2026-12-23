"""Automated unit tests for LAB-12."""
import importlib, os, unittest
import numpy as np
from data_generator import generate_lab12_streams

TARGET = os.environ.get("LAB_TEST_TARGET", "reference_solution")
mod = importlib.import_module(TARGET)

class TestLab12(unittest.TestCase):
    def test_contract_rejects_nan_and_wrong_dim(self):
        ok = mod.validate_feature_vector([1.0, -2.0, 3.0], expected_dim=3)
        self.assertEqual(ok.shape, (3,))
        with self.assertRaises(ValueError):
            mod.validate_feature_vector([1.0, np.nan, 3.0], expected_dim=3)
        with self.assertRaises(ValueError):
            mod.validate_feature_vector([1.0, 2.0], expected_dim=3)
        with self.assertRaises(ValueError):
            mod.validate_feature_vector([1.0, np.inf, 3.0], expected_dim=3)

    def test_psi_detects_shift_and_ignores_stable(self):
        base, stable, drifted = generate_lab12_streams(42)
        psi_stable = mod.compute_psi(base, stable)
        psi_drifted = mod.compute_psi(base, drifted)
        self.assertLess(psi_stable, 0.05)
        self.assertGreater(psi_drifted, 0.25)

    def test_rollback_selects_prior_verified_version(self):
        reg = [
            {"version": "v1.0", "deployed_order": 1, "verified": True, "status": "retired"},
            {"version": "v1.1", "deployed_order": 2, "verified": True, "status": "retired"},
            {"version": "v1.2", "deployed_order": 3, "verified": False, "status": "corrupted"},
            {"version": "v1.3", "deployed_order": 4, "verified": True, "status": "active"},
        ]
        self.assertEqual(mod.select_rollback_version(reg, active_version="v1.3"), "v1.1")

if __name__ == "__main__":
    unittest.main()
