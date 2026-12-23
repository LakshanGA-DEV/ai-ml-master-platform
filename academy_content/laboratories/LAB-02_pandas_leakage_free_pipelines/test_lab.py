"""Automated unit tests for LAB-02."""
import importlib
import os
import unittest
import numpy as np
import pandas as pd
from data_generator import generate_lab02_data

TARGET = os.environ.get("LAB_TEST_TARGET", "reference_solution")
mod = importlib.import_module(TARGET)


class TestLab02(unittest.TestCase):
    def setUp(self):
        self.df = generate_lab02_data(42)

    def test_temporal_split_strict_cutoff(self):
        tr, te = mod.temporal_group_split(self.df, "event_date", "2025-01-08")
        self.assertTrue((tr["event_date"] < pd.Timestamp("2025-01-08")).all())
        self.assertTrue((te["event_date"] >= pd.Timestamp("2025-01-08")).all())
        self.assertEqual(len(tr) + len(te), len(self.df))

    def test_imputer_scaler_test_mutation_invariance(self):
        tr, te = mod.temporal_group_split(self.df, "event_date", "2025-01-08")
        cols = ["usage_score", "monthly_spend", "const_feature"]
        tr1, te1, stats1 = mod.fit_transform_imputer_scaler(tr, te, cols)
        self.assertFalse(tr1[cols].isna().any().any())
        self.assertFalse(te1[cols].isna().any().any())
        # Mutating test split must have zero effect on train transform or fitted stats
        te_mut = te.copy()
        te_mut["usage_score"] = 99999.0
        tr2, _, stats2 = mod.fit_transform_imputer_scaler(tr, te_mut, cols)
        np.testing.assert_allclose(tr1[cols].to_numpy(), tr2[cols].to_numpy(), atol=1e-12)
        self.assertEqual(stats1, stats2)
        # Constant feature must not produce NaN/inf
        np.testing.assert_allclose(tr1["const_feature"].to_numpy(), 0.0, atol=1e-12)

    def test_target_encode_no_self_leakage_and_unseen_fallback(self):
        tr, te = mod.temporal_group_split(self.df, "event_date", "2025-01-08")
        enc_tr1, enc_te = mod.leakage_free_target_encode(tr, te, "plan_tier", "churned", m=10.0)
        # Flip row 0's label and confirm row 0's own encoded value does not change
        tr_flip = tr.copy()
        tr_flip.loc[0, "churned"] = 1 - tr_flip.loc[0, "churned"]
        enc_tr2, _ = mod.leakage_free_target_encode(tr_flip, te, "plan_tier", "churned", m=10.0)
        self.assertAlmostEqual(enc_tr1[0], enc_tr2[0], places=12)
        # Unseen category must map exactly to global train prior
        unseen_mask = te["plan_tier"] == "vip_unseen"
        self.assertTrue(unseen_mask.any())
        np.testing.assert_allclose(enc_te[unseen_mask], tr["churned"].mean(), atol=1e-12)

    def test_rolling_past_only_excludes_current_row(self):
        small = pd.DataFrame(
            {
                "entity_id": ["A", "A", "A", "A"],
                "event_date": pd.date_range("2025-01-01", periods=4, freq="D"),
                "val": [10.0, 20.0, 30.0, 1000.0],
            }
        )
        out = mod.rolling_past_only_mean(small, "entity_id", "event_date", "val", window=2)
        self.assertTrue(np.isnan(out.iloc[0]))
        np.testing.assert_allclose(out.iloc[1:].to_numpy(), [10.0, 15.0, 25.0], atol=1e-12)


if __name__ == "__main__":
    unittest.main()
