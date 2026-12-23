"""Automated unit tests for LAB-03."""
import importlib, os, unittest
from data_generator import create_lab03_db

TARGET = os.environ.get("LAB_TEST_TARGET", "reference_solution")
mod = importlib.import_module(TARGET)


class TestLab03(unittest.TestCase):
    def setUp(self):
        self.conn = create_lab03_db()

    def tearDown(self):
        self.conn.close()

    def test_paid_totals_preserves_unmatched_users(self):
        got = mod.paid_totals_per_user(self.conn)
        self.assertEqual(got, [("U1", 160.0), ("U2", 40.0), ("U3", 15.0), ("U4", 0.0)])

    def test_past_only_rolling_excludes_current_row(self):
        got = mod.past_only_rolling_avg_paid(self.conn, window=2)
        u1 = [(d, v) for u, d, v in got if u == "U1"]
        self.assertEqual(u1, [(1, None), (2, 10.0), (3, 15.0), (4, 25.0)])

    def test_non_pro_includes_null_tier(self):
        self.assertEqual(mod.non_pro_users_including_null(self.conn), ["U2", "U3"])


if __name__ == "__main__":
    unittest.main()
