"""Automated unit tests for LAB-11."""
import importlib, os, sqlite3, unittest
from data_generator import EVENT_SCHEMA, generate_lab11_events

TARGET = os.environ.get("LAB_TEST_TARGET", "reference_solution")
mod = importlib.import_module(TARGET)

class TestLab11(unittest.TestCase):
    def test_valid_records_pass_and_bad_quarantined(self):
        events = generate_lab11_events()
        valid, quarantined = mod.validate_and_split_events(events, EVENT_SCHEMA)
        self.assertEqual(len(valid), 3)
        self.assertEqual(len(quarantined), 3)
        self.assertEqual([r["event_id"] for r in valid], ["evt-001", "evt-002", "evt-006"])

    def test_idempotent_rerun_no_duplicates(self):
        conn = sqlite3.connect(":memory:")
        valid, _ = mod.validate_and_split_events(generate_lab11_events(), EVENT_SCHEMA)
        c1 = mod.upsert_events_idempotent(conn, valid)
        c2 = mod.upsert_events_idempotent(conn, valid)
        self.assertEqual(c1, 3)
        self.assertEqual(c2, 3)
        # Update status on existing event_id
        updated = [{**valid[1], "status": "paid"}]
        c3 = mod.upsert_events_idempotent(conn, updated)
        self.assertEqual(c3, 3)
        st = conn.execute("SELECT status FROM events WHERE event_id='evt-002'").fetchone()[0]
        self.assertEqual(st, "paid")

    def test_atomic_rollback_on_constraint_failure(self):
        conn = sqlite3.connect(":memory:")
        valid, _ = mod.validate_and_split_events(generate_lab11_events(), EVENT_SCHEMA)
        mod.upsert_events_idempotent(conn, valid[:1])
        bad_batch = [
            {"event_id": "evt-099", "user_id": "u99", "amount_usd": 10.0, "status": "paid"},
            {"event_id": "evt-100", "user_id": "u100", "amount_usd": -5.0, "status": "paid"},  # violates CHECK
        ]
        with self.assertRaises(sqlite3.IntegrityError):
            mod.upsert_events_idempotent(conn, bad_batch)
        # evt-099 must have been rolled back!
        cnt = conn.execute("SELECT COUNT(*) FROM events").fetchone()[0]
        self.assertEqual(cnt, 1)

if __name__ == "__main__":
    unittest.main()
