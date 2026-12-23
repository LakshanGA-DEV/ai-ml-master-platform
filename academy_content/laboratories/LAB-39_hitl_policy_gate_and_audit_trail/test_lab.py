"""Automated unit tests for LAB-39."""
import importlib, os, sqlite3, unittest
from data_generator import generate_action_requests

TARGET = os.environ.get("LAB_TEST_TARGET", "reference_solution")
mod = importlib.import_module(TARGET)

class TestLab39(unittest.TestCase):
    def test_risk_tiers_and_fail_closed_timeout(self):
        conn = sqlite3.connect(":memory:")
        gate = mod.PolicyGate(conn)
        out = {r["action_id"]: gate.evaluate_action(r)["decision"] for r in generate_action_requests()}
        self.assertEqual(out["a1"], "allow")
        self.assertEqual(out["a2"], "allow")
        self.assertEqual(out["a3"], "allow")
        self.assertEqual(out["a4"], "deny")  # fail-closed on timeout!
        self.assertTrue(gate.verify_audit_chain())

    def test_tampering_breaks_audit_chain(self):
        conn = sqlite3.connect(":memory:")
        gate = mod.PolicyGate(conn)
        for r in generate_action_requests():
            gate.evaluate_action(r)
        conn.execute("UPDATE audit_log SET decision='allow' WHERE action_id='a4'")
        conn.commit()
        self.assertFalse(gate.verify_audit_chain())

if __name__ == "__main__":
    unittest.main()
