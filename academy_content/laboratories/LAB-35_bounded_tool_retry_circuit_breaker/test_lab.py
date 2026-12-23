"""Automated unit tests for LAB-35."""
import importlib, os, unittest
from data_generator import MockFlakyTool, PermanentToolError, TransientToolError

TARGET = os.environ.get("LAB_TEST_TARGET", "reference_solution")
mod = importlib.import_module(TARGET)

class TestLab35(unittest.TestCase):
    def test_retries_transient_then_succeeds_with_same_idempotency_key(self):
        tool = MockFlakyTool([TransientToolError("503"), TransientToolError("429"), {"ok": True}])
        runner = mod.ResilientToolRunner(max_retries=2, breaker_threshold=5)
        res = runner.execute(tool, {"q": "test"}, idempotency_key="idem-123")
        self.assertEqual(res, {"ok": True})
        self.assertEqual(len(tool.calls), 3)
        self.assertTrue(all(k == "idem-123" for _, k in tool.calls))

    def test_permanent_error_never_retried(self):
        tool = MockFlakyTool([PermanentToolError("400 bad schema")])
        runner = mod.ResilientToolRunner(max_retries=3)
        with self.assertRaises(PermanentToolError):
            runner.execute(tool, {}, idempotency_key="idem-perm")
        self.assertEqual(len(tool.calls), 1)

    def test_circuit_breaker_trips_at_threshold(self):
        tool = MockFlakyTool([TransientToolError("503")] * 5)
        runner = mod.ResilientToolRunner(max_retries=4, breaker_threshold=3)
        with self.assertRaises(TransientToolError):
            runner.execute(tool, {}, idempotency_key="idem-trip")
        self.assertTrue(runner.breaker_open)
        self.assertEqual(len(tool.calls), 3)

if __name__ == "__main__":
    unittest.main()
