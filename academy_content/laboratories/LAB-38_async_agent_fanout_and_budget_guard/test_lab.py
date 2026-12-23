"""Automated unit tests for LAB-38."""
import asyncio, importlib, os, unittest
from data_generator import generate_tool_specs

TARGET = os.environ.get("LAB_TEST_TARGET", "reference_solution")
mod = importlib.import_module(TARGET)

class TestLab38(unittest.TestCase):
    def test_semaphore_bounds_concurrency_and_handles_timeout(self):
        specs = generate_tool_specs()
        budget = mod.BudgetGuard(max_usd=1.0)
        out = asyncio.run(mod.bounded_async_fanout(specs, max_concurrency=2, timeout_s=0.08, budget=budget))
        self.assertLessEqual(out["peak_concurrency"], 2)
        by_id = {r["id"]: r["status"] for r in out["results"]}
        self.assertEqual(by_id["t1"], "ok")
        self.assertEqual(by_id["t3"], "timeout")

    def test_budget_breaker_blocks_excess_calls(self):
        specs = generate_tool_specs()
        budget = mod.BudgetGuard(max_usd=0.02)
        out = asyncio.run(mod.bounded_async_fanout(specs, max_concurrency=4, timeout_s=0.5, budget=budget))
        blocked = [r for r in out["results"] if r["status"] == "budget_blocked"]
        self.assertEqual(len(blocked), 2)
        self.assertAlmostEqual(out["spent_usd"], 0.02, places=6)

if __name__ == "__main__":
    unittest.main()
