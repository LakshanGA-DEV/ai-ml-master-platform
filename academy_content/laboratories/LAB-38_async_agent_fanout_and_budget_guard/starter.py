"""Starter code for LAB-38: Async Agent Fan-Out & Budget Guard."""
from __future__ import annotations

class BudgetExceededError(RuntimeError):
    pass

class BudgetGuard:
    def __init__(self, max_usd: float):
        self.max_usd = max_usd
        self.spent_usd = 0.0

    def charge(self, amount_usd: float) -> None:
        raise NotImplementedError("Implement BudgetGuard.charge")

async def bounded_async_fanout(tool_specs: list[dict], max_concurrency: int, timeout_s: float, budget: BudgetGuard) -> dict:
    raise NotImplementedError("Implement bounded_async_fanout")
