"""Reference solution for LAB-38: Async Agent Fan-Out & Budget Guard."""
from __future__ import annotations
import asyncio

class BudgetExceededError(RuntimeError):
    pass

class BudgetGuard:
    def __init__(self, max_usd: float):
        self.max_usd = float(max_usd)
        self.spent_usd = 0.0

    def charge(self, amount_usd: float) -> None:
        if self.spent_usd + amount_usd > self.max_usd + 1e-12:
            raise BudgetExceededError(f"Budget ceiling {self.max_usd} exceeded")
        self.spent_usd += amount_usd

async def bounded_async_fanout(tool_specs: list[dict], max_concurrency: int, timeout_s: float, budget: BudgetGuard) -> dict:
    sem = asyncio.Semaphore(max_concurrency)
    active, peak_active = 0, 0

    async def run_one(spec: dict) -> dict:
        nonlocal active, peak_active
        try:
            budget.charge(spec["cost"])
        except BudgetExceededError as exc:
            return {"id": spec["id"], "status": "budget_blocked", "error": str(exc)}
        async with sem:
            active += 1
            peak_active = max(peak_active, active)
            try:
                await asyncio.wait_for(asyncio.sleep(spec["delay"]), timeout=timeout_s)
                return {"id": spec["id"], "status": "ok", "value": spec["result"]}
            except asyncio.TimeoutError:
                return {"id": spec["id"], "status": "timeout"}
            finally:
                active -= 1

    results = await asyncio.gather(*(run_one(s) for s in tool_specs))
    return {"results": results, "peak_concurrency": peak_active, "spent_usd": round(budget.spent_usd, 6)}
