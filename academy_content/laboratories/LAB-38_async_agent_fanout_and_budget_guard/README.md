# LAB-38: Async Agent Fan-Out, Per-Tool Timeouts & Hard Budget Guard

**Topics:** A056, A061 | **Compute Tier:** `cpu_only`

## Objectives
- Limit concurrent async tool calls with `asyncio.Semaphore` and enforce per-call `asyncio.wait_for` timeouts.
- Enforce a hard session token/dollar budget breaker that stops further tool/model invocations once ceiling is reached.

## Tasks
1. Complete `BudgetGuard` and `bounded_async_fanout(tasks, max_concurrency, timeout_s, budget)` in `starter.py`.

## Verification
```bash
python3 -m unittest test_lab.py -v
LAB_TEST_TARGET=starter python3 -m unittest test_lab.py
```

## Extension Challenges
- Add tiered model routing (cheap vs. frontier) inside `BudgetGuard` based on remaining budget ratio.
