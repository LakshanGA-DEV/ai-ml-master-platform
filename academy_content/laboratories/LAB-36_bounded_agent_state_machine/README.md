# LAB-36 — Bounded, Typed Agent State Machine
**Topics:** A001, A002, A005, A012, A013, A014 | **Compute:** CPU only | **Duration:** 80 minutes

## Objective
Build a deterministic tool-execution controller. A model may *propose* tool calls, but trusted host code must validate allowed tools, required string arguments, explicit write approvals, and step budgets.

## Starter tasks
1. Implement `run(plan,tools,max_steps=3,approvals=())` returning `{'status':..., 'events':[...]}`.
2. Tool registry values are `(callable, is_write)`; proposed actions are dictionaries with `tool` and `args` (only a `query` string for these labs).
3. Reject unknown or malformed calls before invocation. Never execute a write tool without prior approval by tool name.
4. Stop after `max_steps` accepted proposals; append an explicit `budget_exhausted` result when additional actions remain.
5. Catch tool exceptions, record a safe error category (not secret-rich exception messages), then stop as `tool_failed`.
6. Run `python3 -m unittest test_lab.py -v`. The starter fails intentionally.

## Safety note
This lab runs only deterministic Python callables supplied in its own test suite. It does **not** use an LLM, external API, shell runner or real-world write permissions.

## Extensions
Add per-tool budgets, stable request IDs, and an idempotency ledger for explicitly authorized write actions. Test cancellation and restart recovery.
