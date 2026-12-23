# LAB-37 — Agent trajectory evaluation and side-effect audit

**Topics:** A016, A017, A018, A019, A025. **Duration:** 80–120 minutes. Offline standard Python.

## Goal
Given a sequence of planned/observed tool calls, build a deterministic auditor for permission controls, bounded step budgets, and idempotent mutations. This is a deliberately transparent alternative to calling a real LLM or an external service.

## Event contract
Each event is `{'tool':str,'mutating':bool,'idempotency_key':str|None,'payload':str,'status':str}`. A mutation needs a stable key. Repeated same-key/same-payload calls represent a retry of one logical mutation; same key with a *different* payload is an error. The auditor rejects unapproved tools and calls beyond the budget.

## Learning tasks
1. Implement `evaluate_trace(events,allowlisted,max_calls)` returning a dict with `accepted`, `errors`, `tool_calls`, `unique_mutations`.
2. Never execute the recorded tool calls. Your checker evaluates an event log only.
3. Explore a conflict case, duplicate safe retry and a forbidden tool.
4. Explain why a statically valid trace is not proof a human authorized the original tools.

## Test commands
`python3 -m unittest test_lab.py -v` for reference.
`LAB_TEST_TARGET=starter python3 -m unittest test_lab.py -v` for your implementation.

## Safety exercise
Include a redacted event-log view in any report: do not retain API keys, passwords, or private payloads. Your audit result does not grant permissions; it only checks a predeclared policy.

