# LAB-35: Agentic Tool Fault-Tolerance — Bounded Retries, Idempotency & Circuit Breaker
- **Lab ID**: `LAB-35` | **Topics**: `A015`, `A012`, `E008` | **Compute**: `cpu_only` (~35 min)
- **Prerequisites**: `A012`, `A015`, `E008`

## Objectives
1. Differentiate transient errors (`TransientToolError`) from permanent schema errors (`PermanentToolError`).
2. Enforce strict retry caps, deterministic full-jitter backoff ceilings, and idempotency-key propagation.
3. Implement a circuit breaker that opens after `failure_threshold` consecutive transient failures.

## Extension Challenges
- Add a wall-clock SLO budget guard that aborts retries before exceeding `max_total_seconds`.
- Add half-open probe recovery after a cooldown window.
