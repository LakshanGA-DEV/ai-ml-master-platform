# LAB-03: SQL Analytics, Joins & Causal Window Functions

**Topics Covered:** `E028` (Relational Concepts), `E029` (SQL Filtering), `E030` (JOIN, GROUP BY & Window Functions), `E033` (SQLite Fundamentals)
**Compute Tier:** CPU-only (`sqlite3` stdlib)

## Learning Objectives
1. Enforce foreign-key integrity and build clean relational tables in SQLite.
2. Write `LEFT JOIN` queries without accidentally converting them to `INNER JOIN` via `WHERE`.
3. Compute strictly past-only rolling averages using SQL window frames (`ROWS BETWEEN ... AND 1 PRECEDING`).
4. Detect and prevent join fan-out by pre-aggregating child tables before joining.

## How to Run Tests
```bash
LAB_TEST_TARGET=starter python3 -m unittest test_lab.py -v
python3 -m unittest test_lab.py -v
```

## Prerequisite Topic Identifiers
`E028`, `E029`, `E030`, `E033`

## Guided Conceptual Explanation
SQL executes clauses in strict logical order (`FROM` -> `WHERE` -> `GROUP BY` -> `HAVING` -> `SELECT` -> `ORDER BY`). Placing a right-table filter inside `WHERE` turns a `LEFT JOIN` into an `INNER JOIN`, dropping unmatched users. For causal time-series features, window frames MUST end at `1 PRECEDING` so the current observation never leaks into its own rolling average.

## Expected Outputs & Verification
- `paid_totals_per_user`: `[('U1', 160.0), ('U2', 40.0), ('U3', 15.0), ('U4', 0.0)]`
- `past_only_rolling_avg_paid` (U1, window=2): `[(1, None), (2, 10.0), (3, 15.0), (4, 25.0)]`
- `non_pro_users_including_null`: `['U2', 'U3']`

## Additional Exercises & Debugging Challenges
1. Modify the rolling window to `ROWS BETWEEN 2 PRECEDING AND CURRENT ROW` and observe the leakage failure in `test_lab.py`.
2. Add a query computing per-user paid order count and verify `U4` reports `0` (not omitted).
3. Debugging challenge: inspect why `WHERE tier != 'pro'` drops `U3` and explain SQL three-valued logic.
