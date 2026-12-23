# LAB-39: HITL Risk-Tiered Policy Gate & Immutable SQLite Audit Trail

**Topics:** A055, A065, E042 | **Compute Tier:** `cpu_only`

## Objectives
- Enforce deterministic risk-tiered approval policies (`read_only` -> auto-allow, `reversible_write` -> logged allow, `irreversible_external` -> explicit human approval required).
- Fail closed (`deny`) when human approval times out or is absent.
- Record every authorization decision in an append-only SQLite audit log with chained SHA-256 hashes.

## Tasks
1. Complete `PolicyGate` (`evaluate_action`, `verify_audit_chain`) in `starter.py`.

## Verification
```bash
python3 -m unittest test_lab.py -v
LAB_TEST_TARGET=starter python3 -m unittest test_lab.py
```

## Extension Challenges
- Add role-based approver verification so only designated reviewers can approve `irreversible_external` actions.
