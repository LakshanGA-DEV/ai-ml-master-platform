# LAB-12: Inference Contract, PSI/KS Drift Monitor & Rollback Pointer

**Topics:** E041, E046, E063, E064 | **Compute Tier:** `cpu_only`

## Objectives
- Enforce strict inference input validation (dimension, finiteness, bounds) before scoring.
- Compute Population Stability Index (PSI) and two-sample KS statistic to detect covariate shift.
- Implement deterministic rollback pointer selection to the latest verified healthy model version.

## Tasks
1. Implement `validate_feature_vector(x, expected_dim, bounds)` in `starter.py`.
2. Implement `compute_psi(baseline, current, n_bins=10)` and `compute_ks_stat(baseline, current)`.
3. Implement `select_rollback_version(registry_entries, active_version)`.

## Verification
```bash
python3 -m unittest test_lab.py -v
LAB_TEST_TARGET=starter python3 -m unittest test_lab.py
```

## Extension Challenges
- Combine PSI > 0.25 with a cooldown window before alerting to avoid flapping alerts.
