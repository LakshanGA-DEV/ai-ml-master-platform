# LAB-02: Leakage-Free Tabular & Temporal Feature Pipelines

**Topics Covered:** `E015` (Pandas Data Manipulation & Feature Engineering), `M023` (Data Leakage & Temporal Validation)
**Compute Tier:** CPU-only (`pandas`, `numpy`)

## Learning Objectives
1. Enforce strict temporal cutoffs without shuffling future observations into training folds.
2. Fit median imputation and z-score scaling parameters strictly on training data and apply them unchanged to evaluation splits.
3. Implement leave-one-out Empirical-Bayes target encoding on training rows so no row's own label leaks into its own encoded feature.
4. Compute strictly past-only entity rolling averages using sorted `shift(1)` windows.

## Files
- `data_generator.py`: Deterministic synthetic panel dataset with timestamps, missing numeric values, unseen test categories, and binary targets.
- `starter.py`: Stub functions for you to implement.
- `reference_solution.py`: Verified reference implementation.
- `test_lab.py`: Automated unit tests checking leakage invariance, unseen-category fallback, and temporal causality.

## How to Run Tests
```bash
# Test your starter.py implementation
LAB_TEST_TARGET=starter python3 -m unittest test_lab.py -v

# Verify reference solution
python3 -m unittest test_lab.py -v
```
