# LAB-15: Grouped & Rolling-Origin Cross-Validation + Bias-Variance Decomposition

**Topics Covered:** `M012` (Generalization & Bias-Variance), `M024` (Dataset Splitting & CV), `X055` (MSE Decomposition)
**Compute Tier:** CPU-only (`numpy`)

## Learning Objectives
1. Implement deterministic `group_kfold_indices` guaranteeing zero group overlap between train and validation folds.
2. Implement `rolling_origin_splits` with an explicit embargo gap so multi-horizon targets never leak across splits.
3. Compute exact empirical $\text{Bias}^2$, $\text{Variance}$, and $\text{Total MSE}$ across repeated model predictions.

## How to Run Tests
```bash
LAB_TEST_TARGET=starter python3 -m unittest test_lab.py -v
python3 -m unittest test_lab.py -v
```

## Prerequisite Topic Identifiers
`M012`, `M024`, `X055`

## Guided Conceptual Explanation
Random row-level K-fold splits leak entity identity on grouped datasets and future observations on time series. `GroupKFold` isolates all rows of each entity into one fold, while `rolling_origin_splits` enforces chronological order plus an embargo gap for multi-horizon targets. Empirical bias-variance decomposition verifies $\text{MSE} = \text{Bias}^2 + \text{Var}$ numerically across repeated model fits.

## Expected Outputs & Verification
- `group_kfold_indices` produces 5 folds with `0` shared groups between train and val and 100% validation coverage.
- `rolling_origin_splits(60, 4, 8, embargo=3)` expands train size strictly while enforcing gap `>= 4` indices.
- `empirical_bias_variance` satisfies `bias2 + var == mse` to `1e-10`.

## Additional Exercises & Debugging Challenges
1. Fit polynomial degrees 1, 3, and 10 across 100 noisy datasets and plot `bias2` vs `var` using `empirical_bias_variance`.
2. Extend `group_kfold_indices` to balance total row counts greedily when group sizes are uneven.
3. Debugging challenge: verify what happens if `embargo=0` is used on a 7-day-ahead forecasting target.
