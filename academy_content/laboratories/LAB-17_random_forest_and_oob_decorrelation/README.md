# LAB-17: Random Forest, Feature Subsampling & OOB Decorrelation

**Topics:** M032, M033, X045 | **Compute Tier:** `cpu_only`

## Objectives
- Implement a regression CART decision tree with `max_features` random feature subsampling at each split.
- Train a bagged Random Forest and compute exact Out-of-Bag (OOB) MSE without a separate validation split.
- Measure how feature subsampling lowers pairwise tree prediction correlation and ensemble variance.

## Tasks
1. Complete `RegTree` and `RandomForestRegressorScratch` in `starter.py`.
2. Compute `oob_mse_` using only trees that excluded sample $i$ from their bootstrap sample.
3. Implement `mean_pairwise_tree_corr(forest, X)`.

## Verification
```bash
python3 -m unittest test_lab.py -v
LAB_TEST_TARGET=starter python3 -m unittest test_lab.py
```

## Extension Challenges
- Implement permutation feature importance on the OOB predictions.
