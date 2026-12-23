# LAB-14: Regularized Linear Regression — Ridge, Lasso & Elastic Net from Scratch

**Topics Covered:** `M025` (OLS), `M028` (Ridge), `M029` (Lasso), `M030` (Elastic Net)
**Compute Tier:** CPU-only (`numpy`)

## Learning Objectives
1. Implement Ridge regression with an **unpenalized intercept** via Cholesky/linear solve.
2. Implement cyclic coordinate descent for Elastic Net (covering Lasso at $\alpha=1$ and Ridge at $\alpha=0$) using soft-thresholding.
3. Verify exact sparsity on irrelevant noise features under L1 regularization.

## How to Run Tests
```bash
LAB_TEST_TARGET=starter python3 -m unittest test_lab.py -v
python3 -m unittest test_lab.py -v
```

## Prerequisite Topic Identifiers
`M025`, `M028`, `M029`, `M030`

## Guided Conceptual Explanation
Penalizing the intercept $b$ makes linear predictions depend on the arbitrary origin of $y$; zeroing out entry $(0, 0)$ of the Ridge penalty matrix guarantees shift invariance. Cyclic coordinate descent with soft-thresholding solves non-differentiable L1/Elastic Net objectives cleanly, producing exact zero weights on irrelevant noise features.

## Expected Outputs & Verification
- Shifting `y` by `+1000` shifts Ridge `b` by `+1000` while leaving `w` unchanged to `1e-8`.
- Lasso (`l1_ratio=1.0`, `lam=0.25`) recovers the 3 true weights and zeroes out $\ge 6$ of 7 noise features.
- Elastic Net at `l1_ratio=0.0` matches closed-form Ridge to `1e-5`.

## Additional Exercises & Debugging Challenges
1. Add a duplicate correlated feature `X[:, 10] = X[:, 0] + 0.01 * noise` and compare Lasso (`l1_ratio=1.0`) vs Elastic Net (`l1_ratio=0.5`) weight stability.
2. Verify that setting `D[0, 0] = 1.0` in Ridge breaks `test_ridge_intercept_shift_invariance` immediately.
3. Debugging challenge: confirm what happens if `X` contains an all-zero constant column inside coordinate descent.
