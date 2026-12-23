# LAB-10: Numerical Conditioning, Cholesky Log-Det & Finite-Difference Gradcheck

**Topics Covered:** `X077` (Conditioning), `X078` (Floating-Point Precision), `X079` (Numerical Differentiation), `X080` (Cholesky/QR)
**Compute Tier:** CPU-only (`numpy`)

## Learning Objectives
1. Compute $\log\det(A)$ stably via Cholesky factorization without overflowing `det(A)`.
2. Implement a `float64` central finite-difference `gradcheck` utility for scalar functions of vector inputs.
3. Solve ill-conditioned least squares stably via QR decomposition without squaring $\kappa(X)$.

## How to Run Tests
```bash
LAB_TEST_TARGET=starter python3 -m unittest test_lab.py -v
python3 -m unittest test_lab.py -v
```

## Prerequisite Topic Identifiers
`X077`, `X078`, `X079`, `X080`

## Guided Conceptual Explanation
Directly calling `np.log(np.linalg.det(A))` overflows `float64` on large covariance matrices, whereas Cholesky `2 * sum(log(diag(L)))` stays strictly in log-space. Solving OLS via reduced QR operates at condition number $\kappa(X)$ instead of squaring it to $\kappa(X)^2$ in normal equations. Central finite differences in `float64` with $h \approx 10^{-6}$ achieve $O(h^2)$ accuracy for verifying custom analytic gradients.

## Expected Outputs & Verification
- `stable_spd_logdet(100 * I_500)` returns finite `500 * ln(100) = 2302.585...` (where `det` overflows to `inf`).
- `solve_ols_qr` matches `np.linalg.lstsq` on the ill-conditioned Lauchli matrix (`eps=1e-7`).
- `central_finite_diff_grad` matches analytic gradient to `rtol=1e-7`.

## Additional Exercises & Debugging Challenges
1. Compare `solve_ols_qr` against explicit normal equations `np.linalg.solve(X.T @ X, X.T @ y)` on Lauchli `eps=1e-8`.
2. Sweep `eps` in `central_finite_diff_grad` from `1e-1` down to `1e-15` and locate the V-shaped rounding-vs-truncation optimum.
3. Debugging challenge: run `central_finite_diff_grad` in `float32` and observe precision collapse.
