# LAB-07: Convex Optimization, Gradient Descent & Momentum

**Topics Covered:** `X063` (Convexity), `X065` (Gradient Descent), `X067` (Learning Rates & Momentum)
**Compute Tier:** CPU-only (`numpy`)

## Learning Objectives
1. Verify positive semidefiniteness (convexity) of a symmetric Hessian matrix.
2. Implement batch Gradient Descent and Polyak Momentum on an ill-conditioned quadratic $f(x) = \frac{1}{2}x^T Q x - b^T x$.
3. Implement linear warmup + cosine annealing learning-rate schedule.

## How to Run Tests
```bash
LAB_TEST_TARGET=starter python3 -m unittest test_lab.py -v
python3 -m unittest test_lab.py -v
```

## Prerequisite Topic Identifiers
`X063`, `X065`, `X067`

## Guided Conceptual Explanation
A twice-differentiable objective is convex iff its Hessian is positive semidefinite ($\lambda_{\min}(H) \ge 0$). On ill-conditioned quadratics ($\kappa = L/\mu \gg 1$), vanilla gradient descent at safe step $\eta = 1/L$ zig-zags slowly, whereas Polyak momentum dampens high-curvature oscillations and accelerates dramatically along flat valleys.

## Expected Outputs & Verification
- `is_psd` returns `True` for `[[2,1],[1,2]]` and `False` for `[[1,3],[3,1]]`.
- Vanilla GD decreases loss monotonically at `lr = 1/50 = 0.02`; Momentum (`beta=0.8`) achieves `< 10x` smaller distance to $x^*$ in 60 steps.
- `warmup_cosine_lr` hits `0.0` at step 0, `1e-3` at step 10, `0.505e-3` at midpoint, and `1e-5` at final step.

## Additional Exercises & Debugging Challenges
1. Run `minimize_quadratic_gd` with `lr = 0.045 > 2/50` and observe exponential divergence.
2. Implement Nesterov Accelerated Gradient (NAG) and compare convergence against Polyak momentum on $\kappa = 100$.
3. Debugging challenge: test `is_psd` on a non-symmetric matrix `[[2, 10], [0, 2]]` to verify the symmetry check.
