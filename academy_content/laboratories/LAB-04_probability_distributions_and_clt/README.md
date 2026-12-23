# LAB-04: Probability Distributions, Inverse-CDF Sampling & CLT

**Topics Covered:** `X043` (Random Variables & PDFs/CDFs), `X046` (Binomial), `X047` (Normal & Lognormal), `X049` (LLN & CLT)
**Compute Tier:** CPU-only (`numpy`, `scipy`)

## Learning Objectives
1. Implement inverse-CDF sampling for continuous distributions.
2. Compute exact Lognormal mean vs median back-transformations and Duan's smearing factor.
3. Verify Central Limit Theorem standard-error scaling $O(n^{-1/2})$ empirically.

## How to Run Tests
```bash
LAB_TEST_TARGET=starter python3 -m unittest test_lab.py -v
python3 -m unittest test_lab.py -v
```

## Prerequisite Topic Identifiers
`X043`, `X046`, `X047`, `X049`

## Guided Conceptual Explanation
Any continuous distribution with invertible CDF $F_X$ can be sampled from $U \sim \text{Uniform}(0,1)$ via $X = F_X^{-1}(U)$. For Lognormal targets $Y = e^X$, exponentiating the log-mean $e^\mu$ gives the median rather than the mean $e^{\mu + \sigma^2/2}$. Finally, the Central Limit Theorem guarantees that sample means of skewed Exponential draws converge to a Gaussian with standard error $\sigma / \sqrt{n}$.

## Expected Outputs & Verification
- Inverse-CDF `Exponential(2.5)` sample mean and std both within `0.015` of `0.40`.
- `lognormal_mean_and_median(4.0, 0.5)` returns `(70.1054..., 54.5981...)`.
- Quadrupling $n$ from `25` to `100` halves empirical standard error (`0.20 -> 0.10`).

## Additional Exercises & Debugging Challenges
1. Implement Duan's non-parametric smearing estimator and compare it against $e^{\mu + \sigma^2/2}$ on skewed non-Gaussian log-residuals.
2. Replace `Exponential(1)` with `Cauchy` draws in `clt_sample_means` and observe why CLT fails when variance is infinite.
3. Debugging challenge: check what happens if `u` contains exact `1.0` without clipping before `np.log(1 - u)`.
