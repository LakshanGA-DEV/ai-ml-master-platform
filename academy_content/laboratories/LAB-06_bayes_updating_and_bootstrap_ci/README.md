# LAB-06: Conjugate Bayesian Updating & Non-Parametric Bootstrap Confidence Intervals

**Topics Covered:** `X042` (Bayes' Theorem & Posterior Inference), `X044` (Conjugate Priors), `X045` (Bootstrap & Resampling Uncertainty)
**Compute Tier:** CPU-only (`numpy`)

## Learning Objectives
1. Compute exact Beta-Binomial conjugate posteriors and verify sequential updating invariance.
2. Compute exact Normal-Normal precision-weighted posteriors with known observation variance $\sigma^2$.
3. Implement reproducible vectorized non-parametric bootstrap percentile confidence intervals for arbitrary statistics.

## Files
- `data_generator.py`: Deterministic synthetic conversion and continuous measurement datasets.
- `starter.py`: Stub functions for you to implement.
- `reference_solution.py`: Verified reference implementation.
- `test_lab.py`: Automated unit tests checking conjugate identities, sequential invariance, shrinkage, and bootstrap intervals.

## How to Run Tests
```bash
LAB_TEST_TARGET=starter python3 -m unittest test_lab.py -v
python3 -m unittest test_lab.py -v
```
