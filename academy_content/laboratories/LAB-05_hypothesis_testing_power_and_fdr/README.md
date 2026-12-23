# LAB-05: Hypothesis Testing, Power Analysis & Multiple-Testing FDR Control

**Topics Covered:** `X057` (Hypothesis Testing), `X058` ($p$-values & Multiple Testing), `X059` (Power & Sample Size)
**Compute Tier:** CPU-only (`numpy`, `scipy`)

## Learning Objectives
1. Implement Welch's two-sample $t$-test from scratch and verify against `scipy.stats.ttest_ind`.
2. Compute pre-experiment A/B test sample size per arm for target $\alpha$, power $1-\beta$, and MDE $\Delta$.
3. Implement Benjamini-Hochberg (BH) False Discovery Rate control across $m$ simultaneous tests.

## How to Run Tests
```bash
LAB_TEST_TARGET=starter python3 -m unittest test_lab.py -v
python3 -m unittest test_lab.py -v
```

## Prerequisite Topic Identifiers
`X057`, `X058`, `X059`

## Guided Conceptual Explanation
Welch's $t$-test avoids the brittle equal-variance assumption of Student's $t$-test via the Welch-Satterthwaite degrees-of-freedom approximation. Pre-experiment power analysis sizes sample counts as $O(\sigma^2 / \Delta^2)$ so halving MDE requires $4\times$ more users. When testing $m$ hypotheses simultaneously, Benjamini-Hochberg controls False Discovery Rate (FDR) without Bonferroni's excessive power loss.

## Expected Outputs & Verification
- `welch_t_test` matches `scipy.stats.ttest_ind(..., equal_var=False)` to `1e-10`.
- `required_sample_size_per_arm(sigma=10, mde=2)` is ~`393`; halving MDE to `1.0` scales $n$ by `4x` (~`1570`).
- `benjamini_hochberg_reject` rejects indices `[1, 3]` on `[0.25, 0.001, 0.041, 0.008, 0.72, 0.039]`.

## Additional Exercises & Debugging Challenges
1. Simulate 2,000 A/A tests under $H_0$ and measure how daily peeking inflates Type I error above `0.05`.
2. Compare Benjamini-Hochberg rejections against Bonferroni on 50 simulated tests (10 true signals, 40 nulls).
3. Debugging challenge: verify what fails if you forget to map sorted BH indices back to the original unsorted order.
