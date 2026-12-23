# LAB-20: Probability Calibration (Temperature Scaling, Brier/ECE) & Split CQR

**Topics:** M069, M084, M035 | **Compute Tier:** `cpu_only`

## Objectives
- Fit post-hoc temperature scaling $p = \sigma(z / T)$ on a held-out calibration fold via NLL minimization.
- Verify that temperature scaling improves Brier score and 10-bin ECE while preserving ROC-AUC exactly.
- Implement Split Conformalized Quantile Regression (CQR) achieving finite-sample marginal coverage $\ge 1 - \alpha$.

## Tasks
1. Complete `fit_temperature_scaling(logits_cal, y_cal)` and `compute_ece(probs, y, n_bins=10)` in `starter.py`.
2. Complete `split_cqr_intervals(q_lo_cal, q_hi_cal, y_cal, q_lo_test, q_hi_test, alpha=0.2)`.

## Verification
```bash
python3 -m unittest test_lab.py -v
LAB_TEST_TARGET=starter python3 -m unittest test_lab.py
```

## Extension Challenges
- Compare nested Platt vs. temperature scaling on shifted vs. unshifted logits.
