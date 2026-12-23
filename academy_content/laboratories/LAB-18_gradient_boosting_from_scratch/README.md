# LAB-18: Gradient Boosting from Scratch (MSE, Pinball & Early Stopping)

**Topics:** M034, M035, X065 | **Compute Tier:** `cpu_only`

## Objectives
- Implement sequential residual boosting with depth-limited regression stumps/trees and learning-rate shrinkage.
- Support both squared error (`loss='mse'`) and quantile pinball loss (`loss='quantile'`, $\tau \in (0,1)$).
- Implement validation early stopping with patience to halt boosting before overfitting.

## Tasks
1. Complete `GradientBoostingScratch` in `starter.py`.
2. Support `fit(X_tr, y_tr, X_val=None, y_val=None, patience=None)` recording `train_losses_` and `best_iteration_`.

## Verification
```bash
python3 -m unittest test_lab.py -v
LAB_TEST_TARGET=starter python3 -m unittest test_lab.py
```

## Extension Challenges
- Add second-order Newton leaf weights (XGBoost-style $w^* = -G/(H + \lambda)$) for logistic loss.
