# LAB-13: L2 Logistic Regression From Scratch & Numerical Gradient Checking
- **Lab ID**: `LAB-13` | **Topics**: `M038`, `D011`, `X027`, `X070` | **Compute**: `cpu_only` (~40 min)
- **Prerequisites**: `E014`, `M037`, `M038`, `X025`, `X027`

## Objectives
1. Implement numerically stable L2-regularized binary cross-entropy loss and analytical gradient (leaving intercept unpenalized).
2. Verify your analytical gradient against central finite differences to `1e-6` tolerance.
3. Train a binary classifier via gradient descent and verify out-of-sample ROC-AUC > 0.90 on a separable synthetic dataset.

## Extension Challenges
- Replace fixed-step gradient descent with SciPy `L-BFGS-B` and compare convergence iterations.
- Add training-only `StandardScaler` and observe how unscaled features distort L2 weights.
