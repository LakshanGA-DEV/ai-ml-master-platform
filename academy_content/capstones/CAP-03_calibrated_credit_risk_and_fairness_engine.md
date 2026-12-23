# CAP-03 — Calibrated Credit-Default Risk Engine with Subgroup Fairness & Reject-Inference Audit

## 1. Real-World Problem Definition
Consumer and SMB lending desks must predict 12-month probability of default (PD) from tabular application, bureau, and payment-history records under severe class imbalance (3–8% default), asymmetric loss ($C_{\text{FN}} = 10 \times C_{\text{FP}}$), historical selection bias (outcomes are observed only for previously approved applicants), and strict regulatory fairness and adverse-action explanation requirements.

## 2. Functional Requirements
- Point-in-time feature extraction from SQLite/CSV loan ledgers enforcing `feature_timestamp < origination_timestamp`.
- Combined temporal + borrower-group train/validation/calibration/test split preventing future or multi-loan leakage.
- Three modeling tiers: Majority/Prior baseline, Standardized L2 Logistic Regression, and Gradient Boosted Decision Trees.
- Nested calibration comparator (Temperature/Platt vs. Isotonic) selected strictly on held-out calibration folds.
- Cost-optimal threshold selector plus disaggregated subgroup fairness audit (recall, FPR, calibration gap) and Model Card CLI generator.

## 3. Nonfunctional Requirements
- 100% CPU-only deterministic execution (`np.random.default_rng` fixed seeds); zero `pickle` usage.
- Full end-to-end scoring and audit report completes in under 60 seconds on 50,000 synthetic loans.
- Every run emits a SHA-256 artifact manifest and automated holdout mutation-test proof.

## 4. Architecture and Workflow Diagram
```text
[SQLite Loan Panel] -> [Point-in-Time Feature Extractor] -> [Temporal + Borrower Group Split]
         |                                                            |
         v                                                            v
[Reject-Inference Stress Sim]                            [Train-Only Imputer/Scaler/LOO Encoder]
                                                                      |
                                                                      v
                                                         [L2 Logistic vs GBDT Contenders]
                                                                      |
                                                                      v
                                                         [Nested Platt/Isotonic Calibrator]
                                                                      |
                                                                      v
                                                         [Cost Threshold + Subgroup Fairness & Model Card]
```

## 5. Data Structures and Algorithm Choices
- **Feature Pipeline:** Pure-NumPy/Pandas train-only `ColumnTransformer` with regularized out-of-fold target encoding for high-cardinality ZIP/occupation codes.
- **Contenders:** L-BFGS L2 Logistic Regression for interpretable monotonic baseline; depth-limited GBDT with shrinkage and early stopping.
- **Calibration:** Held-out logistic Platt scaling ($p = \sigma(a z + b)$) vs. Pool-Adjacent-Violators Isotonic regression.

## 6. Required ML/DL Concepts and Mathematics
- **Bayes-Optimal Cost Threshold:** $t^* = \frac{C_{\text{FP}}}{C_{\text{FP}} + C_{\text{FN}}}$ (with $C_{\text{FN}} = 10 C_{\text{FP}}$, $t^* = 1/11 \approx 0.0909$).
- **Proper Scoring Rules:** Brier Score $\frac{1}{n}\sum (p_i - y_i)^2$ and 10-bin Expected Calibration Error $\text{ECE} = \sum_b \frac{|B_b|}{n} |\bar{p}_b - \bar{y}_b|$.
- **Impossibility Tradeoff (Chouldechova 2017):** When subgroup base rates differ, simultaneous calibration, equal FPR, and equal FNR cannot all hold—requiring explicit policy documentation.

## 7. Dataset and Evaluation Plan
- **Dataset:** Deterministic synthetic credit panel (`N = 20,000` applications, 4 origination quarters, 2 demographic slices with realistic base-rate differences + simulated historical approval cutoff).
- **Primary Metrics:** PR-AUC (Average Precision), ROC-AUC, Brier Score, 10-bin ECE, Expected Business Cost, and Worst-Group Recall & Calibration Gap.

## 8. Implementation Milestones
1. **M1:** Synthetic credit panel generator with historical approval-selection bias and point-in-time SQLite tables.
2. **M2:** Zero-leakage preprocessing & temporal+group split verified by automated holdout mutation test.
3. **M3:** Logistic + GBDT contenders, nested calibration selector, and cost-matrix threshold optimizer.
4. **M4:** Subgroup fairness audit table, reject-inference sensitivity stress test, and JSON/Markdown Model Card CLI.

## 9. Testing and Debugging Requirements
- Automated holdout-mutation test proving altering test labels/features changes zero training weights or calibration parameters.
- Unit tests verifying `t* = C_FP / (C_FP + C_FN)` minimizes expected cost on calibrated probabilities.
- Unit tests verifying calibration never degrades ROC-AUC and reduces test ECE below `0.03`.

## 10. Performance and Reliability Criteria
- Calibrated champion beats L2 Logistic baseline PR-AUC by `>= 0.04` and achieves test ECE `< 0.03`.
- All unit and integration tests pass with exit code `0` in `< 30s` on CPU.

## 11. Independent Extension Tasks
- Add monotone constraints (e.g., higher debt-to-income must never reduce predicted PD) and verify monotonicity via randomized perturbation tests.
- Implement inverse-propensity-weighted reject inference and compare calibration shift on rejected applicants.

## 12. Grading Rubric
| Dimension | Weight | Full Credit Criteria |
|---|---:|---|
| Zero-Leakage & Point-in-Time Pipeline | 25% | Temporal+group split + passing bitwise holdout-mutation test |
| Modeling & Nested Calibration | 25% | Champion beats baseline PR-AUC by >= 0.04; ECE < 0.03; no in-sample calibration leakage |
| Cost-Optimal Decision & Fairness Audit | 25% | Exact cost threshold, full subgroup table, Chouldechova tradeoff & reject-bias analysis |
| Engineering Quality, Tests & Model Card | 25% | Safe non-pickle serialization, 100% passing unit tests, complete Model Card |
