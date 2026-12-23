# CAP-01 — Leakage-Proof Subscription Churn & Renewal Early-Warning Engine
**Difficulty:** Intermediate | **Compute:** `cpu_only` | **Topics:** `M011`, `M023`, `M024`, `M038`, `M048`, `M056`, `M070`, `M071`, `M078`, `E027`

## 1. Real-World Problem Definition
Subscription businesses lose revenue when customers silently disengage weeks before canceling. Build an offline tabular ML system that predicts at timestamp `T` whether an active subscriber will churn in the next 30 days using strictly pre-`T` behavioral history, outputting calibrated probabilities and cost-optimal intervention thresholds.

## 2. Functional Requirements
- Ingest longitudinal event logs, deduplicate on event ID, and construct strictly point-in-time (`ts < T`) behavioral features.
- Train and compare Dummy, Heuristic, L2 Logistic Regression, and Histogram GBDT pipelines with post-hoc Platt/Isotonic calibration.
- Export calibrated risk scores, top risk drivers, and a cost-weighted intervention list via CLI.

## 3. Nonfunctional Requirements
- 100% offline CPU execution (`< 30s` end-to-end on 50k rows); deterministic random seeds; zero paid APIs.
- Strict separation of development, calibration, selection, and untouched future holdout cohorts.

## 4. Architecture and Workflow Diagram
```text
Raw Events -> Point-in-Time Feature Builder (ts < T) -> 3-Way Dev Split (Train/Cal/Select)
   -> Frozen Preprocessor + Models + Calibrator -> Locked Future Holdout -> Cost-Aware Triage CLI
```

## 5. Data Structures and Algorithm Choices
- Timestamp-sorted grouped event arrays (`O(N log N)`) for leakage-free rolling/EWMA features.
- Convex L-BFGS-B L2 Logistic Regression vs. histogram-binned GBDT (`np.bincount`, `O(N * B)` per level).

## 6. Required ML/DL Concepts and Mathematics
- Binary cross-entropy, L2 regularization, out-of-fold Empirical-Bayes target encoding, Brier score decomposition, ECE, and expected-value thresholding: intervene iff $\hat{p} \cdot V_{	ext{saved}} > C_{	ext{offer}}$.

## 7. Dataset and Evaluation Plan
- Deterministic synthetic longitudinal subscriber generator (12 months, 500 accounts) with embedded covariate & seasonal shift.
- Evaluate ROC-AUC, PR-AUC, Brier, ECE, subgroup slices, and paired bootstrap 95% CIs against a simple recency heuristic.

## 8. Implementation Milestones
1. Point-in-time feature builder + unit tests proving zero future/same-timestamp leakage.
2. 3-way chronological training/calibration/selection pipeline + leaky-vs-clean proof.
3. Cost-sensitive thresholding, drift audit, and CLI reporting.

## 9. Testing and Debugging Requirements
- Automated tests for duplicate rejection, target-flip OOF invariance, holdout mutation invariance, and tie-safe PR-AUC.

## 10. Performance and Reliability Criteria
- Zero leakage assertions passing; calibrated Brier beats Dummy and heuristic on untouched future holdout; reproducible across clean setups.

## 11. Independent Extension Tasks
- Add uplift modeling (T-learner) to distinguish persuadable churners from sure-things and lost-causes.
- Implement a drift-aware retraining gate using PSI and rolling signed residuals.

## 12. Grading Rubric
- **Data Integrity & Leakage Prevention (25%)**: Point-in-time correctness, mutation-invariance test.
- **Modeling & Calibration Rigor (25%)**: Proper 3-way split, Brier/ECE curves, honest baseline comparison.
- **Engineering & Tests (25%)**: Modular code, type hints, deterministic CLI, passing test suite.
- **Error Analysis & Epistemic Honesty (25%)**: Subgroup failure analysis and clear distinction between predictive risk and causal retention lift.
