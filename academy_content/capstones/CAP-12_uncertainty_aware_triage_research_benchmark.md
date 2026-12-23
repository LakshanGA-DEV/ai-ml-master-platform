# CAP-12 — Uncertainty-Aware Triage Decision-Support Research Benchmark

**Research-only exercise.** This capstone uses explicitly synthetic, non-identifying numerical records to investigate calibrated uncertainty, abstention and fairness. It is **not medical advice**, a clinical diagnostic device, a patient triage tool, or a system for recommending treatment. Do not deploy on real patients or use it for clinical decisions.

## 1. Project statement and objectives
Build a fully offline, auditable benchmark demonstrating when a probabilistic classifier should **abstain** instead of issuing a confident decision. Compare calibration, selective risk, coverage, subgroup error and robustness under simulated distribution shift. The goal is a reproducible evaluation harness and clear methodological limitations, not a clinically useful model.

## 2. User story and permitted research scope
A student researcher generates synthetic records with non-medical feature labels such as `signal_a`, `signal_b`, `collection_site_code`, and `review_label`. The research interface plots model scores, confidence bands and abstention rates. The researcher can inspect synthetic records, adjust predeclared thresholds on development data, and prepare a structured evaluation report. No identifiable attributes, patient records, clinical guidance, treatment instructions, or live recommendations are permitted. All outputs are labeled *simulated benchmark artifacts*.

## 3. Prerequisites and knowledge map
Study M048 probability calibration, M066–M070 evaluation metrics and non-leaky grouped/temporal splitting, M084 uncertainty, M085 fairness and privacy, D077 benchmark leakage, A046 acceptance tests, A047 golden evaluations, A050 least privilege, and A052 abstention. Understand conditional probabilities, class imbalance, confidence intervals, precision/recall, group-aware cross-validation, and the distinction between model uncertainty and dataset-selection bias.

## 4. Architecture and workflow
```
seeded synthetic generator -> immutable dataset version -> grouped development/final split
                                   |
                          train + calibration folds
                                   |
                         probability predictions
                                   |
             dev-only threshold & abstention policy selection
                                   |
                         sealed final evaluation
                                   |
       calibration / selective risk / coverage / subgroup gaps / shift probes
                                   |
              audit report + ethics / limitations checklist
```
The application never accepts patient details and must be runnable without network access. Every artifact has SHA-256 provenance and a reproducible random seed.

## 5. Synthetic data schema and label contract
A record contains `record_id`, `synthetic_group`, `event_time`, `signal_a`, `signal_b`, `generator_seed`, `label`, and `dataset_version`. All fields are synthetic and carry no clinical interpretation. Ensure no future-derived value or generated label is accidentally included as a predictive input. Separate group assignment from outcome-generation logic to make subgroup disparities inspectable. Document base rates and sampling assumptions; they are artificial and do not describe real populations.

## 6. Model baseline and honest evaluation methodology
Fit a constant-prior baseline, logistic regression and a modest tree-based model on identical development splits. Tune hyperparameters only within development-training folds; fit calibration on disjoint calibration data, and choose abstention thresholds using development-only evidence. Evaluate once on a sealed held-out set. Report ROC-AUC when defined, average precision, Brier score, log-loss, reliability diagram, selective risk at predeclared coverages, and confusion matrices, all with denominators. Explain that synthetic performance provides no evidence of real clinical validity.

## 7. Selective prediction and numerical worked example
Define a hypothetical policy: accept a binary prediction only when `max(p, 1-p) >= 0.8`; otherwise output `ABSTAIN`. For scores `[0.95, 0.55, 0.18, 0.80]`, scores 0.95, 0.18 and 0.80 are accepted, yielding coverage 3/4=0.75. Without ground-truth labels, **no error rate can be computed from those scores alone**. With independently labeled synthetic evaluation rows, compute selective error as misclassified *accepted* rows divided by the number accepted, and report acceptance coverage alongside it. Verify boundary behavior at exactly 0.80, tie policy, and missing probability inputs. Selective prediction shifts the distribution of accepted cases and may hide subgroup disparities.

## 8. Uncertainty, group fairness and distribution shift
Construct simulated site groups and a shifted final period. Evaluate subgroup coverage, false-positive rate, false-negative rate and calibration error with uncertainty intervals. Do not draw conclusions for slices with too few cases. Compare threshold policies chosen globally versus per-group; explicitly discuss the legal, ethical and statistical constraints on group-dependent decisions. Show calibration drift after changing synthetic base rates. Include sensitivity tests for missing or corrupted features and for rare synthetic groups. Never present a fairness metric as sufficient proof of ethical safety.

## 9. Reproducible development milestones
M1: implement deterministic seeded generator and schema checks. M2: create grouped/time-aware development and sealed final partitions with duplicate-ID assertions. M3: build simple baselines and unit-test probability range and output dimensions. M4: add disjoint calibration with proper scoring rules. M5: choose threshold and abstention policy on development data and freeze its parameters. M6: evaluate final cases, include confidence intervals and subgroup slices. M7: generate a structured technical report and limitations checklist. M8: rerun all steps from a clean extraction with no internet connection.

## 10. Reliability, privacy and safety controls
Reject non-synthetic external uploads by design; accept only documented generated records for this project. Bind any local UI to loopback, enforce input caps and avoid unsafe serialization formats. Log experiment configuration, not personal data. Present warning banners on all plots: `SYNTHETIC RESEARCH — NOT FOR CLINICAL USE`. Handle missing scores, NaNs, zero eligible predictions, empty groups, and changing data distributions with explicit errors or abstention, not fabricated certainty. Protect the sealed final evaluation against repeated optimization.

## 11. Test requirements and acceptance evidence
Unit tests must cover reproducible generation, no group/time leakage, disjoint calibration, stable model serialization, properly bounded probabilities, exact threshold boundaries, abstention on invalid inputs, handling of zero accepted cases, and correct selective-risk denominators. Integration tests should verify that a clean installation reproduces numerical report checksums and that reported sample sizes sum consistently. Independent audit checks that thresholds were fixed before the final evaluation and that no external records or endpoints were used. Include documented examples where lower coverage improves selective risk and examples where subgroup coverage worsens.

## 12. Rubric, limitations and extensions
100-point rubric: reproducible synthetic data + leakage controls (20), calibration and uncertainty methods (20), correct selective-risk/coverage arithmetic (20), subgroup and shift analysis (15), automated tests (15), ethical limitations and honest reporting (10). Automatic failure conditions: accepting real patient data, claiming clinical validity, tuning on the final holdout, or hiding a subgroup failure. Optional research extensions include label-shift calibration, conformal prediction sets for toy data, threshold confidence intervals, and formal audit logs. An excellent submission clearly states what the synthetic benchmark **cannot** establish.
